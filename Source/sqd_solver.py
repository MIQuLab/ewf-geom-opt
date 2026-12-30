#!/usr/bin/env python
"""SQD (Sample-based Quantum Diagonalization) solver for the EWF workflow.

This module integrates the SQD post-processing pipeline into the geometry-
optimization driver.  Each cluster solved with ``SQD`` goes through three
stages, each laid out so the file-handling and Slurm orchestration match
the ``SCI_SBD`` solver (:mod:`external_sci`) for consistency:

    1) **Quantum sampling**.  :func:`sqd_quantum_sampling.provision_quantum_sample`
       writes ``fci_dump.txt`` from the cluster and either copies a
       pre-collected ``count_dict.txt`` or runs the LUCJ ansatz on an IBM
       Runtime backend to sample the cluster wavefunction.

    2) **SQD configuration recovery**.
       ``max_iterations``-long loop that, on each iteration, subsamples
       ``num_batches`` of CI strings from the count dictionary and submits
       **one Slurm job per batch** to diagonalise the projected Hamiltonian
       with the SBD binary.  The lowest-energy batch seeds the next
       iteration (with optional carryover of large-weight strings) and is
       saved as ``address_alpha/beta_for_lowest_energy_batch.txt`` +
       ``sci_vector_for_lowest_energy_batch.txt`` (``.npy`` with
       ``sqd.ext_files_format: npy``).  The orbital
       occupancies of the best batch drive configuration recovery on the
       raw bitstrings.

    3) **ext-SQD diagonalisation**.  Reproduces ``ext-SQD-run.py``:
       extracts the dominant configurations from the SQD wavefunction
       (square-weight cutoff ``ext_sqd_dprime_cutoff``), augments them
       with all single excitations via PyCI, and submits **one** Slurm
       SBD job with ``--rdm 1`` to produce the final energy, CI vector,
       1-RDM and 2-RDM that feed the EWF assembly routes.

Returned tuple is ``(E, dm1, dm2, civec)``, matching the contract of
:func:`solve_cluster_fci` / :func:`solve_cluster_sci` /
:func:`solve_cluster_sci_sbd` in ``EWF-CI_Geom_Opt_HPC.py`` so the
driver dispatches uniformly.  ``civec`` is a PySCF ``_SCIvector`` built
from the ext-SQD strings and amplitudes; downstream routes that densify
the vector via ``selected_ci.to_fci`` keep working unchanged.

Every SBD diagonalisation (every SQD batch + the single ext-SQD job)
follows the same Slurm conventions as :mod:`external_sci`: the
``--ntasks`` / ``--gpus-per-node`` / ``--cpus-per-task`` allocation is
derived from ``sqd.proc_type`` + ``sqd.gpus_per_batch`` /
``sqd.cpus_per_gpu`` / ``sqd.cpus_per_batch``; in-job guards record the
offending node into ``mpirun_missing.node`` if the MPI launcher is
unavailable or (GPU jobs) the node has too few usable GPUs, and the bad-node
auto-retry resubmits elsewhere up to ``max_node_retries`` times.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import re
import shlex

try:
    import resource_probe
except ImportError:                     # optional: a run folder assembled
    resource_probe = None               # before this module existed still runs,
                                        # it just records no resource metrics
import shutil
import subprocess
import sys
import time
from typing import Optional

import numpy as np

# Sibling modules live in the same Source/ directory; the driver guarantees
# this directory is on sys.path before importing sqd_solver, so plain imports
# work (the same convention used by external_sci -> sbd_wrapper).
import sbd_wrapper
import scratch_pruning
import scheduler
import sqd_quantum_sampling


# ---------------------------------------------------------------------------
# Parallel layout (mirrors external_sci.sbd_parallel_layout for the SQD block)
# ---------------------------------------------------------------------------
def sqd_parallel_layout(cfg: dict) -> dict:
    """Single source of truth for the SBD MPI layout used inside SQD.

    Reuses the exact logic of :func:`external_sci.sbd_parallel_layout` but
    reads from the ``sqd:`` block instead of ``sbd:`` so SCI_SBD and SQD can
    coexist with different layouts.  See the ``external_sci`` docstring for
    the meaning of every knob; the only difference is the config namespace.
    """
    proc_type = cfg["proc_type"]
    if proc_type not in (0, 1):
        raise ValueError(
            "sqd.proc_type must be 0 (CPU) or 1 (GPU); got %r" % proc_type)
    omp = int(cfg.get("sbd_omp_threads", 1) or 1)
    if proc_type == 1:        # GPU build
        ngpu = int(cfg["gpus_per_batch"])
        if ngpu < 1:
            raise ValueError("sqd.gpus_per_batch must be >= 1 for proc_type=1")
        # 8, matching external_sci: these two defaults disagreed (8 vs 16),
        # so a config omitting the key got a different rank count depending
        # on which solver read it.
        cpus_per_gpu = int(cfg.get("cpus_per_gpu", 8))
        if cpus_per_gpu < 1:
            raise ValueError(
                "sqd.cpus_per_gpu must be >= 1 (SBD GPU build needs support "
                "ranks per GPU; >=8 recommended).")
        nranks = ngpu * cpus_per_gpu
        gpu_type = cfg.get("gpu_type")
        gpus_per_node = f"{gpu_type}:{ngpu}" if gpu_type else ngpu
        return dict(nranks=nranks, omp=omp, ntasks=nranks,
                    cpus_per_task=omp, gpus_per_node=gpus_per_node,
                    ntasks_per_node=nranks)
    ncpu = int(cfg["cpus_per_batch"])
    if ncpu < 1:
        raise ValueError("sqd.cpus_per_batch must be >= 1 for proc_type=0")
    return dict(nranks=ncpu, omp=omp, ntasks=ncpu,
                cpus_per_task=omp, gpus_per_node=None, ntasks_per_node=None)


def _mpi_env_arg(proc_type, name, value, flavor=None):
    """OpenMPI/MPICH-aware ``-x`` vs ``-env`` env passing -- see
    :func:`external_sci._mpi_env_arg` (``flavor`` from ``sqd.mpi_flavor``)."""
    if flavor is None:
        flavor = "mpich" if proc_type == 1 else "openmpi"
    if flavor == "mpich":   # MPICH / Hydra
        return f"-env {name} {value}"
    return f"-x {name}={value}"   # OpenMPI


def _mpi_bind_arg(cfg, proc_type):
    """``--bind-to <mode>`` for Open MPI's ``mpirun`` under LSF, or under
    Slurm when ``sqd.mpi_bind_to`` is set, else ``''`` -- see
    :func:`external_sci._mpi_bind_arg` (``mode`` from ``sqd.mpi_bind_to``,
    default ``none``; ``''``, ``null`` or ``false`` pass nothing)."""
    if scheduler.get(cfg).name != "lsf" and "mpi_bind_to" not in cfg:
        return ""
    flavor = cfg.get("mpi_flavor")
    if flavor is None:
        flavor = "mpich" if proc_type == 1 else "openmpi"
    if flavor == "mpich":
        return ""
    mode = cfg.get("mpi_bind_to", "none")
    mode = "" if mode is None or mode is False else str(mode).strip()
    return f"--bind-to {mode} " if mode else ""


def _count_det_strings(path):
    """Number of determinant bitstrings (non-empty lines) in a det file, or
    ``-1`` if unreadable -- mirror of :func:`external_sci._count_det_strings`."""
    try:
        with open(path) as fh:
            return sum(1 for ln in fh if ln.strip())
    except OSError:
        return -1


def _auto_comm_sizes(cfg, nranks, n_alpha, n_beta):
    """Pick ``(adet, bdet, task)`` from the alpha-string count via the ladder
    ``cfg['sbd_comm_size_tiers']`` -- mirror of
    :func:`external_sci._auto_comm_sizes`.  The highest tier whose
    ``min_alpha_strings <= n_alpha`` wins; the split is used only if valid
    (each factor fits its det count and the product divides ``nranks``),
    otherwise it falls back to ``(1, 1, 1)`` (safe: un-splittable => small)."""
    tiers = cfg.get("sbd_comm_size_tiers") or [[0, 1, 1, 1]]
    adet = bdet = task = 1
    for entry in sorted(tiers, key=lambda e: int(e[0])):
        if n_alpha >= int(entry[0]):
            adet, bdet, task = int(entry[1]), int(entry[2]), int(entry[3])
    if (adet < 1 or bdet < 1 or task < 1 or adet > n_alpha or bdet > n_beta
            or nranks % (adet * bdet * task) != 0):
        return 1, 1, 1
    return adet, bdet, task


def _sbd_carryover_on(cfg):
    """True iff ``sqd.sbd_carryover`` is set: SBD selects the SQD loop's
    carryover itself (``--carryover_type 4``, a per-configuration amplitude
    threshold, the loop's own rule) and logs per-spin occupancies
    (``density_alpha`` / ``density_beta``), so the loop reads no dump.  Needs an
    SBD build with both (in SBD's main branch since 2026-12-24).  Legacy engine
    only: raises with ``sqd.engine: upstream``, and unless ``max_dim`` is
    unset, ``sbd_shuffle`` is 0, ``symmetrize_spin`` is true and
    ``sbd_wf_format`` is ``bin``."""
    if not bool(cfg.get("sbd_carryover", False)):
        return False
    if str(cfg.get("engine", "legacy")).strip().lower() != "legacy":
        raise ValueError(
            "sqd.sbd_carryover is implemented for sqd.engine 'legacy' only, "
            "got %r: the upstream engine selects its carryover inside "
            "qiskit-addon-sqd.  Unset sqd.sbd_carryover or use engine: legacy."
            % (cfg.get("engine"),))
    bad = []
    if cfg.get("max_dim") is not None:
        bad.append("max_dim unset")
    if int(cfg.get("sbd_shuffle", 0) or 0) != 0:
        bad.append("sbd_shuffle 0")
    if not bool(cfg.get("symmetrize_spin", True)):    # the loop's default
        bad.append("symmetrize_spin true")
    if str(cfg.get("sbd_wf_format", "txt") or "txt").lower() != "bin":
        bad.append("sbd_wf_format bin")
    if bad:
        raise ValueError("sqd.sbd_carryover needs " + ", ".join(bad))
    return True


def check_opt_in_options(sqd_cfg):
    """Raise on an invalid value or combination of the opt-in SQD options
    (``sbd_wf_format``, ``sbd_carryover``, ``ext_files_format``,
    ``ext_sqd_expansion``) before any job -- sampling or SBD
    -- is submitted.  Called by the driver when it loads the config and again
    by :func:`solve_with_sqd`; with the options unset it does nothing."""
    sqd_cfg = sqd_cfg or {}
    sbd_wrapper.wf_dump_name(sqd_cfg)
    _sbd_carryover_on(sqd_cfg)
    _ext_files_format(sqd_cfg)
    _ext_sqd_expansion(sqd_cfg)


def _build_sbd_command(cfg: dict, fcidump_path: str, adet_path: str,
                       bdet_path: str, with_rdm: bool,
                       loop_carryover: bool = False):
    """Assemble the SBD ``mpirun`` command for one SQD diagonalisation.

    Mirrors :func:`external_sci._build_sbd_command` exactly except for two
    differences that matter for SQD:

    * ``with_rdm`` selects ``--rdm 1`` vs ``--rdm 0``.  SQD diagonalisations
      do NOT need the SBD-produced 1-/2-RDMs (they are recomputed in PySCF
      from the returned CI vector); only ext-SQD requests them.
    * carryover is left disabled (``--carryover_type`` unset, defaults to 0),
      except for SQD-loop batches with ``sqd.sbd_carryover`` (``loop_carryover``:
      ``--carryover_type 4``, see :func:`_sbd_carryover_on`)
      so SBD diagonalises exactly the space the SQD batch selected without
      growing it on its own.
    """
    # The generated Slurm script ``cd``s into the (absolute) batch workdir
    # before launching this command, so every INPUT file passed to the SBD
    # binary must be an ABSOLUTE path -- a relative ``workdir/AlphaDets.txt``
    # would be resolved against the already-cd'd workdir and double its prefix,
    # so SBD would fail to open its det/FCIDUMP files.  (The matrixformwf.txt
    # OUTPUT stays a bare basename on purpose: it is written into the cwd, i.e.
    # the workdir.)  abspath() here runs in the parent, whose cwd is the run
    # directory where these files were actually written.
    fcidump_path = os.path.abspath(fcidump_path)
    adet_path = os.path.abspath(adet_path)
    if bdet_path:
        bdet_path = os.path.abspath(bdet_path)

    layout = sqd_parallel_layout(cfg)
    proc_type = cfg["proc_type"]
    exe = cfg["sbd_exe_path_gpu"] if proc_type == 1 else cfg["sbd_exe_path_cpu"]
    omp_env = _mpi_env_arg(proc_type, "OMP_NUM_THREADS", layout["omp"],
                           cfg.get("mpi_flavor"))
    launcher = cfg.get("mpi_launcher", "mpirun")
    bind = _mpi_bind_arg(cfg, proc_type)
    base = (
        f"{launcher} -np {layout['nranks']} {bind}{omp_env} {exe} "
        f"--fcidump {fcidump_path} --adetfile {adet_path} "
        f"--bdetfile {bdet_path} --method 0 "
        f"--block {cfg['sbd_block']} --iteration {cfg['sbd_dav_iteration']} "
        f"--tolerance {cfg['sbd_tolerance']} "
    )
    # SBD memory management is gated by ``sbd_advanced_memory`` (set from the
    # interactive "advanced SBD memory management" question).  When it is off
    # (the stable default; absent == off for older configs) we reproduce the
    # pre-guardrail behaviour of commit 0000c598: comm sizes are passed on CPU
    # only, and no GPU determinant-cache / auto-split flags are emitted.
    if not bool(cfg.get("sbd_advanced_memory", False)):
        if proc_type == 0 or "sbd_adet_comm_size" in cfg:
            # Defaulting a missing factor to 1 would silently shrink the
            # product -- e.g. adet alone gives 2 where 8 ranks need 8 -- and
            # SBD then runs with h_comm_size > 1, which segfaults the
            # mem:separate GPU build.  A partially specified split is a config
            # error, not something to paper over, so validate the product the
            # same way the advanced branch below does.
            adet_cs = int(cfg.get("sbd_adet_comm_size", 1))
            bdet_cs = int(cfg.get("sbd_bdet_comm_size", 1))
            task_cs = int(cfg.get("sbd_task_comm_size", 1))
            comm_prod = adet_cs * bdet_cs * task_cs
            if comm_prod < 1 or layout["nranks"] % comm_prod != 0:
                raise ValueError(
                    f"SQD SBD comm-size product adet*bdet*task = {comm_prod} "
                    f"({adet_cs}/{bdet_cs}/{task_cs}) must be a positive "
                    f"divisor of nranks = {layout['nranks']} (SBD sets "
                    f"h_comm_size = nranks / product). Set all three of "
                    f"sqd.sbd_adet_comm_size / sbd_bdet_comm_size / "
                    f"sbd_task_comm_size, or adjust gpus_per_batch / "
                    f"cpus_per_gpu.")
            if proc_type == 1 and comm_prod != layout["nranks"]:
                raise ValueError(
                    f"SQD SBD comm-size product adet*bdet*task = {comm_prod} "
                    f"({adet_cs}/{bdet_cs}/{task_cs}) must EQUAL nranks = "
                    f"{layout['nranks']} on GPU (proc_type: 1): the "
                    f"mem:separate build segfaults for h_comm_size > 1.  See "
                    f"Documentation/INSTALL_SBD.md.")
            base += (
                f"--adet_comm_size {adet_cs} "
                f"--bdet_comm_size {bdet_cs} "
                f"--task_comm_size {task_cs} "
            )
    else:
        # --- advanced (experimental) GPU RAM/VRAM guardrails ---
        # Wavefunction partition across ranks -- passed for BOTH CPU and GPU
        # (see external_sci._build_sbd_command).  When sbd_auto_comm_size is on
        # (GPU), the split is chosen from the number of strings in the det files
        # so small SQD batches run un-split and large ones distribute
        # automatically; otherwise the static sbd_*_comm_size are used.
        if proc_type == 1 and cfg.get("sbd_auto_comm_size", False):
            n_a = _count_det_strings(adet_path)
            n_b = _count_det_strings(bdet_path) if bdet_path else n_a
            if n_a > 0 and n_b > 0:
                adet_cs, bdet_cs, task_cs = _auto_comm_sizes(
                    cfg, layout["nranks"], n_a, n_b)
            else:   # unreadable det file -> fall back to the static knobs
                adet_cs = int(cfg.get("sbd_adet_comm_size", 1))
                bdet_cs = int(cfg.get("sbd_bdet_comm_size", 1))
                task_cs = int(cfg.get("sbd_task_comm_size", 1))
        else:
            adet_cs = int(cfg.get("sbd_adet_comm_size", 1))
            bdet_cs = int(cfg.get("sbd_bdet_comm_size", 1))
            task_cs = int(cfg.get("sbd_task_comm_size", 1))
        comm_prod = adet_cs * bdet_cs * task_cs
        if comm_prod < 1 or layout["nranks"] % comm_prod != 0:
            raise ValueError(
                f"SQD SBD comm-size product adet*bdet*task = {comm_prod} must "
                f"be a positive divisor of nranks = {layout['nranks']} (SBD "
                f"sets h_comm_size = nranks / product, which must be a positive "
                f"integer). Adjust sqd.sbd_adet_comm_size / sbd_bdet_comm_size "
                f"/ sbd_task_comm_size, gpus_per_batch, or cpus_per_gpu.")
        base += (
            f"--adet_comm_size {adet_cs} "
            f"--bdet_comm_size {bdet_cs} "
            f"--task_comm_size {task_cs} "
        )
        if proc_type == 1:  # GPU (SBD_THRUST): determinant-cache RAM controls
            # --use_precalculated_dets 0 recomputes each Slater determinant on
            # the fly instead of caching the whole bra-block table (the largest
            # single allocation); --max_memory_gb_for_determinants caps the
            # per-GPU scratch.  Accuracy-neutral; ignored by the CPU build.
            use_pre = int(cfg.get("sbd_use_precalculated_dets", 0))
            base += f"--use_precalculated_dets {use_pre} "
            max_gb = int(cfg.get("sbd_max_memory_gb_dets", 0))
            if use_pre == 0 and max_gb > 0:
                base += f"--max_memory_gb_for_determinants {max_gb} "
    base += (
        f"--init {cfg['sbd_init']} --shuffle {cfg['sbd_shuffle']} "
        f"--carryover_ratio {cfg['sbd_carryover_ratio']}"
    )
    base += (f" --rdm {1 if with_rdm else 0} --dump_matrix_form_wf "
             f"{sbd_wrapper.wf_dump_name(cfg)}")
    # SQD-loop batches only (the caller says so): SBD writes the carryover
    # strings next to the det files (see _sbd_carryover_on).
    if loop_carryover and _sbd_carryover_on(cfg):
        d = os.path.dirname(os.path.abspath(adet_path))
        thr = float(cfg.get("carryover_threshold", 1.0e-4))
        base += (f" --carryover_type 4 --carryover_threshold {thr!r}"
                 f" --carryover_adetfile {os.path.join(d, 'co_adet.txt')}"
                 f" --carryover_bdetfile {os.path.join(d, 'co_bdet.txt')}")
    return base


# ---------------------------------------------------------------------------
# Slurm script generation (mirrors external_sci._write_sbd_job_script)
# ---------------------------------------------------------------------------
def _write_sqd_job_script(workdir, run_cmd, log_path, status_path, cfg,
                            job_label, extra_exclude=None):
    """Write the per-SBD-call Slurm batch script and return its path.

    Same pattern as :func:`external_sci._write_sbd_job_script`: the
    layout-controlled keys (``ntasks``/``gpus_per_node``/``cpus_per_task``,
    and any user-supplied ``gres``) are dropped from ``cfg['slurm']['sbatch']``
    with a warning if they conflict, and replaced by the values from
    :func:`sqd_parallel_layout`.  The optional ``slurm.preamble`` is emitted
    verbatim before ``mpirun``.  In-job guards record the bad node into
    ``mpirun_missing.node`` if the MPI launcher is not on PATH or (GPU jobs)
    the node has too few usable GPUs, so the driver can resubmit elsewhere.

    ``job_label`` is folded into the Slurm job name + status messages so the
    diagnostic tool (:mod:`slurm_jobs_check`) can distinguish SQD batches
    from ext-SQD batches.
    """
    # Every file path written into the generated script MUST be absolute.  The
    # child SBD job's working directory is the sbatch submission dir, which is
    # NOT guaranteed to be the directory that holds the (relative) workdir -- so
    # a relative status/log/workdir path resolves against the wrong cwd and the
    # job fails with "No such file or directory" (the status write happens even
    # before the in-script `cd`, and the log redirect happens after it, so a
    # relative workdir prefix gets doubled).  abspath() is evaluated here in the
    # PARENT process, whose cwd IS the run directory (it just wrote the det
    # inputs there), so it yields the correct absolute locations.
    workdir = os.path.abspath(workdir)
    status_path = os.path.abspath(status_path)
    log_path = os.path.abspath(log_path)
    # No dump of an earlier attempt (either format) may be read as this job's.
    sbd_wrapper.remove_wf_dumps(workdir, cfg)

    # Settings block of the chosen scheduler (sqd.slurm or sqd.lsf), and its
    # resource options (sbatch / bsub).
    sched = scheduler.get(cfg)
    slurm = cfg.get(sched.name, {}) or {}
    sbatch = dict(slurm.get(sched.resources_key, {}) or {})

    if sched.name == "slurm":
        # Merge configured exclude with dynamically discovered bad nodes.
        extra = dict(sbatch.get("extra", {}) or {})
        excl = [n.strip() for n in str(extra.get("exclude", "")).split(",") if n.strip()]
        for n in (extra_exclude or []):
            if n and n not in excl:
                excl.append(n)
        if excl:
            extra["exclude"] = ",".join(excl)
            sbatch["extra"] = extra

        layout = sqd_parallel_layout(cfg)
        derived = {"ntasks": layout["ntasks"],
                   "ntasks_per_node": layout["ntasks_per_node"],
                   "gpus_per_node": layout["gpus_per_node"],
                   "cpus_per_task": layout["cpus_per_task"],
                   "gres": None}
        for key, dval in derived.items():
            for variant in {key, key.replace("_", "-")}:
                if variant in sbatch:
                    uval = sbatch.pop(variant)
                    if dval is not None and str(uval) != str(dval):
                        print(f"[warn] sqd.slurm.sbatch.{variant}={uval!r} overridden "
                              f"-> {dval} (derived from sqd.proc_type + "
                              f"gpus_per_batch/cpus_per_gpu/cpus_per_batch).",
                              file=sys.stderr)
                    elif key == "gres":
                        print(f"[warn] sqd.slurm.sbatch.{variant}={uval!r} dropped; "
                              f"GPUs are requested via --gpus-per-node.",
                              file=sys.stderr)
        sbatch["ntasks"] = layout["ntasks"]
        if layout["ntasks_per_node"] is not None:
            sbatch["ntasks_per_node"] = layout["ntasks_per_node"]
        if layout["gpus_per_node"] is not None:
            sbatch["gpus_per_node"] = layout["gpus_per_node"]
        if layout["cpus_per_task"] > 1:
            sbatch["cpus_per_task"] = layout["cpus_per_task"]

    else:
        # Other schedulers: see external_sci._write_sbd_job_script.
        excl = slurm.get("exclude") or []
        if isinstance(excl, str):
            excl = excl.split(",")
        excl = [str(h).strip() for h in excl if str(h).strip()]
        excl += [h for h in (extra_exclude or []) if h and h not in excl]
        sbatch = sched.sub_job_resources(sbatch, sqd_parallel_layout(cfg), excl)

    job_name = f"sqd_{job_label}_{os.path.basename(workdir)}"
    slurm_out = os.path.join(workdir, "slurm.out")
    slurm_err = os.path.join(workdir, "slurm.err")

    header = sched.header(job_name, slurm_out, slurm_err, sbatch)

    preamble = slurm.get("preamble", "")
    if isinstance(preamble, (list, tuple)):
        preamble = "\n".join(str(x) for x in preamble)
    preamble = str(preamble).strip()
    preamble_block = ""
    if preamble:
        preamble_block = (
            f"# --- sqd.{sched.name}.preamble: set up GPU/MPI env on this node --------\n"
            "set +u  # module/env scripts commonly reference unset variables\n"
            f"{preamble}\n"
            "set -u\n"
        )

    launcher = cfg.get("mpi_launcher", "mpirun")
    ql = shlex.quote(launcher)
    node_marker = os.path.join(workdir, "mpirun_missing.node")
    # The node and, with the node checks (LSF), the reason (scheduler.Slurm.node_checks).
    marker_write = (f'{{ hostname -s; echo "MPI launcher {ql} not found"; }}'
                    if sched.node_checks else "hostname -s")
    launcher_guard = (
        f"if ! command -v {ql} >/dev/null 2>&1; then\n"
        f"    {marker_write} > {shlex.quote(node_marker)} 2>/dev/null || true\n"
        f"    echo \"ERROR: MPI launcher {ql} not found on node $(hostname -s).\" >&2\n"
        f"    echo \"  The MPI install is likely not mounted on this node, or the\" >&2\n"
        f"    echo \"  env preamble (module load / PATH export) did not apply.\" >&2\n"
        f"    echo \"  The driver will resubmit on another node (excluding this one).\" >&2\n"
        f"    echo \"  PATH=$PATH\" >&2\n"
        f"    exit 127\n"
        f"fi\n"
    )

    # Peak device/host memory for this job.  Injected after the `cd` rather
    # than through sqd.slurm.preamble, which is emitted before it; see
    # Source/resource_probe.py for why that matters and why this installs no
    # EXIT trap of its own.
    probe_block = ""
    if resource_probe is not None and resource_probe.enabled(cfg):
        probe_block = resource_probe.probe_block(
            # absolute: probe_block requires it, and a relative workdir here
            # would fail the same way the driver's per-fragment site did
            os.path.abspath(os.path.join(workdir, "resource_probe.jsonl")),
            gpu=(int(cfg.get("proc_type", 1)) == 1),
            gpu_processes=resource_probe.gpu_processes(cfg),
            job_id_var=sched.job_id_var,
            **resource_probe.schedule(cfg))
    # GPU jobs also check that the node's GPUs are usable (see scheduler.gpu_guard).
    gpu_guard = ""
    if cfg["proc_type"] == 1 and sched.node_checks:
        gpu_guard = scheduler.gpu_guard(node_marker, int(cfg["gpus_per_batch"]))

    body = (
        "set -u\n"
        f"STATUS_FILE={shlex.quote(status_path)}\n"
        "on_exit() {\n"
        "    rc=$?\n"
        "    if [ \"$rc\" -eq 0 ]; then\n"
        "        echo \"DONE\" > \"$STATUS_FILE\"\n"
        "    else\n"
        "        echo \"FAILED $rc\" > \"$STATUS_FILE\"\n"
        "    fi\n"
        "}\n"
        "trap on_exit EXIT\n"
        f"{sched.signal_traps}"
        f"{scheduler.running_status(sched, sbatch)}"
        f"{preamble_block}"
        f"{launcher_guard}"
        f"{gpu_guard}"
        f"cd {shlex.quote(workdir)}\n"
        f"{probe_block}"
        + sched.main_command(f"{run_cmd} > {shlex.quote(log_path)} 2>&1")
    )

    sh_path = os.path.join(workdir, "sbd_job.sh")
    with open(sh_path, "w") as fh:
        fh.write(header + "\n\n" + body)
    os.chmod(sh_path, 0o755)
    return sh_path


# sbatch hardening: an SQD SOLVE job submits its own SBD sub-jobs, so when many
# SOLVE jobs run at once the aggregate submission rate can overload slurmctld
# and make sbatch time out or transiently fail.  Each attempt has a wall-clock
# timeout; TRANSIENT failures are retried with exponential backoff + jitter.  A
# non-transient failure (unknown flag, missing partition) is surfaced at once.
_SUBMIT_TIMEOUT_S = 120
_SUBMIT_MAX_RETRIES = 5


def _submit_job(sh_path: str, cfg: Optional[dict] = None) -> str:
    """Submit ``sh_path`` with the scheduler chosen in ``cfg`` (default Slurm:
    ``sbatch --parsable``); surfaces stderr on failure and retries transient
    controller-overload failures / timeouts."""
    sched = scheduler.get(cfg)
    delay = 5.0
    for attempt in range(_SUBMIT_MAX_RETRIES + 1):
        try:
            proc = subprocess.run(sched.submit_command(sh_path),
                                  input=sched.submit_input(sh_path),
                                  capture_output=True, text=True, check=False,
                                  timeout=_SUBMIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            if attempt < _SUBMIT_MAX_RETRIES:
                time.sleep(delay + random.uniform(0.0, delay))
                delay = min(delay * 2, 60.0)
                continue
            raise RuntimeError(
                f"{sched.submit_program} timed out (> {_SUBMIT_TIMEOUT_S}s) on all "
                f"{_SUBMIT_MAX_RETRIES + 1} attempts for {sh_path}; the {sched.label} "
                f"controller may be overloaded.")
        if proc.returncode == 0:
            return sched.parse_job_id(proc.stdout)
        stderr = proc.stderr or ""
        transient = any(m in stderr.lower() for m in sched.transient_markers)
        if transient and attempt < _SUBMIT_MAX_RETRIES:
            time.sleep(delay + random.uniform(0.0, delay))
            delay = min(delay * 2, 60.0)
            continue
        prog = sched.submit_program
        raise RuntimeError(
            f"{prog} failed (exit {proc.returncode}) for {sh_path}\n"
            f"--- {prog} stdout ---\n{proc.stdout}\n"
            f"--- {prog} stderr ---\n{proc.stderr}\n"
            f"Hint: check {sched.directive} directives generated from the "
            f"'sqd.{sched.name}' block of config.yaml ("
            f"{'unknown flags, missing partition' if sched.name == 'slurm' else sched.submit_hint}).")


class _StdoutLogger:
    """Minimal stand-in for the Vayesta logger, writing to the driver's log.

    Every ``verbose.info(...)`` site in this module was dead: the driver calls
    :func:`solve_with_sqd` without a logger (see
    ``EWF-CI_Geom_Opt_HPC.solve_cluster_sqd``), so ``verbose`` was always
    ``None`` and two dozen diagnostics -- the Slurm job id of every submitted
    batch, the bad-node retries, the restart re-parse notice, the "cleared a
    partial iteration" notice -- reached nobody.  Several of those are exactly
    what you want when a wave hangs or a restart behaves oddly.

    Rather than rewrite each site as ``print()``, :func:`solve_with_sqd`
    substitutes this object when no logger is given.  The call sites keep the
    ``verbose.info(fmt, *args)`` form, so lazy %-formatting still works and a
    real logger still takes precedence if one is ever threaded through.

    Only ``info``/``debug``/``warning``/``error`` are provided, which is all
    this module uses.  ``debug`` is deliberately as loud as ``info``: there is
    no level to filter on here, and the driver's log is the only sink.
    """

    @staticmethod
    def _emit(fmt, args):
        try:
            print(fmt % args if args else fmt, flush=True)
        except (TypeError, ValueError):
            # A format/argument mismatch must never break a solve that has
            # already produced its answer.
            print("%s %r" % (fmt, args), flush=True)

    def info(self, fmt, *args):
        self._emit(fmt, args)

    debug = info

    def warning(self, fmt, *args):
        self._emit("WARNING: " + str(fmt), args)

    def error(self, fmt, *args):
        self._emit("ERROR: " + str(fmt), args)


#: Shared instance; it carries no state.
_PRINT_LOGGER = _StdoutLogger()


def _resolve_logger(verbose):
    """The logger to use: the caller's, or the printing stand-in.

    A named function rather than an inline ``or`` so the substitution can be
    unit-tested -- the defect it exists for was two dozen diagnostics that
    silently went nowhere, which is precisely the kind of thing no test
    notices unless it is pinned.
    """
    return _PRINT_LOGGER if verbose is None else verbose


def _read_status(path):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except FileNotFoundError:
        return ""


def _wait_for_jobs(status_paths, poll_interval=15, jobs=None, cfg=None,
                   verbose=None):
    """Block until every status file in ``status_paths`` is terminal.

    Returns a list of (path, final_status) in the input order.  Identical
    in spirit to the per-cycle wait inside :mod:`external_sci`, just over
    a *set* of concurrent batches.  ``jobs`` (``(status_path, job id, node
    marker)`` per job) lets :class:`scheduler.LivenessCheck` mark a job that
    ended without writing its status ``FAILED lost``.
    """
    n = len(status_paths)
    live = scheduler.LivenessCheck(cfg)
    jobs = jobs or [(p, None, None) for p in status_paths]
    while True:
        statuses = [_read_status(p) for p in status_paths]
        done = sum(1 for s in statuses
                   if s.startswith("DONE") or s.startswith("FAILED"))
        if done == n:
            return list(zip(status_paths, statuses))
        live.check(jobs, log=verbose)
        time.sleep(poll_interval)


# Failures of an SBD job that say nothing about its inputs: an administrator
# killed it, or the interconnect timed out.  Such a job is resubmitted as it is
# (same determinants, so the same result), on another node, up to
# ``transient_retries`` times (scheduler section, default 2).  Only LSF's job
# summary identifies the attempt, so elsewhere nothing is treated as transient.
_OOM_MARKERS = ("out of memory", "cudaErrorMemoryAllocation", "CUDA: Error in cuMemcpy")


def _transient_failure(workdir, jid, cfg, wait_s=60, poll_s=5):
    """``(node, reason)`` if SBD job ``jid`` in ``workdir`` failed for a reason
    that says nothing about its inputs, else ``(None, None)``.

    Evidence must belong to this attempt: the LSF summary that names ``jid``
    ("Subject: Job <jid>:"), which LSF appends to slurm.out after the job's exit
    trap has written FAILED (so wait up to ``wait_s`` for it).  Then either
      * the summary says TERM_ADMIN (killed by root or an administrator), or
      * the job exited with code 134 and the SBD log (mpirun's output, rewritten
        by this attempt) has UCX's "UD endpoint ...: unhandled timeout error",
        and no out-of-memory marker (a rank that died first can make its peers
        time out).
    ``node`` is the summary's first execution host ("" if none).
    """
    if scheduler.get(cfg).name != "lsf" or not jid:
        return None, None
    out = os.path.join(workdir, "slurm.out")
    log = os.path.join(workdir, "sbd_solver_logfile.log")

    def _read(path):
        try:
            with open(path, errors="replace") as fh:
                return fh.read()
        except OSError:
            return ""
    tag = f"Subject: Job {jid}:"
    deadline = time.time() + wait_s
    while True:
        text = _read(out)
        if tag in text or time.time() >= deadline:
            break
        time.sleep(poll_s)
    if tag not in text:
        return None, None
    summary = text[text.index(tag):]
    # drop LSF's copy of the job script ("# LSBATCH: User input" up to the next
    # line of dashes), which could contain anything; TERM_* and "Exited with"
    # follow it
    i = summary.find("# LSBATCH: User input")
    if i >= 0:
        j = summary.find("\n------", i)
        summary = summary[:i] + (summary[j:] if j >= 0 else "")
    m = re.search(r"executed on host\(s\) <(?:\d+\*)?([^>]+)>", summary)
    node = m.group(1) if m else ""
    if "TERM_ADMIN" in summary:
        return node, "TERM_ADMIN"
    if "Exited with exit code 134." in summary:
        sbd = _read(log)
        if ("UD endpoint" in sbd and "unhandled timeout error" in sbd
                and not any(x in sbd for x in _OOM_MARKERS)):
            return node, "UCX UD timeout"
    return None, None


def _keep_attempt_logs(workdir, n):
    """Keep a transient attempt's SBD log and LSF output as ``*.transient<n>``."""
    for f in ("sbd_solver_logfile.log", "slurm.out", "slurm.err"):
        p = os.path.join(workdir, f)
        if os.path.exists(p):
            os.replace(p, f"{p}.transient{n}")


def _submit_one_sbd_job(cfg, workdir, strsa, strsb, norb, with_rdm,
                        verbose=None, job_label="batch"):
    """Submit one SBD diagonalisation Slurm job and block until it finishes.

    ``workdir`` is the per-batch scratch directory.  Writes the alpha/beta
    determinant files, generates the Slurm script, submits, and retries on
    bad nodes (``mpirun_missing.node`` marker) up to ``max_node_retries``
    times.  Returns the path to the batch's SBD log file.
    """
    os.makedirs(workdir, exist_ok=True)

    # Per-batch alpha/beta determinant files (rewritten every call).
    sbd_wrapper.write_into_dets(workdir, sbd_wrapper.gen_dets(strsa, norb), "Alpha")
    sbd_wrapper.write_into_dets(workdir, sbd_wrapper.gen_dets(strsb, norb), "Beta")

    fcidump_path = cfg["__fcidump_path"]   # threaded through cfg for terseness
    cmd = _build_sbd_command(
        cfg, fcidump_path,
        os.path.join(workdir, "AlphaDets.txt"),
        os.path.join(workdir, "BetaDets.txt"),
        with_rdm=with_rdm,
    )

    log_path = os.path.join(workdir, "sbd_solver_logfile.log")
    status_path = os.path.join(workdir, "sbd_job.status")
    node_marker = os.path.join(workdir, "mpirun_missing.node")
    sl = cfg.get(scheduler.get(cfg).name, {}) or {}
    poll = int(sl.get("poll_interval", 15))
    max_node_retries = int(sl.get("max_node_retries", 5))
    max_transient = int(sl.get("transient_retries", 2))

    excluded = []
    t_excluded = []      # nodes of transient failures (not counted as bad nodes)
    retries = 0
    transient = 0
    reason = ""
    while True:
        if os.path.exists(node_marker):
            os.remove(node_marker)
        sh_path = _write_sqd_job_script(
            workdir, cmd, log_path, status_path, cfg,
            job_label=job_label, extra_exclude=excluded + t_excluded)
        with open(status_path, "w") as fh:
            fh.write("SUBMITTED\n")
        jid = _submit_job(sh_path, cfg)
        if verbose:
            verbose.info("  SQD %s: submitted " + scheduler.get(cfg).label + " job %s in %s%s",
                         job_label, jid, workdir,
                         (" [excluding %s]" % ",".join(excluded)) if excluded else "")
        # Wait for this one (the iteration-level orchestration submits in
        # parallel by calling this in a thread; here we just block).
        (_, status), = _wait_for_jobs(
            [status_path], poll_interval=poll,
            jobs=[(status_path, jid, node_marker)], cfg=cfg, verbose=verbose)
        if status.startswith("DONE"):
            # Peaks from this job's resource samples, beside the log.
            try:
                _rp = (resource_probe.summarize(workdir, label=job_label)
                           if resource_probe is not None else None)
                if _rp and verbose:
                    _l = resource_probe.format_peak(_rp)
                    if _l:
                        print('  %s: %s' % (job_label, _l), flush=True)
            except Exception:
                pass
            return log_path

        bad_node, reason = scheduler.read_node_marker(node_marker)
        tries = retries if scheduler.get(cfg).node_checks else len(excluded)
        if bad_node and tries < max_node_retries:
            retries += 1
            if bad_node not in excluded:
                excluded.append(bad_node)
            if verbose and scheduler.get(cfg).node_checks:
                verbose.info("  SQD %s: node %s unusable (%s); resubmitting "
                             "(retry %d/%d), excluding %s",
                             job_label, bad_node, reason, retries,
                             max_node_retries, ",".join(excluded))
            elif verbose:
                verbose.info("  SQD %s: mpirun missing on node %s; resubmitting "
                             "(retry %d/%d), excluding %s",
                             job_label, bad_node, len(excluded),
                             max_node_retries, ",".join(excluded))
            continue
        t_node, t_marker = (_transient_failure(workdir, jid, cfg)
                            if transient < max_transient else (None, None))
        if t_marker:
            transient += 1
            if t_node and t_node not in t_excluded:
                t_excluded.append(t_node)
            _keep_attempt_logs(workdir, transient)
            if verbose:
                verbose.info("  SQD %s: %s on node %s (%s); resubmitting as is "
                             "(transient retry %d/%d), excluding %s",
                             job_label, status, t_node or "?", t_marker, transient,
                             max_transient, ",".join(excluded + t_excluded))
            continue
        note = (scheduler.retry_note(retries, excluded, reason)
                if scheduler.get(cfg).node_checks else "")
        if transient:
            note += f" after {transient} transient retr{'y' if transient == 1 else 'ies'} (excluded {','.join(t_excluded) or '-'})"
        raise RuntimeError(
            f"SQD {job_label} job failed in {workdir} ({status}){note}; see "
            f"{log_path} and slurm.{{out,err}}.")


# What SBD's GPU build writes to its log when it runs out of GPU memory: Thrust's
# bad_alloc ("out of memory"), the CUDA error name, or a failed cuMemcpy when the
# allocation fails inside MPI's CUDA path.
_EXT_SQD_OOM_MARKERS = ("out of memory", "cudaErrorMemoryAllocation",
                        "CUDA: Error in cuMemcpy")


def _submit_ext_sqd_job(cfg, workdir, strsa, strsb, norb, with_rdm,
                        verbose=None, job_label="extsqd", tag="ext-SQD"):
    """Submit the final SBD job; on a CUDA out-of-memory failure, retry it on
    more GPUs (opt-in).

    ``job_label`` / ``tag`` name the job for the scheduler and for this
    function's own messages.  They are parameters because `sqd.ext_sqd: false`
    routes the *plain*-SQD final job through here as well (``plainsqd`` /
    ``plain SQD``): that job solves the recovery loop's own best subspace
    rather than the augmented one, so it is smaller and less likely to run out
    of memory -- but it is the same single SBD job, and a log line claiming
    "ext-SQD" for it would be wrong.

    The augmented ext-SQD subspace can need more GPU memory than any SQD batch.
    With ``sqd.ext_sqd_oom_gpus_per_batch`` unset (or 0), or a CPU build
    (``proc_type: 0``), this is exactly :func:`_submit_one_sbd_job`.  When it is
    set to ``n``, ``n`` is more than ``gpus_per_batch`` and not more than the
    maximum below, a job that fails with
    one of :data:`_EXT_SQD_OOM_MARKERS` in its SBD log is resubmitted with ``n``
    GPUs, then with twice as many while it keeps failing that way, up to
    ``sqd.ext_sqd_oom_max_gpus`` (default ``n``: one retry); a maximum between
    two of ``n``, ``2n``, ``4n``, ... is not itself tried.  Any other failure
    is raised as before, and so is the last out-of-memory failure.

    Ranks per GPU on a retry: ``sqd.ext_sqd_oom_cpus_per_gpu`` if set, otherwise
    the job's rank count divided by the new GPU count, rounded down, at least 1
    (so the rank count is kept when the GPU count divides it).

    Before the first attempt, a log already in ``workdir`` (from an earlier run)
    is moved to ``sbd_solver_logfile.log.earlier``, so that a job that fails
    before SBD starts is not read as out of memory.  Each attempt that is retried
    leaves its log as ``sbd_solver_logfile.<gpus>gpu.log``; the last attempt's
    log stays ``sbd_solver_logfile.log``.
    """
    oom_gpus = int(cfg.get("ext_sqd_oom_gpus_per_batch") or 0)
    if oom_gpus < 1 or int(cfg.get("proc_type", 1)) != 1:
        return _submit_one_sbd_job(cfg, workdir, strsa, strsb, norb, with_rdm,
                                   verbose=verbose, job_label=job_label)
    base_gpus = int(cfg["gpus_per_batch"])
    if oom_gpus <= base_gpus:
        print("[%s] sqd.ext_sqd_oom_gpus_per_batch (%d) is not more than "
              "sqd.gpus_per_batch (%d): no out-of-memory retry"
              % (tag, oom_gpus, base_gpus), flush=True)
        return _submit_one_sbd_job(cfg, workdir, strsa, strsb, norb, with_rdm,
                                   verbose=verbose, job_label=job_label)
    max_gpus = int(cfg.get("ext_sqd_oom_max_gpus") or oom_gpus)
    if max_gpus < oom_gpus:
        print("[%s] sqd.ext_sqd_oom_max_gpus (%d) is less than "
              "sqd.ext_sqd_oom_gpus_per_batch (%d): no out-of-memory retry"
              % (tag, max_gpus, oom_gpus), flush=True)
        return _submit_one_sbd_job(cfg, workdir, strsa, strsb, norb, with_rdm,
                                   verbose=verbose, job_label=job_label)
    per_gpu = cfg.get("ext_sqd_oom_cpus_per_gpu")
    n_ranks = sqd_parallel_layout(cfg)["nranks"]
    log = os.path.join(workdir, "sbd_solver_logfile.log")
    if os.path.exists(log):
        os.replace(log, log + ".earlier")
    cfg_try = cfg
    while True:
        try:
            return _submit_one_sbd_job(cfg_try, workdir, strsa, strsb, norb,
                                       with_rdm, verbose=verbose,
                                       job_label=job_label)
        except RuntimeError:
            try:
                with open(log, errors="replace") as fh:
                    text = fh.read()
            except OSError:
                text = ""
            if not any(m in text for m in _EXT_SQD_OOM_MARKERS):
                raise
            tried = int(cfg_try["gpus_per_batch"])
            ngpu = oom_gpus if cfg_try is cfg else 2 * tried
            if ngpu > max_gpus:
                raise
            os.replace(log, os.path.join(
                workdir, "sbd_solver_logfile.%dgpu.log" % tried))
            cfg_try = dict(cfg, gpus_per_batch=ngpu,
                           cpus_per_gpu=(int(per_gpu) if per_gpu
                                         else max(1, n_ranks // ngpu)))
            # print(), as the ext-SQD reports in _run_ext_sqd: unconditional, and
            # _run_ext_sqd is also callable directly, where `verbose` is None.
            print("[%s] out of GPU memory on %d GPU(s); resubmitting with "
                  "%d GPUs x %d ranks"
                  % (tag, tried, ngpu, cfg_try["cpus_per_gpu"]), flush=True)


def _submit_batches_in_parallel(cfg, batch_workdirs, ci_strings, norb,
                                with_rdm, verbose=None,
                                job_label="batch", loop_carryover=False):
    """Submit a *set* of SBD jobs (one per SQD batch) and wait for all of them.

    Mirrors the parallel batch submission pattern of the original
    ``run-sqd.py`` (each batch's SBD is its own Slurm job; the driver waits
    for the whole wave to finish before moving on).  Bad-node auto-retry is
    handled inside each batch's wait loop, but the submissions for sibling
    batches go out first so they queue concurrently.
    """
    sl = cfg.get(scheduler.get(cfg).name, {}) or {}
    poll = int(sl.get("poll_interval", 15))
    max_node_retries = int(sl.get("max_node_retries", 5))
    fcidump_path = cfg["__fcidump_path"]

    max_transient = int(sl.get("transient_retries", 2))
    excluded_per_batch = [list() for _ in batch_workdirs]
    retries_per_batch = [0 for _ in batch_workdirs]
    transient_per_batch = [0 for _ in batch_workdirs]
    t_excluded_per_batch = [list() for _ in batch_workdirs]
    log_paths = [os.path.join(w, "sbd_solver_logfile.log") for w in batch_workdirs]
    status_paths = [os.path.join(w, "sbd_job.status") for w in batch_workdirs]
    job_ids = [None for _ in batch_workdirs]

    while True:
        # Submit every batch that has not yet succeeded.
        for i, (workdir, (strsa, strsb)) in enumerate(
                zip(batch_workdirs, ci_strings)):
            current = _read_status(status_paths[i])
            if current.startswith("DONE"):
                continue
            # Fresh det files + script + status.  An earlier failed try may
            # have left stale outputs; rewriting them is cheap.
            os.makedirs(workdir, exist_ok=True)
            sbd_wrapper.write_into_dets(workdir, sbd_wrapper.gen_dets(strsa, norb), "Alpha")
            sbd_wrapper.write_into_dets(workdir, sbd_wrapper.gen_dets(strsb, norb), "Beta")
            if loop_carryover:
                for fn in ("co_adet.txt", "co_bdet.txt"):
                    if os.path.exists(os.path.join(workdir, fn)):
                        os.remove(os.path.join(workdir, fn))
            cmd = _build_sbd_command(
                cfg, fcidump_path,
                os.path.join(workdir, "AlphaDets.txt"),
                os.path.join(workdir, "BetaDets.txt"),
                with_rdm=with_rdm, loop_carryover=loop_carryover,
            )
            node_marker = os.path.join(workdir, "mpirun_missing.node")
            if os.path.exists(node_marker):
                os.remove(node_marker)
            sh = _write_sqd_job_script(
                workdir, cmd, log_paths[i], status_paths[i], cfg,
                job_label=f"{job_label}{i:03d}",
                extra_exclude=excluded_per_batch[i] + t_excluded_per_batch[i])
            with open(status_paths[i], "w") as fh:
                fh.write("SUBMITTED\n")
            jid = _submit_job(sh, cfg)
            job_ids[i] = jid
            if verbose:
                verbose.info("  SQD %s[%d]: submitted " + scheduler.get(cfg).label + " job %s in %s%s",
                             job_label, i, jid, workdir,
                             (" [excluding %s]" % ",".join(excluded_per_batch[i]))
                             if excluded_per_batch[i] else "")

        # Block for the whole wave.
        results = _wait_for_jobs(
            status_paths, poll_interval=poll, cfg=cfg, verbose=verbose,
            jobs=[(p, j, os.path.join(w, "mpirun_missing.node"))
                  for p, j, w in zip(status_paths, job_ids, batch_workdirs)])

        # Collect bad-node retries; anything still failing without a node
        # marker (or out of retries) is a hard error.
        any_retry = False
        for i, (path, status) in enumerate(results):
            if status.startswith("DONE"):
                continue
            workdir = batch_workdirs[i]
            marker = os.path.join(workdir, "mpirun_missing.node")
            bad_node, reason = scheduler.read_node_marker(marker)
            tries = (retries_per_batch[i] if scheduler.get(cfg).node_checks
                     else len(excluded_per_batch[i]))
            if bad_node and tries < max_node_retries:
                retries_per_batch[i] += 1
                if bad_node not in excluded_per_batch[i]:
                    excluded_per_batch[i].append(bad_node)
                if verbose and scheduler.get(cfg).node_checks:
                    verbose.info("  SQD %s[%d]: node %s unusable (%s); "
                                 "scheduling retry (%d/%d), excluding %s",
                                 job_label, i, bad_node, reason,
                                 retries_per_batch[i], max_node_retries,
                                 ",".join(excluded_per_batch[i]))
                elif verbose:
                    verbose.info("  SQD %s[%d]: mpirun missing on node %s; "
                                 "scheduling retry (%d/%d), excluding %s",
                                 job_label, i, bad_node,
                                 len(excluded_per_batch[i]), max_node_retries,
                                 ",".join(excluded_per_batch[i]))
                any_retry = True
                continue
            t_node, t_marker = (_transient_failure(workdir, job_ids[i], cfg)
                                if transient_per_batch[i] < max_transient
                                else (None, None))
            if t_marker:
                transient_per_batch[i] += 1
                if t_node and t_node not in t_excluded_per_batch[i]:
                    t_excluded_per_batch[i].append(t_node)
                _keep_attempt_logs(workdir, transient_per_batch[i])
                if verbose:
                    verbose.info("  SQD %s[%d]: %s on node %s (%s); resubmitting "
                                 "as is (transient retry %d/%d), excluding %s",
                                 job_label, i, status, t_node or "?", t_marker,
                                 transient_per_batch[i], max_transient,
                                 ",".join(excluded_per_batch[i] + t_excluded_per_batch[i]))
                any_retry = True
                continue
            note = (scheduler.retry_note(retries_per_batch[i],
                                         excluded_per_batch[i], reason)
                    if scheduler.get(cfg).node_checks else "")
            if transient_per_batch[i]:
                n_t = transient_per_batch[i]
                note += (f" after {n_t} transient retr{'y' if n_t == 1 else 'ies'} "
                         f"(excluded {','.join(t_excluded_per_batch[i]) or '-'})")
            raise RuntimeError(
                f"SQD {job_label}[{i}] failed in {workdir} ({status}){note}; "
                f"inspect {log_paths[i]} and slurm.out/slurm.err.")
        if not any_retry:
            return log_paths


# ---------------------------------------------------------------------------
# SBD-output parsing (one batch -> sci_coeff, addresses, occupancies, RDMs)
# ---------------------------------------------------------------------------
def _parse_sbd_batch_outputs(workdir, norb, nelec, with_rdm):
    """Read one batch's SBD output and assemble the per-batch dict (mirrors
    ``solver.py`` / ``solver_extSQD.py`` from the original SQD post-processing)."""
    log_path = os.path.join(workdir, "sbd_solver_logfile.log")
    mwf_path = os.path.join(workdir, "matrixformwf.txt")

    e_tot = sbd_wrapper.extract_energy(log_path)
    if e_tot is None:
        raise RuntimeError(f"SBD did not report an energy in {log_path}")

    # Fail loudly rather than build a degenerate batch.  sbd_wrapper's readers
    # only print "Error: ... not found" and hand back empty lists, which used
    # to flow through as a batch with a real energy, an empty wavefunction and
    # dimension 0 -- indistinguishable from a batch whose SBD job crashed
    # mid-dump.  A pruned batch must never reach here: the restart path reads
    # its energy and dimension from iteration_summary.json instead (see
    # _reparse_iteration_batches), and an iteration with neither a summary nor
    # a full set of wavefunctions is re-run, not re-parsed.  The dump is
    # matrixformwf.txt, or matrixformwf.bin with sbd_wf_format 'bin'.
    if not any(os.path.isfile(os.path.join(workdir, fn))
               for fn in sbd_wrapper.WF_NAMES):
        status = _read_status(os.path.join(workdir, "sbd_job.status"))
        raise RuntimeError(
            f"SBD reported an energy in {log_path} but wrote no "
            f"{os.path.basename(mwf_path)} in {workdir} "
            f"(sbd_job.status: {status or 'missing'}).  Either the dump "
            f"failed, or the file was removed by prune_scratch and this batch "
            f"should have been restored from iteration_summary.json.")

    from pyscf.fci import selected_ci as _selected_ci

    # The dump (matrixformwf.txt or .bin, sbd_wrapper.read_matrix_form_wf):
    # text column 4 is taken as the beta bitstring (type=0), column 6 as alpha
    # (type=1), as before the binary dump existed.
    sci_coeff, addresses_beta, addresses_alpha = \
        sbd_wrapper.read_matrix_form_wf(workdir)

    ci_strs_alpha_unique = np.unique(addresses_alpha)
    ci_strs_beta_unique = np.unique(addresses_beta)

    # Build the SCI vector and compute the spin 1-RDM for occupancies (PySCF
    # is the same backend the original SQD code uses; SBD only reports MO
    # 1-RDMs, not spin ones).
    sci_coeff_matrix = sci_coeff.reshape(len(ci_strs_alpha_unique),
                                         len(ci_strs_beta_unique))
    civec = _selected_ci._as_SCIvector(
        sci_coeff_matrix, (ci_strs_alpha_unique, ci_strs_beta_unique))
    myci = _selected_ci.SelectedCI()
    dm1s = myci.make_rdm1s(civec, norb, nelec)
    avg_occs = (np.diagonal(dm1s[0]), np.diagonal(dm1s[1]))

    out = {
        "energy": float(e_tot),
        "sci_coeff_flat": sci_coeff,
        "ci_strs_a_nonunique": addresses_alpha,
        "ci_strs_b_nonunique": addresses_beta,
        "ci_strs_a_unique": ci_strs_alpha_unique,
        "ci_strs_b_unique": ci_strs_beta_unique,
        "occupancies": avg_occs,
    }
    if with_rdm:
        rdm1, rdm2 = sbd_wrapper.get_rdm1_and_rdm2(workdir)
        out["rdm1"] = rdm1
        out["rdm2"] = rdm2
    return out


def _parse_sbd_batch_light(workdir):
    """One SQD-loop batch without its dump (``sqd.sbd_carryover``): the energy
    from SBD's log, the dim (n_alpha x n_beta unique strings) from the det
    files, the occupancies from SBD's ``density_alpha`` / ``density_beta`` log
    lines (SBD's 2i / 2i+1 elements, i.e. AlphaDets / BetaDets; sbd_carryover
    requires symmetrize_spin, so the two string sets are identical, and on the
    run measured for this option they agreed with the occupancies
    :func:`_parse_sbd_batch_outputs` gives to 6.1e-15), and SBD's carryover strings
    (``co_adet.txt`` / ``co_bdet.txt``), plus ``workdir``, from which the
    loop re-reads the dump of a batch it needs in full after the loop.
    Raises if any of these is missing, e.g. when the SBD build predates
    ``--carryover_type 4`` and the density lines."""
    log_path = os.path.join(workdir, "sbd_solver_logfile.log")
    e_tot = sbd_wrapper.extract_energy(log_path)
    if e_tot is None:
        raise RuntimeError(f"SBD did not report an energy in {log_path}")

    def n_unique(fn):
        with open(os.path.join(workdir, fn)) as fh:
            return len({l.strip() for l in fh if l.strip()})

    with open(log_path, errors="replace") as fh:
        lines = fh.read().splitlines()

    def density(key):
        found = [l for l in lines if key + " = [" in l]
        if not found:
            raise RuntimeError(f"{log_path}: no '{key}' line (an SBD build "
                               "without --carryover_type 4 and the density "
                               "lines?)")
        body = found[0].split("[", 1)[1].strip().rstrip("]")
        return np.array([float(v) for v in body.split(",")])

    def carry(fn):
        path = os.path.join(workdir, fn)
        if not os.path.isfile(path):
            raise RuntimeError(f"{path} missing (SBD did not write the carryover)")
        with open(path) as fh:
            return np.array(sorted({int(l.strip(), 2) for l in fh if l.strip()}),
                            dtype=np.int64)

    return {
        "energy": float(e_tot),
        "dim": n_unique("AlphaDets.txt") * n_unique("BetaDets.txt"),
        "occupancies": (density("density_alpha"), density("density_beta")),
        "carryover_a": carry("co_adet.txt"),
        "carryover_b": carry("co_bdet.txt"),
        "workdir": workdir,
    }


def _ext_files_format(cfg):
    """``sqd.ext_files_format``: ``txt`` (default) or ``npy``, the format of
    the best-batch files ext-SQD reads and of the ``extSQD_*`` files."""
    fmt = str(cfg.get("ext_files_format", "txt") or "txt").lower()
    if fmt not in ("txt", "npy"):
        raise ValueError(f"sqd.ext_files_format must be txt or npy, not {fmt!r}")
    return fmt


def _ext_sqd_expansion(cfg):
    """``sqd.ext_sqd_expansion``: how ext-SQD adds the single excitations of
    the dominant determinants.  ``qiskit`` (default): qiskit-addon-sqd's
    ``enlarge_batch_from_transitions``; ``pyci``: PyCI, as in the original
    ext-SQD (kept for reproducing earlier runs; PyCI is not a dependency).
    Both give the same alpha and beta strings."""
    val = str(cfg.get("ext_sqd_expansion", "qiskit") or "qiskit").strip().lower()
    if val not in ("qiskit", "pyci"):
        raise ValueError(
            f"sqd.ext_sqd_expansion must be qiskit or pyci, not {val!r}")
    return val


def _single_excitation_closure(strings, norb, chunk=256):
    """The unique strings of ``strings`` plus every string one same-spin
    single excitation away (``a_p^+ a_q``, p != q), as sorted int64.

    Applies qiskit-addon-sqd's ``fermion.enlarge_batch_from_transitions``
    with the identity and all ``norb * (norb - 1)`` hops, to ``chunk`` rows at
    a time (a fixed shape, so JAX compiles once; the last chunk is padded with
    a repeated row), which bounds memory at about ``norb**3 * chunk`` bytes.
    """
    from qiskit_addon_sqd.fermion import enlarge_batch_from_transitions

    norb = int(norb)
    if norb > 63:
        raise ValueError(f"ext-SQD addresses are int64; norb={norb} > 63")
    strings = np.unique(np.asarray(strings, dtype=np.int64))
    if strings.size == 0:
        return strings
    pw = np.left_shift(np.int64(1), np.arange(norb - 1, -1, -1, dtype=np.int64))
    bits = (strings[:, None] & pw[None, :]) != 0           # column 0 = top bit
    hops = [["I"] * norb]
    for p in range(norb):
        for q in range(norb):
            if p != q:
                row = ["I"] * norb
                row[p], row[q] = "+", "-"
                hops.append(row)
    hops = np.array(hops)
    chunk = max(1, min(int(chunk), bits.shape[0]))
    found = []
    for i in range(0, bits.shape[0], chunk):
        block = bits[i:i + chunk]
        if block.shape[0] < chunk:
            block = np.concatenate(
                [block, np.repeat(block[:1], chunk - block.shape[0], axis=0)])
        aug = np.asarray(enlarge_batch_from_transitions(block, hops), dtype=bool)
        found.append(np.unique(aug.astype(np.int64) @ pw))
    return np.unique(np.concatenate(found))


def _expand_singles_qiskit(a_prime, b_prime, norb):
    """ext-SQD's alpha and beta strings with qiskit-addon-sqd: each spin's
    dominant strings and their single excitations.  A determinant's single
    excitations change one spin's string and keep the other, so the unique
    strings per spin of the expanded set are exactly these (what
    :func:`_expand_singles_pyci` returns)."""
    return (_single_excitation_closure(a_prime, norb),
            _single_excitation_closure(b_prime, norb))


def _expand_singles_pyci(a_prime, b_prime, norb, nelec):
    """ext-SQD's alpha and beta strings with PyCI, as in the original ext-SQD
    (``sqd.ext_sqd_expansion: pyci``): every dominant determinant and its
    single excitations, then the unique strings per spin."""
    try:
        import pyci  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "sqd.ext_sqd_expansion: pyci requires the `PyCI` package.  The "
            "default, qiskit, needs no PyCI and gives the same strings."
        ) from exc
    det_array = np.stack((a_prime, b_prime), axis=-1)
    wfn = pyci.fullci_wfn(norb, nelec[0], nelec[1])
    for i in range(det_array.shape[0]):
        wfn.add_det(det_array[i])
    for i in range(det_array.shape[0]):
        wfn.add_excited_dets(1, det_array[i])
    dets_aug = wfn.to_det_array()
    return (np.unique(dets_aug[:, 0]).astype(int),
            np.unique(dets_aug[:, 1]).astype(int))


def _save_ext_array(sqd_workdir, stem, arr, fmt):
    """Write ``<stem>.txt`` (``np.savetxt`` to the path, as before) or
    ``<stem>.npy`` (``np.save``, the array's dtype at full precision, through
    a temporary file and ``os.replace``), then remove the other format's file,
    so that one format is left per stem.  A kill between the two leaves both,
    which :func:`_load_ext_array` refuses; the driver rewrites the root files
    before ext-SQD reads them on every path."""
    final = os.path.join(sqd_workdir, f"{stem}.{fmt}")
    if fmt == "npy":
        tmp = final + ".tmp"
        try:
            with open(tmp, "wb") as fh:  # a path would make np.save append .npy
                np.save(fh, np.asarray(arr))
            os.replace(tmp, final)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
    else:
        np.savetxt(final, arr)
    other = os.path.join(sqd_workdir, f"{stem}.{'txt' if fmt == 'npy' else 'npy'}")
    if os.path.exists(other):
        os.remove(other)


def _load_ext_array(sqd_workdir, stem, as_int=False):
    """Read ``<stem>.npy`` or ``<stem>.txt``, whichever exists (raises if both
    or neither do); with ``as_int`` the result is int64 (the addresses: below
    2**norb, exact through the text's float64)."""
    paths = [os.path.join(sqd_workdir, f"{stem}.{x}") for x in ("npy", "txt")]
    have = [q for q in paths if os.path.isfile(q)]
    if len(have) != 1:
        raise RuntimeError(f"{sqd_workdir}: expected one of {stem}.npy / {stem}.txt, "
                           f"found {[os.path.basename(q) for q in have] or 'neither'}")
    arr = np.load(have[0]) if have[0].endswith(".npy") else np.loadtxt(have[0])
    return arr.astype(np.int64) if as_int else arr


def _write_ext_inputs(sqd_workdir, out, fmt="txt"):
    """Write the three files ext-SQD reads (``_run_ext_sqd``) from one batch's
    full parse: the best batch of the iteration that is the loop's last."""
    _save_ext_array(sqd_workdir, "address_alpha_for_lowest_energy_batch",
                    out["ci_strs_a_nonunique"], fmt)
    _save_ext_array(sqd_workdir, "address_beta_for_lowest_energy_batch",
                    out["ci_strs_b_nonunique"], fmt)
    _save_ext_array(sqd_workdir, "sci_vector_for_lowest_energy_batch",
                    out["sci_coeff_flat"], fmt)


# ---------------------------------------------------------------------------
# SQD configuration recovery loop -- mirrors fermion_local.diagonalize_*
# ---------------------------------------------------------------------------
def _unique_with_order_preserved(vals: np.ndarray) -> np.ndarray:
    """Match fermion_local._unique_with_order_preserved."""
    _, indices = np.unique(vals, return_index=True)
    indices.sort()
    return vals[indices]


def _select_ci_strings(raw_bitstrings, raw_probs, current_occupancies,
                       n_alpha, n_beta, samples_per_batch, num_batches,
                       symmetrize_spin, max_dim_a, max_dim_b,
                       include_a, include_b,
                       carryover_strings_a, carryover_strings_b, rng, norb):
    """Reproduce the per-iteration CI-string construction of
    ``fermion_local.diagonalize_fermionic_hamiltonian`` (post-selection,
    subsampling, configuration recovery, carryover, optional spin
    symmetrisation).
    """
    from qiskit_addon_sqd.subsampling import (
        postselect_by_hamming_right_and_left, subsample)
    from qiskit_addon_sqd.configuration_recovery import recover_configurations
    from qiskit_addon_sqd.counts import bitstring_matrix_to_integers

    if current_occupancies is None:
        bitstrings, probs = postselect_by_hamming_right_and_left(
            raw_bitstrings, raw_probs,
            hamming_right=n_alpha, hamming_left=n_beta)
        if not bitstrings.size:
            raise ValueError(
                "The input bit array did not contain any valid bitstrings "
                "(no entries with the correct alpha/beta Hamming weight).  "
                "Either pre-seed `initial_occupancies` or feed a better sample.")
    else:
        bitstrings, probs = recover_configurations(
            raw_bitstrings, raw_probs, current_occupancies,
            n_alpha, n_beta, rand_seed=rng)

    subsamples = subsample(
        bitstrings, probs,
        samples_per_batch=samples_per_batch,
        num_batches=num_batches,
        rand_seed=rng)

    ci_strings = []
    for samples in subsamples:
        samples_a, counts_a = np.unique(
            bitstring_matrix_to_integers(samples[:, norb:]), return_counts=True)
        samples_b, counts_b = np.unique(
            bitstring_matrix_to_integers(samples[:, :norb]), return_counts=True)
        if symmetrize_spin:
            samples_merged = np.concatenate((samples_a, samples_b))
            counts_merged = np.concatenate((counts_a, counts_b))
            samples_sorted = samples_merged[np.argsort(counts_merged)[::-1]]
            strs = np.concatenate(
                (include_a, include_b, carryover_strings_a, samples_sorted))
            strs_a = strs_b = _unique_with_order_preserved(strs)[:max_dim_a]
        else:
            samples_a = samples_a[np.argsort(counts_a)[::-1]]
            samples_b = samples_b[np.argsort(counts_b)[::-1]]
            strs_a = np.concatenate((include_a, carryover_strings_a, samples_a))
            strs_b = np.concatenate((include_b, carryover_strings_b, samples_b))
            strs_a = _unique_with_order_preserved(strs_a)[:max_dim_a]
            strs_b = _unique_with_order_preserved(strs_b)[:max_dim_b]
        strs_a.sort()
        strs_b.sort()
        ci_strings.append((strs_a, strs_b))
    return ci_strings


def _hf_address(norb: int, nelec_spin: int) -> Optional[int]:
    """Address of the closed-shell HF determinant for the (norb, nelec_spin)
    sector, or ``None`` when norb < nelec_spin (caller's error)."""
    n_zeros = norb - nelec_spin
    if n_zeros < 0:
        return None
    bitstring = ("0" * n_zeros) + ("1" * nelec_spin)
    return int(bitstring, 2)


# ---------------------------------------------------------------------------
# Scratch pruning (disk-storage optimisation) + durable per-iteration summary
# ---------------------------------------------------------------------------
_ITER_SUMMARY = "iteration_summary.json"

# Per-batch scratch our code never reads back once a batch is DONE -- safe to
# delete under any pruning level (Tier 1).  slurm.out / slurm.err /
# sbd_solver_logfile.log / sbd_job.status are intentionally NEVER pruned.
#
# Defined in `scratch_pruning` and aliased here, because `external_sci` needs
# the identical list for the SCI_SBD path and cannot import this module (that
# would pull qiskit's dependency chain into runs with no quantum sampling).
# The aliases keep the existing private names working unchanged.
_PRUNE_SAFE_FILES = scratch_pruning.PRUNE_SAFE_FILES
_try_remove = scratch_pruning.try_remove


def _iteration_summary_path(iter_dir):
    return os.path.join(iter_dir, _ITER_SUMMARY)


def _read_iteration_summary(iter_dir):
    """Parsed ``iteration_summary.json`` for ``iter_dir``, or ``None``."""
    p = _iteration_summary_path(iter_dir)
    if not os.path.isfile(p):
        return None
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _batch_dim(out):
    """Subspace dimension of one SQD batch: ``n_alpha_strings * n_beta_strings``.

    A restart-reparsed non-best batch carries only its energy and dimension
    from ``iteration_summary.json`` (Tier-2 pruning removed its wavefunction),
    so fall back to the recorded value rather than recomputing from strings
    that are no longer on disk.

    The arrays must be non-EMPTY to be believed, not merely present.  A parse
    of a pruned batch returns empty ``ci_strs_*`` arrays rather than omitting
    them, so a bare ``"ci_strs_a_unique" in out`` test made this fall-back
    unreachable and reported ``0`` for every pruned batch -- which is how a
    restart used to print ``Subspace dimension: 0`` with the true dimension
    sitting in the summary on disk.
    """
    a = out.get("ci_strs_a_unique")
    b = out.get("ci_strs_b_unique")
    if a is not None and b is not None and a.size and b.size:
        return int(a.size * b.size)
    return out.get("dim")


def _print_iteration_batches(it, iterations, batch_outputs, best_in_iter,
                             converged):
    """Print every batch's energy and subspace dimension for one iteration.

    Written to stdout (the driver's log), not through the Vayesta logger, so
    the block keeps its shape instead of being prefixed line by line.

    This is deliberately OFF for the fragmented run modes: a protein single
    point has hundreds of fragments times ``n_batches`` times ``iterations``
    batches, and printing all of them buries the run.  ``run_mode: fcidump``
    solves exactly one Hamiltonian and exists for studying SQD's behaviour on
    it, so there the detail is the point -- see ``__report_batches`` in
    :func:`solve_with_sqd`.

    ``Subsample`` is labelled by the batch index, 0-based, matching both the
    ``batch_<NNN>/`` directory names and the "Lowest energy batch index" line
    below it.  Energies print at full float precision because this is an
    analysis tool: batch-to-batch differences are often in the last digits,
    and rounding them away would hide exactly what the report is for.
    """
    print(f"[SQD] iteration {it}/{iterations}: {len(batch_outputs)} batch(es)")
    for out in sorted(batch_outputs, key=lambda o: o["batch_idx"]):
        print(f"        Subsample {out['batch_idx']}")
        print(f"                Energy: {float(out['energy'])!r}")
        print(f"                Subspace dimension: {_batch_dim(out)}")
    print(f"Lowest energy batch index: {int(best_in_iter['batch_idx'])}")
    print(f"Lowest total energy value: {float(best_in_iter['energy'])!r}")
    if converged:
        print(f"[SQD] converged at iteration {it}")


def report_batch_history(sqd_workdir, tag="fcidump"):
    """Print the whole SQD batch history, read back from the per-iteration
    ``iteration_summary.json`` records.

    Complements :func:`_print_iteration_batches`, which reports each iteration
    as it completes: this is the across-iteration view, printed once at the
    end, and it works from the durable on-disk records so it is identical
    whether the run went straight through or resumed from a restart.

    The ``spread`` column is the energy range across the batches of one
    iteration.  It is the number to watch when judging SQD on a given
    Hamiltonian: it measures how much the answer depends on *which* sample was
    drawn, so a spread that stays large while the lowest energy stops moving
    means the subspace is still sampling-limited rather than converged.

    Returns the parsed per-iteration records (empty list when none are on
    disk, e.g. a run that failed before its first iteration finished).
    """
    rows = []
    for d in sorted(glob.glob(os.path.join(sqd_workdir, "iter_*"))):
        rec = _read_iteration_summary(d)
        if rec:
            rows.append(rec)
    if not rows:
        # The upstream engine keeps no iter_*/ directories -- its per-iteration
        # history lives in the loop-completion record instead.  Without this
        # fallback an `engine: upstream` run reported "no iteration summaries
        # found" and printed nothing, although the history was on disk.
        rows = _history_rows_from_loop_record(sqd_workdir)
    if not rows:
        print(f"[{tag}] no SQD iteration summaries found under {sqd_workdir}")
        return rows

    print(f"\n[{tag}] SQD batch history ({sqd_workdir})")
    print("  %4s %8s %22s %12s %14s %13s"
          % ("iter", "batches", "lowest E (Ha)", "best batch", "dim(best)",
             "spread (mHa)"))
    print("  " + "-" * 78)
    best_overall = None
    for r in rows:
        energies = [float(e) for e in r.get("energies") or []]
        dims = r.get("dims") or []
        bb = int(r.get("best_batch", -1))
        spread = (max(energies) - min(energies)) * 1000.0 if energies else 0.0
        dim_best = dims[bb] if 0 <= bb < len(dims) else None
        print("  %4d %8d %22.12f %12d %14s %13.6f"
              % (int(r["iteration"]), int(r.get("n_batches", len(energies))),
                 float(r["best_energy"]), bb, dim_best, spread))
        if best_overall is None or float(r["best_energy"]) < best_overall[0]:
            best_overall = (float(r["best_energy"]), int(r["iteration"]), bb)
    if best_overall is not None:
        print("  lowest over all iterations: %.12f Ha "
              "(iteration %d, batch %d)" % best_overall)
    if rows and rows[-1].get("converged"):
        print("  the loop reported convergence on its last iteration")
    else:
        print("  the loop did NOT report convergence -- it stopped at the "
              "iteration cap (sqd.iterations)")
    return rows


def _history_rows_from_loop_record(sqd_workdir):
    """Per-iteration rows for :func:`report_batch_history`, from the upstream
    engine's loop-completion record.

    Shaped to match ``iteration_summary.json`` so the report needs no second
    code path.  ``best_batch`` is recovered as the index of the lowest energy
    in that iteration, which is the same thing the legacy record stores
    explicitly.  ``converged`` is not per-iteration information here, so only
    the last row can carry it, and it is reported as true only if the loop
    stopped before its iteration cap.
    """
    rec = _read_fingerprint(os.path.join(sqd_workdir, _LOOP_RECORD))
    if not isinstance(rec, dict):
        return []
    history = rec.get("history") or []
    rows = []
    for h in history:
        energies = [float(e) for e in (h.get("energies") or [])]
        if not energies:
            continue
        best = min(range(len(energies)), key=lambda i: energies[i])
        rows.append({
            "iteration": int(h.get("iteration", len(rows) + 1)),
            "n_batches": len(energies),
            "best_batch": best,
            "best_energy": float(h.get("best_energy", energies[best])),
            "energies": energies,
            "dims": list(h.get("dims") or []),
            "best_occupancies": None,
            "converged": False,
        })
    if rows:
        # Upstream stops either on convergence or at max_iterations, and
        # exposes no explicit flag.  A run that used fewer iterations than its
        # cap stopped early, so it converged; one that used all of them is
        # reported as having reached the cap, which is true either way.
        rows[-1]["converged"] = bool(rec.get("converged"))
    return rows


def _write_iteration_summary(iter_dir, it, batch_outputs, best_in_iter,
                             converged):
    """Persist a small, durable per-iteration record: every batch's energy and
    subspace dimension, which batch was lowest, and that batch's orbital
    occupancies.

    This is the restart-proof, analysis-friendly replacement for the
    lowest-energy-batch info that otherwise lived only in the run log (which a
    restart overwrites).  It also lets the restart re-parse rebuild loop state
    after Tier-2 pruning has removed the non-best batches' wavefunctions.

    Rewriting is NON-DESTRUCTIVE.  A restart re-parses the iteration and lands
    here again, but a pruned batch can no longer supply its dimension, so a
    plain overwrite replaced a recorded dimension with ``null`` -- the durable
    record degrading a little on every restart, which is the opposite of its
    purpose.  Any value already on disk therefore wins over a missing one.
    """
    _dim = _batch_dim

    dims = [_dim(o) for o in batch_outputs]
    prior = _read_iteration_summary(iter_dir) or {}
    prior_dims = prior.get("dims") or []
    for j, d in enumerate(dims):
        if not d and j < len(prior_dims) and prior_dims[j]:
            dims[j] = prior_dims[j]

    occ = best_in_iter.get("occupancies")
    occupancies = ([np.ravel(occ[0]).tolist(), np.ravel(occ[1]).tolist()]
                   if occ is not None else prior.get("best_occupancies"))
    summary = {
        "iteration": int(it),
        "n_batches": len(batch_outputs),
        "best_batch": int(best_in_iter["batch_idx"]),
        "best_energy": float(best_in_iter["energy"]),
        "energies": [float(o["energy"]) for o in batch_outputs],
        "dims": dims,
        "best_occupancies": occupancies,
        "converged": bool(converged),
    }
    with open(_iteration_summary_path(iter_dir), "w") as fh:
        json.dump(summary, fh, indent=2)


def _prune_iteration_scratch(iter_dir, n_batches, best_batch_idx, level,
                             verbose=None):
    """Delete disk-heavy per-batch scratch once the iteration's durable summary
    is written.

    ``level``:
      * ``'safe'``       -- Tier 1: delete regenerated inputs + SBD dead-weight
                            outputs our code never reads; keep every
                            dump (``matrixformwf.txt`` or ``.bin``, with the
                            det files a ``.bin`` needs; restart / analysis untouched).
      * ``'aggressive'`` -- Tier 1 PLUS the non-best batches' dumps
                            (the loop only ever needs the best batch's full
                            wavefunction; the others' energy/dim survive in
                            ``iteration_summary.json``).

    ``slurm.out`` / ``slurm.err`` / ``sbd_solver_logfile.log`` / ``sbd_job.status``
    are always kept.
    """
    if level not in ("safe", "aggressive"):
        return
    removed = 0
    for j in range(n_batches):
        w = os.path.join(iter_dir, f"batch_{j:03d}")
        if not os.path.isdir(w):
            continue
        # Tier 1 keeps a batch's det files while it keeps a .bin dump (they
        # give its string order); Tier 2 takes them along with the .bin.
        removed += scratch_pruning.prune_tier1(w)
        if level == "aggressive" and j != best_batch_idx:
            removed += scratch_pruning.prune_wf_dump(w)
    if verbose and removed:
        verbose.info("  SQD: pruned %d scratch file(s) in %s (prune_scratch=%s)",
                     removed, os.path.basename(iter_dir), level)


def resolve_prune_level(sqd_cfg):
    """Validated ``sqd.prune_scratch``: one of ``none`` / ``safe`` /
    ``aggressive``.

    Thin alias for :func:`scratch_pruning.resolve_prune_level`, kept so both
    SQD engines and the SCI_SBD path normalise the knob identically -- an
    unrecognised value degrades to ``none`` everywhere, because pruning is a
    disk optimisation and a typo must never delete more than was asked for.
    """
    return scratch_pruning.resolve_prune_level(sqd_cfg)


def _prune_upstream_call_scratch(call_dir, n_batches, level, verbose=None):
    """Tier-1 pruning for one ``upstream_call_<NNNN>/`` directory.

    **Tier 1 only, deliberately: while the loop is still running
    ``aggressive`` can do no more than ``safe``.**  Tier 2 deletes the
    non-best batches' ``matrixformwf.txt`` (or ``.bin``), which
    is sound for the legacy engine because once an iteration's
    ``iteration_summary.json`` is written nothing ever needs those
    wavefunctions again.  Under the upstream engine it is NOT sound:
    ``_run_sqd_iterations_upstream`` has no "already finished" shortcut, so a
    restart *replays* qiskit-addon-sqd's loop, and on every replayed call
    ``sci_solver`` must hand back a full ``SCIResult`` -- amplitudes included
    -- for **every** subspace, served from these very directories.  Deleting
    the non-best wavefunctions would leave a restart unable to reconstruct
    calls it is required to reproduce, and it would fail part-way through the
    replay rather than up front.

    Tier 1 alone is nearly worthless on disk: measured on the CCF upstream
    run, a batch directory is 7.4 MB of ``matrixformwf.txt`` and ~18 KB of
    everything Tier 1 removes, so this recovers about **0.25%**.  The rest is
    reclaimed by :func:`prune_completed_calls` once the loop-completion
    record makes the replay unnecessary -- which is after the loop ends, not
    here.
    """
    if level not in ("safe", "aggressive"):
        return 0
    removed = 0
    for j in range(n_batches):
        # batch_<j>, not batch_<j:03d>: the upstream call directories use the
        # unpadded name that `_make_sci_solver` creates.  Getting this wrong
        # would silently prune nothing, which is how the knob came to do
        # nothing in the first place.
        w = os.path.join(call_dir, "batch_%d" % j)
        if not os.path.isdir(w):
            continue
        # Keeps the det files of a batch with a .bin dump: a replay reads the
        # .bin with them.
        removed += scratch_pruning.prune_tier1(w)
    if removed and verbose:
        verbose.info("  SQD/upstream: pruned %d scratch file(s) in %s "
                     "(prune_scratch=%s, Tier 1 only)",
                     removed, os.path.basename(call_dir), level)
    return removed


def prune_completed_calls(sqd_workdir, verbose=None):
    """Tier 2 for the upstream engine: drop every per-batch wavefunction.

    **Only safe to call once the loop-completion record is on disk**, which is
    what this function's whole correctness argument rests on.  Before that
    record exists, a restart replays qiskit-addon-sqd's loop and has to
    re-serve every batch from these directories.  After it exists, a restart
    returns the stored result and never asks for a batch again -- so the
    per-batch ``matrixformwf.txt`` (or ``.bin``) files are dead weight.

    This goes further than the legacy engine's Tier 2, which keeps the
    lowest-energy batch of each iteration.  Here nothing needs keeping: the
    converged best state lives in the record's ``.npz`` and in the three
    ``*_for_lowest_energy_batch.txt`` files that ext-SQD reads, and every
    batch's energy and subspace dimension survives in the record's
    ``history``.  So this reclaims essentially all of the SQD scratch rather
    than the ~67% three batches would give.

    The SBD logs, the status files and the subspace fingerprints are kept, so
    a finished run can still be audited -- just not replayed.

    The precondition is **checked here, not assumed**.  Calling this before
    the record is written would leave a cluster that can neither be replayed
    (its batches are gone) nor resumed (no record) -- recoverable only by
    rerunning it from scratch.  Relying on call order to prevent that is the
    kind of invariant that survives review and then dies in a refactor, so
    this refuses instead.
    """
    if not loop_record_present(sqd_workdir):
        print("[SQD/upstream] prune_scratch=aggressive: NOT pruning %s -- "
              "there is no loop-completion record, so a restart would still "
              "need to replay these batches.  (This is a safety refusal: the "
              "record is written first, then the scratch is pruned.)"
              % sqd_workdir)
        return 0
    removed = 0
    for call_dir in sorted(glob.glob(
            os.path.join(sqd_workdir, _UPSTREAM_CALL_PREFIX + "*"))):
        for w in sorted(glob.glob(os.path.join(call_dir, "batch_*"))):
            # The dump, matrixformwf.txt or .bin (with the det files a .bin
            # kept).
            removed += scratch_pruning.prune_wf_dump(w)
            # Tier 1 again, for batches served from disk on a replay: those
            # never passed through the in-loop pruning in this process.
            removed += scratch_pruning.prune_tier1(w)
    # print(), not verbose.info(): "your wavefunctions were deleted on
    # purpose" is not a line to lose behind a logger that may be absent, and
    # the message below says more than the logger twin it replaced.
    if removed:
        print("[SQD/upstream] prune_scratch=aggressive: removed %d scratch "
              "file(s) in %s now that the loop-completion record makes the "
              "replay unnecessary" % (removed, sqd_workdir))
    return removed


def _wf_dump_readable(w):
    """True iff ``w`` holds exactly one SBD dump, with the det files if it is
    the binary one (:func:`sbd_wrapper.read_matrix_form_wf`)."""
    there = [fn for fn in sbd_wrapper.WF_NAMES if os.path.isfile(os.path.join(w, fn))]
    if len(there) != 1:
        return False
    if there[0] == sbd_wrapper.WF_BIN:
        return all(os.path.isfile(os.path.join(w, fn))
                   for fn in ("AlphaDets.txt", "BetaDets.txt"))
    return True


def _iter_all_batches_done(iter_dir, n_batches):
    """True iff the iteration is complete on disk.

    A durable ``iteration_summary.json`` (written only after every batch parsed
    successfully; with ``sqd.sbd_carryover`` a batch's parse reads its log,
    det and carryover files, not its dump) is authoritative and also survives Tier-2 pruning, which
    removes the non-best dumps.  Absent a summary (legacy /
    unpruned runs) fall back to the original check: every batch has a DONE
    ``sbd_job.status`` and one readable dump (:func:`_wf_dump_readable`).
    """
    if _read_iteration_summary(iter_dir) is not None:
        return True
    for j in range(n_batches):
        w = os.path.join(iter_dir, f"batch_{j:03d}")
        status_file = os.path.join(w, "sbd_job.status")
        if not _read_status(status_file).startswith("DONE"):
            return False
        if not _wf_dump_readable(w):
            return False
    return True


def _scan_completed_sqd_iterations(sqd_workdir, iterations, n_batches):
    """Walk ``iter_001, iter_002, ...`` and return the number of CONSECUTIVE
    fully-DONE iterations at the start of the sequence.  Restart resumes
    from ``it_done + 1``; iterations after the first partial one are
    ignored (they would carry stale batch outputs incompatible with the
    resumed RNG state).
    """
    it_done = 0
    for it in range(1, iterations + 1):
        iter_dir = os.path.join(sqd_workdir, f"iter_{it:03d}")
        if not os.path.isdir(iter_dir):
            break
        if not _iter_all_batches_done(iter_dir, n_batches):
            break
        it_done = it
    return it_done


def _reparse_iteration_batches(sqd_workdir, it, n_batches, norb, nelec):
    """Parse the SBD outputs of every batch in ``iter_<it>/`` and return
    the ``batch_outputs`` list in the shape produced by the fresh
    iteration loop.  Used by the restart path to reconstruct loop state
    without resubmitting the SBD jobs.

    When a Tier-2 ``iteration_summary.json`` is present the non-best batches'
    wavefunctions have been pruned, so their energy (and dimension) are taken
    from the summary and only the best batch's full dump (``matrixformwf.txt``
    or ``.bin``) is re-parsed -- which is all the loop ever consumes from a non-best batch (only
    the minimum-energy batch feeds the carryover / occupancies / global best).
    """
    iter_dir = os.path.join(sqd_workdir, f"iter_{it:03d}")
    summary = _read_iteration_summary(iter_dir)
    if summary is not None and summary.get("energies") is not None:
        best_j = int(summary["best_batch"])
        energies = summary["energies"]
        dims = summary.get("dims") or [None] * n_batches
        batch_outputs = []
        for j in range(n_batches):
            if j == best_j:
                out = _parse_sbd_batch_outputs(
                    os.path.join(iter_dir, f"batch_{j:03d}"),
                    norb, nelec, with_rdm=False)
            else:
                out = {"energy": float(energies[j]),
                       "dim": dims[j] if j < len(dims) else None,
                       "pruned": True}
            out["batch_idx"] = j
            batch_outputs.append(out)
        return batch_outputs
    # Legacy / unpruned iteration: re-read every batch fully.
    batch_outputs = []
    for j in range(n_batches):
        w = os.path.join(iter_dir, f"batch_{j:03d}")
        out = _parse_sbd_batch_outputs(w, norb, nelec, with_rdm=False)
        out["batch_idx"] = j
        batch_outputs.append(out)
    return batch_outputs


def _apply_iteration_outputs(batch_outputs, it, sqd_workdir,
                             current_energy, current_occupancies,
                             best_energy, best_outputs,
                             energy_tol, occupancies_tol,
                             carryover_threshold, symmetrize_spin,
                             verbose=None, sbd_carryover=False,
                             ext_fmt="txt"):
    """Given one iteration's ``batch_outputs`` list, update the loop state:

    * write the best-batch artefacts at the workdir root
      (``address_alpha/beta_...txt``, ``sci_vector_...txt``; ``.npy`` with
      ``ext_files_format: npy``), unless
      ``sbd_carryover`` (then they are written once after the loop);
    * run the convergence check against the previous iteration;
    * on non-terminal iterations, refresh ``current_orbital_occupancies.txt``
      and recompute the carryover strings.

    Returns a dict with the new ``current_energy``, ``current_occupancies``,
    ``best_energy``, ``best_outputs``, ``carryover_a``, ``carryover_b``,
    ``best_in_iter``, and ``converged`` fields.  Shared between the fresh
    submission branch and the workflow-restart re-parse branch so both
    paths produce identical on-disk state and identical loop invariants.
    """
    best_in_iter = min(batch_outputs, key=lambda o: o["energy"])

    # No per-batch reporting here.  `_print_iteration_batches` already prints
    # exactly this -- each batch's energy and subspace dimension -- as a
    # formatted block, from both the fresh and the restart-reparse paths, and
    # it is gated on `sqd.report_batches` because a fragmented run has
    # n_fragments x n_batches x iterations of them.  This function used to
    # duplicate it behind `if verbose:`, which printed nothing only because
    # no logger was ever passed; once one is, that becomes a double report
    # with no way to turn it off.

    if best_energy is None or best_in_iter["energy"] < best_energy:
        best_energy = best_in_iter["energy"]
        best_outputs = best_in_iter

    # --- write the best-batch artefacts at the SQD workdir root -----------
    # (these are the inputs ext-SQD reads via the original code path; with
    # sbd_carryover they are written once, after the loop, by
    # _write_ext_inputs from the last iteration's best batch)
    if not sbd_carryover:
        _write_ext_inputs(sqd_workdir, best_in_iter, ext_fmt)

    # --- convergence check (energy + occupancies, like run-sqd.py) --------
    converged = False
    if (current_energy is not None
            and abs(current_energy - best_in_iter["energy"]) < energy_tol
            and current_occupancies is not None
            and np.linalg.norm(
                np.ravel(current_occupancies)
                - np.ravel(best_in_iter["occupancies"]),
                ord=np.inf) < occupancies_tol):
        if verbose:
            verbose.info("[SQD] converged at iteration %d "
                         "(dE=%.2e, docc=%.2e)",
                         it,
                         abs(current_energy - best_in_iter["energy"]),
                         np.linalg.norm(
                             np.ravel(current_occupancies)
                             - np.ravel(best_in_iter["occupancies"]),
                             ord=np.inf))
        converged = True

    new_current_energy = current_energy
    new_current_occupancies = current_occupancies
    carryover_a: np.ndarray = np.array([], dtype=np.int64)
    carryover_b: np.ndarray = np.array([], dtype=np.int64)
    if not converged:
        new_current_energy = best_in_iter["energy"]
        new_current_occupancies = best_in_iter["occupancies"]
        np.savetxt(os.path.join(sqd_workdir, "current_orbital_occupancies.txt"),
                   new_current_occupancies)

        # --- carryover strings for the next iteration ---------------------
        if sbd_carryover and "carryover_a" in best_in_iter:
            # SBD's selection (--carryover_type 4: the rule below); the union
            # of both spins, as the symmetrize_spin branch below (which
            # sbd_carryover requires); the order only matters for max_dim,
            # which it excludes.
            carryover_a = carryover_b = np.unique(np.concatenate(
                (best_in_iter["carryover_a"], best_in_iter["carryover_b"])))
        else:
            amps = best_in_iter["sci_coeff_flat"].reshape(
                best_in_iter["ci_strs_a_unique"].size,
                best_in_iter["ci_strs_b_unique"].size)
            flat = amps.reshape(-1)
            order = np.argsort(np.abs(flat))
            cut = np.searchsorted(np.abs(flat), carryover_threshold, sorter=order)
            keep = order[cut:]
            _, nb = amps.shape
            a_idx, b_idx = np.divmod(keep, nb)
            a_idx = np.unique(a_idx)
            b_idx = np.unique(b_idx)
            car_a = best_in_iter["ci_strs_a_unique"][a_idx]
            car_b = best_in_iter["ci_strs_b_unique"][b_idx]
            weights_a = np.sum(np.abs(amps[a_idx]) ** 2, axis=1)
            weights_b = np.sum(np.abs(amps[:, b_idx]) ** 2, axis=0)
            if symmetrize_spin:
                merged = np.concatenate((car_a, car_b))
                merged_w = np.concatenate((weights_a, weights_b))
                merged = merged[np.argsort(merged_w)[::-1]]
                carryover_a = carryover_b = _unique_with_order_preserved(merged)
            else:
                carryover_a = car_a[np.argsort(weights_a)[::-1]]
                carryover_b = car_b[np.argsort(weights_b)[::-1]]

    return {
        "best_in_iter": best_in_iter,
        "best_energy": best_energy,
        "best_outputs": best_outputs,
        "current_energy": new_current_energy,
        "current_occupancies": new_current_occupancies,
        "carryover_a": carryover_a,
        "carryover_b": carryover_b,
        "converged": converged,
    }


def _run_sqd_iterations(sqd_cfg: dict, sqd_workdir: str, norb: int,
                        nelec, fcidump_path: str, count_dict_path: str,
                        verbose=None, restart: bool = False) -> dict:
    """Reproduce ``run-sqd.py``: configuration recovery + per-batch SBD jobs.

    Returns the lowest-energy-batch outputs (strings + sci vector +
    occupancies) of the best iteration, plus the per-iteration history for
    diagnostics.  All intermediate files live under
    ``sqd_workdir/iter_<NNN>/``.

    Restart behaviour
    -----------------
    When ``restart`` is true the driver-level workflow-restart flag
    (``calculation.restart``) is on.  The routine scans
    ``sqd_workdir/iter_<NNN>/`` for iterations whose *every* batch has a
    ``sbd_job.status`` file of value ``DONE`` and a readable dump
    (:func:`_wf_dump_readable`) on disk, re-parses them to rebuild the loop state
    (``best_outputs``, ``current_energy``, ``current_occupancies``, the
    carryover strings), and resumes submission from the first
    NOT-fully-DONE iteration.  Any partial ``iter_<K>/`` directory
    beyond the last fully-DONE iteration is deleted before submitting,
    so stale batch outputs from a crashed run do not shadow the fresh
    re-randomised batches produced by ``_select_ci_strings`` on the
    resumed side.  Note that the RNG (``sqd.seed``) advances only on the
    resumed iterations; a mid-loop restart therefore produces a
    slightly different (but equally valid) sequence than a fresh run
    would.
    """
    n_alpha, n_beta = nelec
    if sqd_cfg.get("symmetrize_spin", True) and n_alpha != n_beta:
        raise ValueError(
            "sqd.symmetrize_spin is only supported when n_alpha == n_beta")

    iterations = int(sqd_cfg.get("iterations", 5))
    n_batches = int(sqd_cfg.get("n_batches", 2))
    samples_per_batch = int(sqd_cfg.get("samples_per_batch", 200))
    energy_tol = float(sqd_cfg.get("energy_tol", 1.0e-8))
    # Scratch-pruning level (disk-storage optimisation).  'none' keeps every
    # file (historical default); 'safe' deletes regenerated inputs + SBD
    # dead-weight our code never reads; 'aggressive' additionally keeps only the
    # best batch's wavefunction per iteration.  The durable iteration_summary.json
    # is written at EVERY level (it is the restart-proof lowest-energy-batch
    # record) so restart + per-iteration analysis survive pruning.
    prune_level = resolve_prune_level(sqd_cfg)
    # Per-batch detail to stdout.  Set by solve_with_sqd: on for
    # run_mode: fcidump (one Hamiltonian, studied closely), off for the
    # fragmented modes (hundreds of fragments would bury the log), and
    # overridable with sqd.report_batches either way.
    report_batches = bool(sqd_cfg.get("__report_batches", False))
    occupancies_tol = float(sqd_cfg.get("occupancies_tol", 1.0e-5))
    carryover_threshold = float(sqd_cfg.get("carryover_threshold", 1.0e-4))
    symmetrize_spin = bool(sqd_cfg.get("symmetrize_spin", True))
    add_hf_string = bool(sqd_cfg.get("add_hf_string", True))
    seed = sqd_cfg.get("seed", None)

    max_dim = sqd_cfg.get("max_dim", None)
    if max_dim is None:
        max_dim_a = max_dim_b = None
    elif isinstance(max_dim, (list, tuple)):
        max_dim_a, max_dim_b = int(max_dim[0]), int(max_dim[1])
    else:
        max_dim_a = max_dim_b = int(max_dim)

    # --- starting strings ---------------------------------------------------
    # include_a / include_b are ALWAYS-included strings (across every
    # iteration).  With the workflow-level restart in place the SQD block no
    # longer takes an explicit sqd_restart flag; on restart the routine picks
    # up where the crashed run stopped iteration-by-iteration from disk,
    # so include_a/include_b are seeded the same way as on a fresh run
    # (the HF determinant, if requested).
    include_a: np.ndarray = np.array([], dtype=np.int64)
    include_b: np.ndarray = np.array([], dtype=np.int64)
    if add_hf_string:
        hf_a = _hf_address(norb, n_alpha)
        hf_b = _hf_address(norb, n_beta)
        if hf_a is None or hf_b is None:
            raise ValueError(
                f"SQD: cannot build HF string for (norb={norb}, "
                f"nelec={nelec}); a cluster cannot host more electrons than orbitals.")
        include_a = np.array([hf_a], dtype=np.int64)
        include_b = np.array([hf_b], dtype=np.int64)

    # --- parse the counts dictionary -> raw bitstrings + probabilities -----
    with open(count_dict_path, "r") as fh:
        count_text = fh.read().replace("\n", "")
    counts = json.loads(count_text.replace("'", '"'))

    try:
        from qiskit_addon_sqd.counts import counts_to_arrays
    except ImportError as exc:
        raise ImportError(
            "SQD post-processing requires the `qiskit_addon_sqd` package.  "
            "Install it with `pip install qiskit_addon_sqd`."
        ) from exc
    raw_bitstrings, raw_probs = counts_to_arrays(counts)

    rng = np.random.default_rng(seed)
    current_occupancies = None
    current_energy = None
    best_energy = None
    best_outputs = None
    history = []
    converged = False
    # Carryover strings start empty and are populated at the end of every
    # successful (non-final) iteration.  They are explicitly initialised
    # here so the first iteration's `_select_ci_strings` call always sees
    # a defined array (no NameError if iterations==1).
    carryover_a: np.ndarray = np.array([], dtype=np.int64)
    carryover_b: np.ndarray = np.array([], dtype=np.int64)
    # sqd.sbd_carryover: SBD selects the carryover; the loop reads no dump, and
    # the ext-SQD inputs are written once after the loop (_write_ext_inputs).
    sbd_carry = _sbd_carryover_on(sqd_cfg)
    ext_fmt = _ext_files_format(sqd_cfg)     # txt | npy, the ext-SQD files
    last_best = None          # (iteration dir, batch index) of the last iteration's best

    # ---------------- Restart: re-parse fully-DONE iterations --------------
    resume_from = 1
    if restart:
        it_done = _scan_completed_sqd_iterations(
            sqd_workdir, iterations, n_batches)
        if it_done > 0:
            if verbose:
                verbose.info(
                    "[SQD] restart: iter_001..iter_%03d already complete on "
                    "disk; re-parsing (no resubmission)", it_done)
            for it in range(1, it_done + 1):
                batch_outputs = _reparse_iteration_batches(
                    sqd_workdir, it, n_batches, norb, nelec)
                state = _apply_iteration_outputs(
                    batch_outputs, it, sqd_workdir,
                    current_energy, current_occupancies,
                    best_energy, best_outputs,
                    energy_tol, occupancies_tol,
                    carryover_threshold, symmetrize_spin,
                    verbose=verbose, sbd_carryover=sbd_carry,
                    ext_fmt=ext_fmt)
                last_best = (os.path.join(sqd_workdir, f"iter_{it:03d}"),
                             state["best_in_iter"]["batch_idx"])
                current_energy = state["current_energy"]
                current_occupancies = state["current_occupancies"]
                best_energy = state["best_energy"]
                best_outputs = state["best_outputs"]
                carryover_a = state["carryover_a"]
                carryover_b = state["carryover_b"]
                converged = state["converged"]
                best_in_iter = state["best_in_iter"]
                history.append({
                    "iteration": it,
                    "best_batch": best_in_iter["batch_idx"],
                    "best_energy": best_in_iter["energy"],
                    "energies": [o["energy"] for o in batch_outputs],
                })
                # Report re-parsed iterations too, so a restarted run's log
                # still carries the whole batch history rather than only the
                # iterations that happened to run after the restart.
                if report_batches:
                    _print_iteration_batches(it, iterations, batch_outputs,
                                             best_in_iter, converged)
                if converged:
                    break
            resume_from = it_done + 1

            # Clear any partial `iter_<resume_from>/` from a killed run so
            # its stale batch outputs cannot be mistaken for the fresh
            # re-randomised batches we are about to submit.
            if not converged and resume_from <= iterations:
                partial = os.path.join(sqd_workdir,
                                       f"iter_{resume_from:03d}")
                if os.path.isdir(partial):
                    shutil.rmtree(partial, ignore_errors=True)
                    if verbose:
                        verbose.info(
                            "[SQD] cleared partial %s (stale batches from "
                            "a killed run)", partial)

    # ---------------- Fresh iterations (submit + parse + apply) ------------
    for it in range(resume_from, iterations + 1):
        if converged:
            break
        iter_dir = os.path.join(sqd_workdir, f"iter_{it:03d}")
        # An iteration directory left by an earlier run (restart: false, or
        # past the restart point) holds batches with a DONE status, which
        # the submission skips: their old results would be read as this
        # iteration's.  Its batches are new, so the directory starts empty.
        if os.path.isdir(iter_dir):
            shutil.rmtree(iter_dir)
            if verbose:
                verbose.info("[SQD] cleared %s left by an earlier run", iter_dir)
        os.makedirs(iter_dir, exist_ok=True)

        if verbose:
            verbose.info("[SQD] iteration %d/%d in %s", it, iterations, iter_dir)

        ci_strings = _select_ci_strings(
            raw_bitstrings, raw_probs, current_occupancies,
            n_alpha, n_beta, samples_per_batch, n_batches,
            symmetrize_spin, max_dim_a, max_dim_b,
            include_a, include_b,
            carryover_a, carryover_b,
            rng, norb)

        # --- per-batch SBD jobs, submitted concurrently ----------------
        batch_workdirs = [os.path.join(iter_dir, f"batch_{j:03d}")
                          for j in range(n_batches)]
        _submit_batches_in_parallel(
            sqd_cfg, batch_workdirs, ci_strings, norb,
            with_rdm=False, verbose=verbose,
            job_label=f"i{it:03d}_b",
            # only when set, so the call is main's otherwise
            **({"loop_carryover": True} if sbd_carry else {}))

        # --- parse + apply ---------------------------------------------
        t_parse = time.time()
        batch_outputs = []
        for j, w in enumerate(batch_workdirs):
            if sbd_carry:
                out = _parse_sbd_batch_light(w)
            else:
                out = _parse_sbd_batch_outputs(w, norb, nelec, with_rdm=False)
            out["batch_idx"] = j
            batch_outputs.append(out)
        t_apply = time.time()

        state = _apply_iteration_outputs(
            batch_outputs, it, sqd_workdir,
            current_energy, current_occupancies,
            best_energy, best_outputs,
            energy_tol, occupancies_tol,
            carryover_threshold, symmetrize_spin,
            verbose=verbose, sbd_carryover=sbd_carry,
            ext_fmt=ext_fmt)
        last_best = (iter_dir, state["best_in_iter"]["batch_idx"])
        if verbose and sbd_carry:
            verbose.info("[SQD] iteration %d driver time: parse %.1f s, apply %.1f s "
                         "(sbd_carryover)", it, t_apply - t_parse,
                         time.time() - t_apply)
        current_energy = state["current_energy"]
        current_occupancies = state["current_occupancies"]
        best_energy = state["best_energy"]
        best_outputs = state["best_outputs"]
        carryover_a = state["carryover_a"]
        carryover_b = state["carryover_b"]
        converged = state["converged"]
        history.append({
            "iteration": it,
            "best_batch": state["best_in_iter"]["batch_idx"],
            "best_energy": state["best_in_iter"]["energy"],
            "energies": [o["energy"] for o in batch_outputs],
        })

        # Durable per-iteration record (restart-proof lowest-energy-batch info),
        # then optional scratch pruning.  The summary is ALWAYS written first so
        # the record exists on disk before any file is deleted; pruning only
        # touches files the summary + best-batch wavefunction make redundant.
        _write_iteration_summary(iter_dir, it, batch_outputs,
                                 state["best_in_iter"], converged)
        if report_batches:
            _print_iteration_batches(it, iterations, batch_outputs,
                                     state["best_in_iter"], converged)
        _prune_iteration_scratch(iter_dir, n_batches,
                                 state["best_in_iter"]["batch_idx"],
                                 prune_level, verbose=verbose)

    if best_outputs is None:
        raise RuntimeError("SQD produced no batch outputs (iterations <= 0?)")
    if sbd_carry and last_best is not None:
        # the ext-SQD inputs, from the last iteration's best batch (its dump
        # and det files are kept by pruning), as the per-iteration write did
        t_ext = time.time()
        w = os.path.join(last_best[0], f"batch_{last_best[1]:03d}")
        last_full = _parse_sbd_batch_outputs(w, norb, nelec, with_rdm=False)
        _write_ext_inputs(sqd_workdir, last_full, ext_fmt)
        if verbose:
            verbose.info("[SQD] ext-SQD inputs written from %s in %.1f s",
                         w, time.time() - t_ext)
        # The returned best must carry what the light parse leaves out (the
        # amplitudes and strings): `ext_sqd: false` without RDMs returns it
        # as the solution.  It is some iteration's best batch, whose dump
        # pruning keeps.
        if "sci_coeff_flat" not in best_outputs:
            bw = best_outputs["workdir"]
            full = (last_full if os.path.abspath(bw) == os.path.abspath(w)
                    else _parse_sbd_batch_outputs(bw, norb, nelec,
                                                  with_rdm=False))
            full["batch_idx"] = best_outputs["batch_idx"]
            best_outputs = full
    return {"best": best_outputs, "history": history}


# ---------------------------------------------------------------------------
# Upstream engine: qiskit_addon_sqd.diagonalize_fermionic_hamiltonian
#
# The legacy engine above re-implements upstream's loop so that each batch can
# be a Slurm/SBD job.  Upstream has since grown the seam that makes the
# re-implementation unnecessary: `sci_solver`, which it calls with the
# subspaces of one round and expects a list of SCIResult back.  That is what
# `_submit_batches_in_parallel` + `_parse_sbd_batch_outputs` already do, so the
# adapter below is thin.
#
# Delegating the loop also buys upstream's `policy` argument, which is how
# TrimSQD is selected: `policy=None` installs upstream's StandardPolicy (the
# classic behaviour), `policy=TrimPolicy(...)` screens disjoint batches instead.
# ext-SQD is deliberately NOT a policy -- see the note on `_run_ext_sqd` and
# Code_for_SQD_incorporation/MIQuLab_Modernization.md §5c.
# ---------------------------------------------------------------------------
_SQD_ENGINES = ("legacy", "upstream")
_SQD_BATCHINGS = ("standard", "trim")

#: Scratch layout for the upstream engine: one directory per `sci_solver`
#: call, since a policy may ask for several rounds within one iteration and
#: upstream does not say which round it is in.
_UPSTREAM_CALL_PREFIX = "upstream_call_"
#: Written into each call directory so a resumed run can prove that the
#: subspaces it is about to reuse are the ones it is now asking for.
_SUBSPACE_FINGERPRINT = "subspace_fingerprint.json"

#: Durable proof that the upstream loop ran to completion for this cluster,
#: written once ``diagonalize_fermionic_hamiltonian`` has returned.
#:
#: Two files.  The ``.npz`` holds the best state's arrays; the JSON holds the
#: energy, the per-iteration history and the fingerprint, and is written
#: **second** so that it acts as the commit marker: a job killed between the
#: two leaves no JSON, the record reads as absent, and the next restart
#: replays the loop exactly as before.  Arrays go to ``.npz`` rather than text
#: because determinant addresses are int64 bitmasks and ``np.savetxt`` would
#: round them through float64, silently corrupting any above 2**53.
_LOOP_RECORD = "upstream_loop_complete.json"
_LOOP_ARRAYS = "upstream_loop_best.npz"
_LOOP_RECORD_VERSION = 1


def _subspace_fingerprint(ci_strings) -> str:
    """A stable digest of one call's requested subspaces.

    Restart for this engine works by *replaying* upstream's loop and serving
    already-finished batches from disk.  That is only sound if the replay asks
    for the same determinants it asked for last time, and
    ``_submit_batches_in_parallel`` skips any batch whose status file says
    DONE **without checking what that batch contained**.  So the subspaces are
    fingerprinted on the way in and verified on the way back; a mismatch is a
    hard error rather than a silently wrong energy.
    """
    h = hashlib.sha256()
    for strs_a, strs_b in ci_strings:
        h.update(np.ascontiguousarray(strs_a, dtype=np.int64).tobytes())
        h.update(b"|")
        h.update(np.ascontiguousarray(strs_b, dtype=np.int64).tobytes())
        h.update(b";")
    return h.hexdigest()


def _read_fingerprint(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _fold_file(path, h):
    """Fold a file's bytes into digest ``h``, or record that it is absent.

    Streamed, because a FCIDUMP for a large cluster is tens of megabytes and
    there is no reason to hold it in memory to hash it.
    """
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        h.update(b"<absent>")


def loop_fingerprint(resolved, settings, norb, nelec,
                     fcidump_path, count_dict_path):
    """Digest of everything that decides what the upstream loop computes.

    This is the guard on the loop-completion record, and it is a different
    question from :func:`_subspace_fingerprint`.  That one asks "are these the
    determinants the finished batches hold?"; this one asks "would the loop,
    run again now, compute the same thing at all?".

    So it covers the resolved loop parameters (not the raw config keys -- a
    user who later writes out a value that was previously defaulted has not
    changed the computation, and must not be told they have), the engine and
    batching choice including the trim policy's arguments, the cluster's size
    and electron count, **and the two input files**: the FCIDUMP is the
    Hamiltonian, and ``count_dict.txt`` is the quantum sample. Either one
    changing makes a stored result meaningless, and at geometry step N+1 both
    differ while every config value is identical -- which is exactly the case
    a careless fingerprint would wave through.

    What it deliberately cannot see is a change to this code or to the SBD
    binary.  That is why a non-restart run deletes the record instead of
    leaving it to be matched later: re-running from scratch is the signal
    that something outside the fingerprint moved.
    """
    h = hashlib.sha256()
    h.update(b"loop-record-v%d;" % _LOOP_RECORD_VERSION)
    for key in sorted(resolved):
        h.update(("%s=%r;" % (key, resolved[key])).encode())
    h.update(("engine=%s;batching=%s;trim=%r;"
              % (settings["engine"], settings["batching"],
                 sorted(settings["trim"].items()))).encode())
    h.update(("norb=%d;nelec=%d,%d;"
              % (int(norb), int(nelec[0]), int(nelec[1]))).encode())
    h.update(b"fcidump:")
    _fold_file(fcidump_path, h)
    h.update(b"counts:")
    _fold_file(count_dict_path, h)
    return h.hexdigest()


def resolve_loop_params(sqd_cfg):
    """The upstream loop's parameters, with every default applied.

    The single place these defaults live, so the loop and
    :func:`loop_fingerprint` cannot drift apart -- and so the fingerprint's
    central promise is testable: a config that spells out a value which was
    previously defaulted resolves to the same dict, and therefore to the same
    digest, because nothing about the computation changed.
    """
    return {
        "iterations": int(sqd_cfg.get("iterations", 5)),
        "n_batches": int(sqd_cfg.get("n_batches", 2)),
        "samples_per_batch": int(sqd_cfg.get("samples_per_batch", 200)),
        "energy_tol": float(sqd_cfg.get("energy_tol", 1.0e-8)),
        "occupancies_tol": float(sqd_cfg.get("occupancies_tol", 1.0e-5)),
        "symmetrize_spin": bool(sqd_cfg.get("symmetrize_spin", True)),
        "seed": sqd_cfg.get("seed", None),
        "max_dim": sqd_cfg.get("max_dim", None),
        "add_hf_string": bool(sqd_cfg.get("add_hf_string", True)),
        "carryover_threshold": float(
            sqd_cfg.get("carryover_threshold", 1.0e-4)),
    }


def _loop_record_paths(sqd_workdir):
    return (os.path.join(sqd_workdir, _LOOP_RECORD),
            os.path.join(sqd_workdir, _LOOP_ARRAYS))


def discard_loop_completion_record(sqd_workdir):
    """Remove any loop-completion record, and say whether there was one.

    Called at the start of every *non-restart* run.  Without this, a fresh run
    that died mid-loop would leave the PREVIOUS run's record in place, and the
    next restart would match its fingerprint -- the inputs not having changed
    -- and hand back the old answer as though the new run had finished.  That
    is the worst possible failure for this feature, because the number looks
    entirely plausible.
    """
    found = False
    for p in _loop_record_paths(sqd_workdir):
        if os.path.isfile(p):
            found = True
            _try_remove(p)
    return found


def write_loop_completion_record(sqd_workdir, fingerprint, history, best,
                                 iteration_cap=None):
    """Persist the finished loop: arrays first, then the JSON commit marker."""
    json_path, npz_path = _loop_record_paths(sqd_workdir)
    occ = best.get("occupancies")
    arrays = {
        "sci_coeff_flat": np.asarray(best["sci_coeff_flat"]),
        "ci_strs_a_unique": np.asarray(best["ci_strs_a_unique"],
                                       dtype=np.int64),
        "ci_strs_b_unique": np.asarray(best["ci_strs_b_unique"],
                                       dtype=np.int64),
    }
    if occ is not None:
        arrays["occ_a"] = np.asarray(occ[0])
        arrays["occ_b"] = np.asarray(occ[1])
    with open(npz_path, "wb") as fh:
        np.savez(fh, **arrays)
    # Only now, with the arrays durably on disk, declare the loop complete.
    tmp = json_path + ".partial"
    with open(tmp, "w") as fh:
        json.dump({
            "version": _LOOP_RECORD_VERSION,
            "sha256": fingerprint,
            "energy": float(best["energy"]),
            "n_iterations": len(history),
            # The cap is recorded so a later reader can tell "stopped early,
            # therefore converged" from "ran every iteration it was allowed".
            # Upstream exposes no explicit converged flag, so this inference
            # is the honest limit of what can be said.
            "iteration_cap": (int(iteration_cap)
                              if iteration_cap is not None else None),
            "converged": (None if iteration_cap is None
                          else len(history) < int(iteration_cap)),
            "history": history,
            "has_occupancies": occ is not None,
            "arrays": _LOOP_ARRAYS,
        }, fh, indent=1)
        fh.write("\n")
    # Rename, so a reader never sees a half-written marker.
    os.replace(tmp, json_path)


def loop_record_present(sqd_workdir):
    """True when a readable, current-version completion record is on disk.

    Deliberately says nothing about *which* inputs it is for: it answers the
    narrower question "has some loop here finished and been recorded", which
    is the precondition :func:`prune_completed_calls` needs.
    """
    json_path, npz_path = _loop_record_paths(sqd_workdir)
    if not (os.path.isfile(json_path) and os.path.isfile(npz_path)):
        return False
    rec = _read_fingerprint(json_path)
    return (isinstance(rec, dict) and "sha256" in rec
            and int(rec.get("version", -1)) == _LOOP_RECORD_VERSION)


def read_loop_completion_record(sqd_workdir, fingerprint):
    """``(record, status)`` for the stored loop result.

    ``status`` is one of:
      * ``'absent'``  -- no record; replay the loop as usual.
      * ``'ok'``      -- complete and for these inputs; reuse it.
      * ``'stale'``   -- complete but for DIFFERENT inputs; the caller must
                         refuse rather than guess, because the call
                         directories on disk belong to those other inputs too.
      * ``'corrupt'`` -- a marker we cannot read or whose arrays are gone;
                         treated as absent, but worth saying out loud.
    """
    json_path, npz_path = _loop_record_paths(sqd_workdir)
    if not os.path.isfile(json_path):
        return None, "absent"
    rec = _read_fingerprint(json_path)
    if not isinstance(rec, dict) or "sha256" not in rec:
        return None, "corrupt"
    if int(rec.get("version", -1)) != _LOOP_RECORD_VERSION:
        # A record from another version of this format: not stale inputs, so
        # do not refuse the run -- just do not trust the file.
        return None, "corrupt"
    if not os.path.isfile(npz_path):
        return None, "corrupt"
    if rec["sha256"] != fingerprint:
        return rec, "stale"
    return rec, "ok"


def loop_result_from_record(sqd_workdir, rec):
    """Rebuild the loop's return value from a completion record.

    Returns the SAME structure the straight-through path returns, arrays
    included, so nothing downstream can behave differently on a restart.  The
    two ``*_nonunique`` entries are derived here exactly as they are built
    after a live run.
    """
    _, npz_path = _loop_record_paths(sqd_workdir)
    with np.load(npz_path) as z:
        strs_a = np.asarray(z["ci_strs_a_unique"], dtype=np.int64)
        strs_b = np.asarray(z["ci_strs_b_unique"], dtype=np.int64)
        coeff = np.asarray(z["sci_coeff_flat"])
        occ = ((np.asarray(z["occ_a"]), np.asarray(z["occ_b"]))
               if rec.get("has_occupancies") else None)
    best = {
        "energy": float(rec["energy"]),
        "sci_coeff_flat": coeff,
        "ci_strs_a_unique": strs_a,
        "ci_strs_b_unique": strs_b,
        "ci_strs_a_nonunique": np.repeat(strs_a, strs_b.size),
        "ci_strs_b_nonunique": np.tile(strs_b, strs_a.size),
        "occupancies": occ,
    }
    return {"best": best, "history": list(rec.get("history") or [])}


def sqd_engine_settings(sqd_cfg: dict, norb: Optional[int] = None) -> dict:
    """Validate and normalise the engine/batching knobs.

    Separated out so the choice can be checked (and unit-tested) without
    touching Slurm, SBD or qiskit.

    ``norb`` is this cluster's orbital count, and is what makes
    ``sqd.trim_norb_threshold`` work: with it set, SQD clusters at or above
    the threshold run TrimSQD while the smaller ones keep the standard
    schedule, so one run can show both.  Pass ``None`` (the default) to
    resolve the configuration without a cluster in hand -- validation and the
    engine refusal still apply, and ``batching`` comes back as the baseline.

    The returned ``trim_threshold`` / ``trimmed_by_threshold`` say whether the
    threshold is in play and whether it fired for *this* cluster, so a caller
    can report the decision rather than leaving the reader to infer it.
    """
    engine = str(sqd_cfg.get("engine", "legacy")).strip().lower()
    if engine not in _SQD_ENGINES:
        raise ValueError(
            "sqd.engine must be one of %s, got %r"
            % (" / ".join(_SQD_ENGINES), sqd_cfg.get("engine")))

    batching = str(sqd_cfg.get("batching", "standard")).strip().lower()
    if batching not in _SQD_BATCHINGS:
        raise ValueError(
            "sqd.batching must be one of %s, got %r"
            % (" / ".join(_SQD_BATCHINGS), sqd_cfg.get("batching")))

    raw_threshold = sqd_cfg.get("trim_norb_threshold")
    threshold = None
    if raw_threshold is not None:
        try:
            threshold = int(raw_threshold)
        except (TypeError, ValueError):
            raise ValueError(
                "sqd.trim_norb_threshold must be an integer orbital count, "
                "got %r" % (raw_threshold,))
        # A fractional threshold would truncate silently, and 20.5 almost
        # certainly means the author was unsure where the band starts -- which
        # is worth saying out loud rather than resolving to 20 behind them.
        if isinstance(raw_threshold, float) and threshold != raw_threshold:
            raise ValueError(
                "sqd.trim_norb_threshold must be a whole orbital count, got "
                "%r.  Orbitals are counted, so write the first cluster size "
                "that should use TrimSQD." % (raw_threshold,))
        if threshold < 1:
            raise ValueError(
                "sqd.trim_norb_threshold must be at least 1, got %d"
                % threshold)
        # Both knobs set is a contradiction rather than a refinement: the
        # threshold exists to make *some* clusters trim, and `batching: trim`
        # has already made all of them trim.  Refuse rather than silently
        # letting one win, which would quietly produce a two-layer run where
        # a three-layer one was asked for.
        if batching != "standard":
            raise ValueError(
                "sqd.trim_norb_threshold=%d cannot be combined with "
                "sqd.batching=%r: the threshold promotes the larger clusters "
                "from the standard schedule to TrimSQD, so the baseline it "
                "promotes from must be 'standard'.  Drop one of the two -- "
                "`batching: trim` for TrimSQD everywhere, or the threshold "
                "for TrimSQD above a size." % (threshold, batching))

    trimmed_by_threshold = (threshold is not None and norb is not None
                            and int(norb) >= threshold)
    if trimmed_by_threshold:
        batching = "trim"

    # The legacy engine re-implements only the standard schedule.  Silently
    # ignoring `batching: trim` there would hand back plain SQD numbers under
    # a TrimSQD label, so refuse instead.  The threshold is refused whatever
    # this cluster's size: it is a property of the run, and a config that
    # worked on the small clusters and died on the first large one would be
    # the worst way to find out.
    if engine == "legacy" and threshold is not None:
        raise ValueError(
            "sqd.trim_norb_threshold needs sqd.engine='upstream': the legacy "
            "engine implements only the standard schedule, so it cannot run "
            "the TrimSQD band.  Set engine: upstream.")
    if engine == "legacy" and batching != "standard":
        raise ValueError(
            "sqd.batching=%r needs sqd.engine='upstream': the legacy engine "
            "implements only the standard schedule.  Set engine: upstream to "
            "use TrimSQD." % batching)

    trim = dict(sqd_cfg.get("trim", {}) or {})
    unknown = set(trim) - {"trim_ratio", "carryover_threshold",
                           "carryover_ratio", "max_strings_per_trim",
                           "max_carryover"}
    if unknown:
        raise ValueError("unknown sqd.trim keys: %s" % sorted(unknown))

    return {"engine": engine, "batching": batching, "trim": trim,
            "trim_threshold": threshold,
            "trimmed_by_threshold": trimmed_by_threshold}


def _make_sci_solver(sqd_cfg, sqd_workdir, verbose=None, restart=False,
                     seed=None):
    """Build the callable upstream expects for ``sci_solver``.

    Upstream's contract is
    ``(ci_strings, hcore, eri, norb, nelec) -> list[SCIResult]``, where
    ``ci_strings`` holds one ``(strs_a, strs_b)`` pair per subspace of the
    current round.  Each pair becomes one Slurm/SBD job, exactly as in the
    legacy engine.

    ``hcore`` and ``eri`` are **ignored on purpose**: SBD reads the
    Hamiltonian from the FCIDUMP at ``sqd_cfg["__fcidump_path"]``, which is
    written from the same cluster integrals upstream is handing us here.  The
    norb consistency check below is what guards that assumption, since passing
    a mismatched FCIDUMP would otherwise produce plausible-looking energies for
    the wrong Hamiltonian.
    """
    # One directory per call rather than per iteration: a policy may ask for
    # several rounds within one iteration (TrimPolicy asks for two), and
    # upstream does not tell the solver which iteration or round it is in.
    state = {"calls": 0}

    # Read once, outside the callback: the knob cannot change mid-loop, and
    # re-parsing it per call would only invite a per-call inconsistency.
    _prune = resolve_prune_level(sqd_cfg)

    def sci_solver(ci_strings, hcore, eri, norb, nelec):
        state["calls"] += 1
        call = state["calls"]

        if int(norb) != int(hcore.shape[0]):
            raise ValueError(
                "upstream passed norb=%d but a %dx%d one-body tensor"
                % (norb, hcore.shape[0], hcore.shape[1]))

        call_dir = os.path.join(
            sqd_workdir, "%s%04d" % (_UPSTREAM_CALL_PREFIX, call))
        fingerprint = _subspace_fingerprint(ci_strings)
        fp_path = os.path.join(call_dir, _SUBSPACE_FINGERPRINT)

        if os.path.isdir(call_dir):
            if not restart:
                # A from-scratch run must inherit nothing.  This matters
                # because `_submit_batches_in_parallel` skips any batch whose
                # status file reads DONE, so a leftover attempt would be
                # silently reused even though the user asked for a fresh run.
                if os.path.basename(call_dir).startswith(
                        _UPSTREAM_CALL_PREFIX):
                    shutil.rmtree(call_dir)
            else:
                stored = _read_fingerprint(fp_path)
                if stored is None:
                    raise RuntimeError(
                        "restart: %s exists but has no %s, so there is no way "
                        "to tell whether its finished batches hold the "
                        "subspaces this replay wants.  Delete the directory "
                        "and rerun, or use --no-restart."
                        % (call_dir, _SUBSPACE_FINGERPRINT))
                if stored.get("sha256") != fingerprint:
                    raise RuntimeError(
                        "restart: the replay diverged at call %d.  %s holds "
                        "batches for a different set of determinants than the "
                        "loop is now asking for (stored %s, now %s).\n"
                        "The replay is only reproducible if sqd.seed, the "
                        "sampling input and the solver code are all unchanged "
                        "since the interrupted run -- stored seed was %r, this "
                        "run uses %r.  Rerun with --no-restart to start this "
                        "cluster over."
                        % (call, call_dir, stored.get("sha256", "?")[:16],
                           fingerprint[:16], stored.get("seed"), seed))
                done = sum(
                    1 for i in range(len(ci_strings))
                    if _read_status(os.path.join(
                        call_dir, "batch_%d" % i, "sbd_job.status")
                    ).startswith("DONE"))
                print("[SQD/upstream] call %d: resuming, %d/%d batch(es) "
                      "already complete" % (call, done, len(ci_strings)))

        batch_workdirs = [os.path.join(call_dir, "batch_%d" % i)
                          for i in range(len(ci_strings))]
        for w in batch_workdirs:
            os.makedirs(w, exist_ok=True)
        if not os.path.isfile(fp_path):
            with open(fp_path, "w") as fh:
                json.dump({
                    "sha256": fingerprint,
                    "call": call,
                    "n_batches": len(ci_strings),
                    "dims": [[int(len(a)), int(len(b))] for a, b in ci_strings],
                    "seed": seed,
                }, fh, indent=1)
                fh.write("\n")

        if verbose:
            verbose.info("[SQD/upstream] call %d: %d subspace(s), dims %s",
                         call, len(ci_strings),
                         ", ".join("%dx%d" % (len(a), len(b))
                                   for a, b in ci_strings))

        _submit_batches_in_parallel(
            sqd_cfg, batch_workdirs, ci_strings, norb,
            with_rdm=False, verbose=verbose, job_label="batch")

        from qiskit_addon_sqd.fermion import SCIResult, SCIState

        results = []
        for w in batch_workdirs:
            out = _parse_sbd_batch_outputs(w, norb, nelec, with_rdm=False)
            amplitudes = out["sci_coeff_flat"].reshape(
                out["ci_strs_a_unique"].size, out["ci_strs_b_unique"].size)
            # amplitudes[i][j] <-> (ci_strs_a[i], ci_strs_b[j]) in PySCF's
            # sign convention -- the same matrix this parser already feeds to
            # PySCF's _as_SCIvector, so no reordering phase is needed.
            results.append(SCIResult(
                energy=float(out["energy"]),
                sci_state=SCIState(
                    amplitudes=amplitudes,
                    ci_strs_a=out["ci_strs_a_unique"],
                    ci_strs_b=out["ci_strs_b_unique"],
                    norb=int(norb),
                    nelec=(int(nelec[0]), int(nelec[1])),
                ),
                orbital_occupancies=out["occupancies"],
            ))

        # Prune only after every batch of this call has been parsed into a
        # result.  `_parse_sbd_batch_outputs` raises rather than returning
        # partial data, so reaching this line means all of them read cleanly;
        # pruning any earlier could delete files the loop above still needs.
        # What survives is exactly what a replay requires: the wavefunctions,
        # the SBD logs, the status files and the fingerprint.
        _prune_upstream_call_scratch(
            call_dir, len(batch_workdirs), _prune, verbose=verbose)
        return results

    return sci_solver


def _write_best_batch_files(sqd_workdir, sci_state, fmt="txt"):
    """Write the three files ``_run_ext_sqd`` consumes, from an SCIState.

    The handover between the iteration loop and ext-SQD is on disk, not in the
    return value, which is what lets ext-SQD stay engine-agnostic.  The legacy
    engine writes these from SBD's determinant-by-determinant output; here the
    equivalent flat lists come from the Cartesian product of the state's two
    string arrays, kept parallel to the flattened amplitudes.
    """
    _write_best_batch_arrays(
        sqd_workdir,
        np.asarray(sci_state.amplitudes).reshape(-1),
        np.asarray(sci_state.ci_strs_a, dtype=np.int64),
        np.asarray(sci_state.ci_strs_b, dtype=np.int64), fmt)


def _write_best_batch_arrays(sqd_workdir, amps_flat, strs_a, strs_b,
                             fmt="txt"):
    """The array-level half of :func:`_write_best_batch_files`.

    Split out so a restart that satisfies the loop from its completion record
    -- and therefore has arrays rather than an upstream ``SCIState`` -- can
    rewrite the same three files without inventing a fake state object.
    ``fmt`` is ``sqd.ext_files_format`` (:func:`_save_ext_array`).
    """
    strs_a = np.asarray(strs_a, dtype=np.int64)
    strs_b = np.asarray(strs_b, dtype=np.int64)
    # C-order flatten, so index k = i * len(strs_b) + j pairs with
    # (strs_a[i], strs_b[j]) -- the same pairing amplitudes[i][j] declares.
    addr_a = np.repeat(strs_a, strs_b.size)
    addr_b = np.tile(strs_b, strs_a.size)
    vec = np.asarray(amps_flat).reshape(-1)
    if not (addr_a.size == addr_b.size == vec.size):
        raise AssertionError(
            "best-batch arrays disagree: %d / %d / %d"
            % (addr_a.size, addr_b.size, vec.size))
    _save_ext_array(sqd_workdir, "address_alpha_for_lowest_energy_batch",
                    addr_a, fmt)
    _save_ext_array(sqd_workdir, "address_beta_for_lowest_energy_batch",
                    addr_b, fmt)
    _save_ext_array(sqd_workdir, "sci_vector_for_lowest_energy_batch",
                    vec, fmt)


def _run_sqd_iterations_upstream(sqd_cfg: dict, sqd_workdir: str, norb: int,
                                 nelec, fcidump_path: str,
                                 count_dict_path: str, verbose=None,
                                 restart: bool = False) -> dict:
    """Run the configuration-recovery loop through upstream, SBD underneath.

    Returns the same ``{"best": ..., "history": ...}`` contract as the legacy
    engine, so ``solve_with_sqd`` and ``_run_ext_sqd`` do not care which engine
    ran.
    """
    try:
        from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian
    except ImportError as exc:
        raise ImportError(
            "sqd.engine='upstream' requires the `qiskit_addon_sqd` package.  "
            "Install it with `pip install qiskit-addon-sqd`."
        ) from exc

    settings = sqd_engine_settings(sqd_cfg, norb=norb)

    # One resolution, shared with the fingerprint, so the digest can never
    # describe different parameters than the loop actually runs with.
    _resolved = resolve_loop_params(sqd_cfg)
    iterations = _resolved["iterations"]
    n_batches = _resolved["n_batches"]
    samples_per_batch = _resolved["samples_per_batch"]
    energy_tol = _resolved["energy_tol"]
    occupancies_tol = _resolved["occupancies_tol"]
    symmetrize_spin = _resolved["symmetrize_spin"]
    seed = _resolved["seed"]
    max_dim = _resolved["max_dim"]
    add_hf_string = _resolved["add_hf_string"]
    carryover_threshold = _resolved["carryover_threshold"]

    # Restart here is *replay*, not resume: the iteration loop belongs to
    # qiskit-addon-sqd and has no resume hook, so the only way back to where
    # an interrupted run stopped is to run the loop again and serve the
    # batches that already finished from disk.  That reconstructs the same
    # subspaces only if the draw is reproducible, which needs a fixed seed.
    # Without one the replay would ask for different determinants while the
    # finished batches on disk hold the old ones -- and
    # `_submit_batches_in_parallel` skips DONE batches without looking at
    # their contents, so the result would be a confident, wrong energy.
    if restart and seed is None:
        raise ValueError(
            "sqd.engine='upstream' with restart requires sqd.seed to be set.  "
            "Restart replays qiskit-addon-sqd's loop and reuses the batches "
            "that already finished, which is only reproducible with a fixed "
            "seed.  Set sqd.seed, run with --no-restart, or use "
            "sqd.engine='legacy' (which owns its loop and persists its own "
            "per-iteration state).")

    # ---- loop-completion record ------------------------------------------
    # The replay above is what restart used to mean here, always.  It is
    # correct but it is not free: it re-walks every call, and it forces every
    # batch's wavefunction to stay on disk, which is why `prune_scratch:
    # aggressive` could not do its job.  So once the loop finishes we record
    # the result, and a later restart returns that instead of replaying.
    #
    # The resolved parameters -- not the raw config -- are what the
    # fingerprint covers; see `loop_fingerprint`.
    _fp = loop_fingerprint(_resolved, settings, norb, nelec,
                           fcidump_path, count_dict_path)

    if restart:
        _rec, _status = read_loop_completion_record(sqd_workdir, _fp)
        if _status == "ok":
            print("[SQD/upstream] restart: this cluster's loop already "
                  "completed (%d iteration(s), E = %.10f Ha).  Returning the "
                  "recorded result instead of replaying it."
                  % (int(_rec.get("n_iterations", 0)), float(_rec["energy"])))
            out = loop_result_from_record(sqd_workdir, _rec)
            # ext-SQD reads the best batch off disk, and `prune_scratch:
            # aggressive` may since have removed the per-batch wavefunctions
            # those files were written from.  Rewrite them from the record so
            # the handover is intact however the loop was satisfied.
            _write_best_batch_arrays(
                sqd_workdir, out["best"]["sci_coeff_flat"],
                out["best"]["ci_strs_a_unique"],
                out["best"]["ci_strs_b_unique"],
                _ext_files_format(sqd_cfg))
            return out
        if _status == "stale":
            raise RuntimeError(
                "restart: %s records a COMPLETED loop for different inputs "
                "than this run has (stored %s, now %s).  The FCIDUMP, the "
                "sampled counts or a loop parameter has changed, so neither "
                "the recorded result nor the finished batches beside it apply "
                "here.  Rerun this cluster with --no-restart."
                % (os.path.join(sqd_workdir, _LOOP_RECORD),
                   str(_rec.get("sha256", "?"))[:16], _fp[:16]))
        if _status == "corrupt":
            print("[SQD/upstream] restart: %s is unreadable or its arrays are "
                  "missing -- ignoring it and replaying the loop."
                  % os.path.join(sqd_workdir, _LOOP_RECORD))
    else:
        # A from-scratch run must not leave a previous run's completion record
        # lying around: if this run then died mid-loop, the next restart would
        # match that record's fingerprint (the inputs not having changed) and
        # hand back the OLD answer as though this run had finished.
        if discard_loop_completion_record(sqd_workdir):
            print("[SQD/upstream] discarded a previous loop-completion record "
                  "(this is a from-scratch run)")

    # The HF determinant is pinned into every subspace when `add_hf_string` is
    # set, exactly as the legacy engine does through its include_a/include_b.
    # Upstream's `include_configurations` has the same semantics -- its own
    # docstring says the requested configurations "go into every subspace", and
    # it unpacks a (alpha, beta) tuple the same way -- so this maps directly.
    # Leaving it out would make the two engines build different subspaces from
    # iteration 1, which is not a difference anyone wants to debug.
    include_configurations = None
    if add_hf_string:                      # resolved once, above, so the
                                           # fingerprint and the loop agree
        hf_a = _hf_address(norb, int(nelec[0]))
        hf_b = _hf_address(norb, int(nelec[1]))
        if hf_a is None or hf_b is None:
            raise ValueError(
                "cannot build the HF determinant for norb=%d, nelec=%s; set "
                "sqd.add_hf_string: false if this is intended"
                % (norb, tuple(nelec)))
        include_configurations = ([int(hf_a)], [int(hf_b)])

    # Upstream needs the integrals even though SBD reads the FCIDUMP, because
    # its own default solver and its RDM helpers are expressed in terms of
    # them.  Read them from the very file SBD will use, so the two cannot
    # disagree.
    from pyscf import ao2mo
    from pyscf.tools import fcidump as _fcidump
    dump = _fcidump.read(fcidump_path, verbose=False)
    hcore = np.asarray(dump["H1"])
    eri = ao2mo.restore(1, np.asarray(dump["H2"]), norb)

    with open(count_dict_path) as fh:
        counts = json.loads(fh.read().replace("\n", "").replace("'", '"'))

    # Hand upstream a BitArray, NOT the collapsed (bitstrings, probs) pair.
    #
    # This is load-bearing and was got wrong once.  `bit_array` is annotated
    # `BitArray | np.ndarray`, and an ndarray is interpreted as *raw shots* --
    # one row per measurement -- with the sampling probabilities re-derived
    # from row multiplicity.  Passing `counts_to_arrays(counts)[0]`, whose
    # duplicates are already collapsed to unique rows, therefore gives every
    # configuration equal weight: the measured probabilities are silently
    # discarded and the loop samples uniformly over the postselected
    # configurations.  That is not SQD -- the whole point is that the subspace
    # is seeded by the measured distribution -- yet it still converges to a
    # plausible energy, so nothing complains.
    #
    # BitArray.from_counts keeps the multiplicities, and upstream's own
    # bit_array_to_arrays then reproduces exactly the probabilities the legacy
    # engine uses (verified: same 69 distinct values, same min and max).
    try:
        from qiskit.primitives.containers.bit_array import BitArray
    except ImportError:  # older/newer qiskit layouts
        from qiskit.primitives.containers import BitArray  # type: ignore

    bit_array = BitArray.from_counts(counts, num_bits=2 * norb)

    # The invariant that distinguishes "raw shots" from "collapsed rows": the
    # shot total must be the number of measurements, not the number of
    # distinct configurations.  Cheap, and it is exactly the mistake above.
    total_shots = int(sum(counts.values()))
    if int(bit_array.num_shots) != total_shots:
        raise AssertionError(
            "BitArray holds %d shots but the count dictionary totals %d; the "
            "sampling weights would be wrong"
            % (bit_array.num_shots, total_shots))
    if verbose:
        verbose.info("[SQD/upstream] %d shots over %d distinct configurations",
                     total_shots, len(counts))

    policy = None
    if settings["batching"] == "trim":
        from qiskit_addon_sqd.trim import TrimPolicy
        trim_kwargs = dict(settings["trim"])
        # A policy owns its carryover, so upstream raises ValueError if the
        # function-level threshold is passed alongside one.  Forward the
        # cluster's configured threshold into the policy unless the trim block
        # overrides it.
        trim_kwargs.setdefault("carryover_threshold", carryover_threshold)
        policy = TrimPolicy(**trim_kwargs)
        if verbose:
            verbose.info("[SQD/upstream] batching: TrimPolicy(%s)",
                         ", ".join("%s=%r" % kv
                                   for kv in sorted(trim_kwargs.items())))
    elif verbose:
        verbose.info("[SQD/upstream] batching: upstream StandardPolicy")

    # Say when pruning happens, because on this engine it is in two stages
    # and the second one only becomes safe at the very end.  print(), not
    # verbose.info(): `solve_with_sqd` substitutes a printing logger when the
    # driver gives it none, but this loop is also entered directly (the
    # tests, and anything driving one cluster), where `verbose` really is
    # None -- and a line about deleting files must not depend on that.
    _prune = resolve_prune_level(sqd_cfg)
    if _prune == "aggressive":
        print("[SQD/upstream] prune_scratch: aggressive -- Tier 1 after each "
              "call, then every per-batch wavefunction once the "
              "loop-completion record is written (after which a restart "
              "returns the recorded result instead of replaying).")
    elif _prune == "safe":
        print("[SQD/upstream] prune_scratch: safe (Tier 1 after each call; "
              "the per-batch wavefunctions are kept)")

    history = []
    report = bool(sqd_cfg.get("report_batches", False))

    def callback(results):
        best = min(r.energy for r in results)
        history.append({
            "iteration": len(history) + 1,
            "energies": [float(r.energy) for r in results],
            "best_energy": float(best),
            "dims": [int(np.prod(r.sci_state.amplitudes.shape))
                     for r in results],
        })
        # print(), not verbose.info(): this is block output, and the legacy
        # engine's _print_iteration_batches prints its equivalent block for
        # the same reason -- a logger would prefix it line by line and lose
        # its shape.  Matching it also keeps the two engines' per-iteration
        # output in one stream and comparable.  The one-line summary below is
        # the complement: it goes through the logger and is what you get when
        # `report_batches` is off, which is the default for fragmented runs.
        if report:
            it = len(history)
            print("[SQD/upstream] iteration %d/%d: %d batch(es)"
                  % (it, iterations, len(results)))
            for i, r in enumerate(results):
                print("                Subsample %d" % i)
                print("                Energy: %r" % float(r.energy))
                print("                Subspace dimension: %d"
                      % int(np.prod(r.sci_state.amplitudes.shape)))
            print("Lowest total energy value: %r" % float(best))
        if verbose:
            verbose.info("[SQD/upstream] iteration %d: best %.10f Ha "
                         "over %d subspace(s)",
                         len(history), best, len(results))

    kwargs = dict(
        samples_per_batch=samples_per_batch,
        norb=norb,
        nelec=(int(nelec[0]), int(nelec[1])),
        num_batches=n_batches,
        energy_tol=energy_tol,
        occupancies_tol=occupancies_tol,
        max_iterations=iterations,
        sci_solver=_make_sci_solver(sqd_cfg, sqd_workdir, verbose=verbose,
                                    restart=restart, seed=seed),
        symmetrize_spin=symmetrize_spin,
        max_dim=max_dim,
        include_configurations=include_configurations,
        callback=callback,
        seed=seed,
    )
    if policy is None:
        kwargs["carryover_threshold"] = carryover_threshold
    else:
        kwargs["policy"] = policy

    result = diagonalize_fermionic_hamiltonian(hcore, eri, bit_array, **kwargs)

    if result.sci_state is None:
        raise RuntimeError(
            "upstream returned a result without an SCI state, so ext-SQD has "
            "nothing to augment")
    _write_best_batch_files(sqd_workdir, result.sci_state,
                            _ext_files_format(sqd_cfg))

    strs_a = np.asarray(result.sci_state.ci_strs_a, dtype=np.int64)
    strs_b = np.asarray(result.sci_state.ci_strs_b, dtype=np.int64)
    best = {
        "energy": float(result.energy),
        "sci_coeff_flat": np.asarray(result.sci_state.amplitudes).reshape(-1),
        "ci_strs_a_unique": strs_a,
        "ci_strs_b_unique": strs_b,
        "ci_strs_a_nonunique": np.repeat(strs_a, strs_b.size),
        "ci_strs_b_nonunique": np.tile(strs_b, strs_a.size),
        "occupancies": result.orbital_occupancies,
    }

    # The loop is done, so record it.  This is what lets a later restart skip
    # the replay -- and, because the replay is then unnecessary, it is also
    # what makes Tier-2 pruning safe.  Order matters: record first, prune
    # second.  Pruning before the record were it to crash in between would
    # leave a cluster that can neither be replayed nor resumed.
    write_loop_completion_record(sqd_workdir, _fp, history, best,
                                 iteration_cap=iterations)
    if resolve_prune_level(sqd_cfg) == "aggressive":
        prune_completed_calls(sqd_workdir, verbose=verbose)
    return {"best": best, "history": history}


# ---------------------------------------------------------------------------
# ext-SQD: dominant-config augmentation + single SBD run with --rdm 1
#
# Deliberately a post-step on whatever the loop returned, not a
# SubspacePolicy.  Upstream's `refine()` hook fires once per *iteration*, while
# ext-SQD is a once-per-cluster finalisation that cost 34 h on the largest
# published cluster -- and the protocol has no "loop has converged" hook.
# Keeping it here is also what makes `batching` and ext-SQD orthogonal, so
# SQD+ext-SQD and TrimSQD+ext-SQD are both just a config choice.
# ---------------------------------------------------------------------------
def resolve_ext_sqd(sqd_cfg) -> bool:
    """Validated ``sqd.ext_sqd``: run the ext-SQD post-step, or plain SQD.

    Defaults to ``True``, which is the published route.  An unrecognised value
    **raises** rather than falling back, on the same reasoning as
    ``batching: trim`` with ``engine: legacy``: quietly running the augmented
    route for someone who asked for plain SQD would label ext-SQD numbers as
    plain SQD, which is worse than stopping.
    """
    raw = (sqd_cfg or {}).get("ext_sqd", True)
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in ("true", "yes", "on", "1"):
        return True
    if text in ("false", "no", "off", "0"):
        return False
    raise ValueError(
        "sqd.ext_sqd must be a boolean, got %r.  Use `true` (the published "
        "route: dominant-configuration selection + PyCI single excitations + "
        "a final SBD job) or `false` (plain SQD: the configuration-recovery "
        "loop's own best subspace, with no augmentation)." % (raw,))


def needs_final_sbd_job(ext_sqd: bool, need_rdm: bool) -> bool:
    """Whether the workflow must run a final SBD job after the loop.

    Three of the four combinations do.  The exception is plain SQD for an
    assembly route that reads only CI coefficients: the loop's best batch
    already holds the energy, the amplitudes and both determinant lists for
    precisely that subspace, so a job would re-solve a problem whose answer is
    in hand.  With ext-SQD on, the subspace is a *different* (augmented) one,
    so the job is unavoidable however the RDMs are assembled.

    A named predicate rather than an inline condition so the truth table is
    unit-tested; getting it inverted would either waste an expensive SBD job
    or return RDMs of ``None`` to a route that needs them.
    """
    return bool(ext_sqd) or bool(need_rdm)


def _run_ext_sqd(sqd_cfg: dict, sqd_workdir: str, norb: int, nelec,
                 verbose=None, restart: bool = False,
                 with_rdm: bool = True, augment: bool = True) -> dict:
    """The final single SBD job of the SQD workflow.

    With ``augment`` (the default) this reproduces ``ext-SQD-run.py``: filter
    the SQD best-batch wavefunction by ``dprime_cutoff``, augment by single
    excitations via PyCI, and submit a SINGLE SBD job to produce the final
    energy + CI vector (and, when ``with_rdm`` is set, the 1-/2-RDMs via
    ``--rdm 1``).  ``with_rdm=False`` (the CI-coefficient assembly routes)
    runs ``--rdm 0`` and returns no RDMs.

    With ``augment=False`` (``sqd.ext_sqd: false``) the selection and the PyCI
    expansion are skipped and the job runs in the recovery loop's **own** best
    subspace.  That is only reached when RDMs are needed: without them,
    :func:`solve_with_sqd` has everything already and submits no job at all.
    PyCI is not imported on this path, so plain SQD does not need it.

    **The two modes write to different directories** -- ``ext_sqd_iter/`` and
    ``plain_sqd_final/``.  That is deliberate and load-bearing: they are
    different subspaces, so sharing a directory would let a restart with
    ``ext_sqd`` flipped hand back the previous run's result for a subspace it
    was not asked to solve.  The restart check below looks only at status and
    output files, exactly as the batch skip does, which is why the separation
    has to be structural.

    When ``restart`` is true and this job is already complete on disk
    (``sbd_job.status == DONE`` together with one readable dump --
    ``matrixformwf.txt``, or ``matrixformwf.bin`` with its det files,
    :func:`_wf_dump_readable` -- and, when ``with_rdm``, both ``1pRDM.txt`` /
    ``2pRDM.txt``), the SBD submission is
    skipped and the existing outputs are re-parsed into the same return dict.
    This makes the very last (and often the most expensive) SBD job in the SQD
    workflow resumable without rerunning it.
    """
    tag = "ext-SQD" if augment else "plain SQD"
    ext_dir = os.path.join(sqd_workdir,
                           "ext_sqd_iter" if augment else "plain_sqd_final")
    ext_fmt = _ext_files_format(sqd_cfg)
    if restart:
        status_ok = _read_status(
            os.path.join(ext_dir, "sbd_job.status")).startswith("DONE")
        required = []
        if with_rdm:
            required += ["1pRDM.txt", "2pRDM.txt"]
        outputs_ok = (_wf_dump_readable(ext_dir) and
                      all(os.path.isfile(os.path.join(ext_dir, fn))
                          for fn in required))
        if status_ok and outputs_ok:
            # print(), same reason: this is the one line that says the final
            # job was reused rather than re-solved on a restart.
            print("[%s] restart: reusing completed SBD job in %s "
                  "(status DONE + outputs present)" % (tag, ext_dir))
            out = _parse_sbd_batch_outputs(ext_dir, norb, nelec,
                                           with_rdm=with_rdm)
            if with_rdm and ("rdm1" not in out or "rdm2" not in out):
                raise RuntimeError(
                    f"{tag} restart: parse of {ext_dir} returned no RDMs "
                    f"despite the status/output files being present.  "
                    f"Delete {ext_dir} and rerun (or use --no-restart) to "
                    f"force a fresh SBD job.")
            return out

    # .txt or .npy (sqd.ext_files_format; files written as text elsewhere
    # keep working)
    addr_a = _load_ext_array(
        sqd_workdir, "address_alpha_for_lowest_energy_batch", as_int=True)
    addr_b = _load_ext_array(
        sqd_workdir, "address_beta_for_lowest_energy_batch", as_int=True)

    if augment:
        expansion = _ext_sqd_expansion(sqd_cfg)
        dprime_cutoff = float(sqd_cfg.get("ext_sqd_dprime_cutoff", 1.0e-5))
        vec = _load_ext_array(sqd_workdir, "sci_vector_for_lowest_energy_batch")

        weight = float(np.sum(vec[vec ** 2 > dprime_cutoff] ** 2))
        # print(), for the reason given at the dimension report below.
        print("[ext-SQD] retained SQD weight: %.2f%% (dprime_cutoff=%g)"
              % (weight * 100.0, dprime_cutoff))

        keep = np.where(vec ** 2 > dprime_cutoff)[0]
        a_prime = addr_a[keep]
        b_prime = addr_b[keep]

        # All single excitations of the dominant determinants
        # (sqd.ext_sqd_expansion: qiskit-addon-sqd, or PyCI as originally).
        if expansion == "pyci":
            addresses_alpha, addresses_beta = _expand_singles_pyci(
                a_prime, b_prime, norb, nelec)
        else:
            addresses_alpha, addresses_beta = _expand_singles_qiskit(
                a_prime, b_prime, norb)
        print("[ext-SQD] single excitations added with %s" % (
            "PyCI" if expansion == "pyci" else "qiskit-addon-sqd"))
    else:
        # Plain SQD: the recovery loop's own best subspace, unaugmented.  The
        # best-batch address files are written non-unique (one entry per
        # determinant pair), and SBD wants the det lists per spin, so the
        # unique-ing is the whole transformation.
        addresses_alpha = np.unique(addr_a).astype(int)
        addresses_beta = np.unique(addr_b).astype(int)

    # print(), not verbose.info(): unconditional on purpose.  The solved
    # dimension is the only record of what the final job actually solved --
    # with it missing from the log, the restart drill's check could only read
    # it back out of the scratch, which prune_scratch is meant to delete.
    # `solve_with_sqd` now substitutes a printing logger, but `_run_ext_sqd`
    # is also callable directly, where `verbose` is None.
    print("[%s] %s subspace dimension: %d x %d = %d"
          % (tag, "augmented" if augment else "recovered",
             addresses_alpha.size, addresses_beta.size,
             addresses_alpha.size * addresses_beta.size))

    # Single SBD job (mirrors the single-batch ext-SQD submission).  RDM=1
    # hands 1- and 2-RDMs back to the RDM-derived assembly routes; RDM=0 (the
    # CI-coefficient routes) still dumps the energy + CI vector but skips the RDMs.
    os.makedirs(ext_dir, exist_ok=True)
    _submit_ext_sqd_job(
        sqd_cfg, ext_dir, addresses_alpha, addresses_beta, norb,
        with_rdm=with_rdm, verbose=verbose,
        job_label="extsqd" if augment else "plainsqd", tag=tag)

    out = _parse_sbd_batch_outputs(ext_dir, norb, nelec, with_rdm=with_rdm)
    if with_rdm and ("rdm1" not in out or "rdm2" not in out):
        raise RuntimeError(
            f"{tag}: SBD did not produce 1pRDM.txt/2pRDM.txt in {ext_dir}.  "
            f"Check that the SBD binary supports `--rdm 1` and that the log "
            f"reports successful RDM dumps.")

    # Persist the final artefacts the original code wrote at the workflow
    # root, so they are easy to spot when debugging.  The `extSQD_` prefix is
    # kept only for the augmented route, so an archived run folder still says
    # which route produced it from the filenames alone.  (.txt, or .npy with
    # sqd.ext_files_format: npy.)
    prefix = "extSQD_" if augment else "plainSQD_"
    _save_ext_array(sqd_workdir, prefix + "address_alpha_for_lowest_energy_batch",
                    out["ci_strs_a_nonunique"], ext_fmt)
    _save_ext_array(sqd_workdir, prefix + "address_beta_for_lowest_energy_batch",
                    out["ci_strs_b_nonunique"], ext_fmt)
    _save_ext_array(sqd_workdir, prefix + "sci_vector_for_lowest_energy_batch",
                    out["sci_coeff_flat"], ext_fmt)
    return out


# ---------------------------------------------------------------------------
# Public entry point used by EWF-CI_Geom_Opt_HPC.solve_cluster_sqd
# ---------------------------------------------------------------------------
def solve_with_sqd(cluster, cfg: dict, sqd_workdir: str, *,
                   cluster_h5_path: Optional[str] = None,
                   frag_idx: int = 0, verbose=None, need_rdm: bool = True):
    """Solve one cluster via SQD + ext-SQD.  Returns ``(E, dm1, dm2, civec)``.

    When ``need_rdm`` is False (the CI-coefficient assembly routes, which read only the
    CI amplitudes) the final ext-SQD SBD job runs with ``--rdm 0`` -- it still
    dumps the energy and CI vector but skips the 1-/2-RDMs -- and this function
    returns ``dm1 = dm2 = None``.

    Parameters
    ----------
    cluster :
        A Vayesta-style cluster wrapper exposing ``norb``, ``nocc``,
        ``heff`` and ``eris`` (same contract the FCI / SCI / SCI_SBD
        solvers consume).  Used to write the FCIDUMP when no
        ``cluster_h5_path`` is supplied.
    cfg : dict
        Full config dict; ``cfg['sqd']`` carries the SQD-specific options
        (sampling source, SQD/ext-SQD parameters, SBD layout, per-job
        Slurm block).  ``cfg['ewf']['sci_select_cutoff']`` is ignored
        (SQD does not grow a determinant space iteratively the way SCI does).
    sqd_workdir : str
        Per-fragment scratch directory.  Holds the FCIDUMP, count_dict,
        per-iteration SBD subfolders, and ext-SQD outputs.
    cluster_h5_path : str, optional
        Path to the Vayesta cluster dump.  When given (the normal EWF
        path) it is used to write the FCIDUMP; the LUCJ on-the-fly
        sampling, which also reads the cluster dump, can pick it up too.
        In unfragmented modes (no cluster dump) we fall back to
        constructing the FCIDUMP directly from ``cluster.heff/eris``.
    frag_idx : int
        Fragment index, only used to pick a pre-collected count_dict
        from ``sqd.per_fragment_samples`` (when set).
    """
    from pyscf import ao2mo, tools
    from pyscf.fci import selected_ci as _selected_ci

    # The driver passes no logger, so without this every `verbose.info(...)`
    # in this module and everything it calls would be skipped -- including the
    # Slurm job ids and the restart notices.  See :class:`_StdoutLogger`.
    # Deliberately the first statement, so it holds for every exit path.
    verbose = _resolve_logger(verbose)

    sqd_cfg_user = cfg.get("sqd")
    if not sqd_cfg_user:
        raise ValueError(
            "Cluster solver 'SQD' was requested but config.yaml has no 'sqd:' "
            "block (sampling source, SBD eigensolver options, per-job 'sqd.slurm' / 'sqd.lsf').")

    # Workflow-level restart flag lives under ``calculation:``.  When true the
    # SQD solver reuses on-disk artefacts wherever possible: an existing
    # count_dict.txt in ``sqd_workdir``, per-iteration ``batch_*/sbd_job.status``
    # == DONE files, and the ext-SQD SBD job outputs.
    restart = bool((cfg.get("calculation") or {}).get("restart", False))

    # Work on a shallow copy so we can stash transient fields like the FCIDUMP
    # path without polluting the user's config.
    sqd_cfg = dict(sqd_cfg_user)
    check_opt_in_options(sqd_cfg)

    os.makedirs(sqd_workdir, exist_ok=True)
    fcidump_path = os.path.abspath(os.path.join(sqd_workdir, "fci_dump.txt"))
    sqd_cfg["__fcidump_path"] = fcidump_path

    # Per-batch detail (energy + subspace dimension for every batch of every
    # iteration, then the lowest batch and its index).  Default ON for
    # run_mode: fcidump and OFF elsewhere: that mode solves a single
    # Hamiltonian and exists for examining how SQD behaves on it, whereas a
    # fragmented protein single point would emit
    # n_fragments * iterations * n_batches of these blocks and drown the log.
    # sqd.report_batches overrides the default in either direction.
    run_mode = str((cfg.get("calculation") or {}).get("run_mode", "ewf"))
    sqd_cfg["__report_batches"] = bool(
        sqd_cfg_user.get("report_batches", run_mode == "fcidump"))

    nelec = (cluster.nocc, cluster.nocc)
    norb = int(cluster.norb)

    # --- 1) Sample / cache the count dictionary -----------------------------
    if cluster_h5_path is not None:
        sqd_quantum_sampling.provision_quantum_sample(
            cluster_h5_path=cluster_h5_path,
            workdir=sqd_workdir, sqd_cfg=sqd_cfg, frag_idx=frag_idx,
            verbose=verbose, restart=restart)
    else:
        # Unfragmented / synthetic cluster (no Vayesta dump).  Write the
        # FCIDUMP directly from the cluster integrals, then ask the sampler
        # for a count_dict (pre-collected or on-the-fly).
        eri_pack = ao2mo.restore(8, np.asarray(cluster.eris), norb)
        tools.fcidump.from_integrals(
            fcidump_path, cluster.heff, eri_pack, norb, nelec,
            nuc=0, ms=0, orbsym=[1] * norb)
        # Synthesise a cluster.h5 only if the user wants on-the-fly sampling
        # (`provision_quantum_sample` expects a cluster file in that path).
        src = sqd_quantum_sampling._resolve_count_dict_for_fragment(
            sqd_cfg, frag_idx)
        if src is None and bool(sqd_cfg.get("sample_on_the_fly", True)):
            import h5py
            fake_cluster_h5 = os.path.join(sqd_workdir, "_cluster_full.h5")
            with h5py.File(fake_cluster_h5, "w") as h5:
                grp = h5.create_group("full_system")
                grp.attrs["norb"] = norb
                grp.attrs["nocc"] = cluster.nocc
                grp.create_dataset("heff", data=np.asarray(cluster.heff))
                grp.create_dataset("eris", data=np.asarray(cluster.eris))
            sqd_quantum_sampling.provision_quantum_sample(
                cluster_h5_path=fake_cluster_h5, workdir=sqd_workdir,
                sqd_cfg=sqd_cfg, frag_idx=frag_idx, verbose=verbose,
                restart=restart)
        else:
            # A pre-collected count_dict (sqd.count_dict_path /
            # per_fragment_samples), or a restart that will reuse the
            # count_dict already in sqd_workdir.  Either way no circuit is
            # built, so there is nothing to synthesise a cluster.h5 for: the
            # FCIDUMP written just above is the cluster Hamiltonian, and
            # cluster_h5_path=None tells the sampler to use it as-is.
            sqd_quantum_sampling.provision_quantum_sample(
                cluster_h5_path=None,
                workdir=sqd_workdir, sqd_cfg=sqd_cfg, frag_idx=frag_idx,
                verbose=verbose, restart=restart)

    count_dict_path = os.path.abspath(os.path.join(sqd_workdir, "count_dict.txt"))

    # --- 2) SQD configuration-recovery loop ---------------------------------
    # `legacy` is the default and runs the in-tree loop that produced the
    # published results; `upstream` delegates to
    # qiskit_addon_sqd.diagonalize_fermionic_hamiltonian with SBD injected
    # through `sci_solver`, which is also what makes `batching: trim`
    # available.  Both return the same contract.
    _settings = sqd_engine_settings(sqd_cfg, norb=norb)
    _engine = _settings["engine"]
    _loop = (_run_sqd_iterations_upstream if _engine == "upstream"
             else _run_sqd_iterations)
    # print(), not verbose.info(): which engine ran is the first thing anybody
    # reading a run needs to know, and this line carries the batching policy
    # too, so it supersedes the logger twin that used to sit beside it.
    #
    # When sqd.trim_norb_threshold is in play the line also says why this
    # cluster got the schedule it got.  Without that, a run where some
    # clusters trim and others do not reads as nondeterminism.
    if _settings["trim_threshold"] is None:
        print("[SQD] engine: %s  batching: %s"
              % (_engine, _settings["batching"]))
    else:
        print("[SQD] engine: %s  batching: %s  (norb=%d %s "
              "sqd.trim_norb_threshold=%d)"
              % (_engine, _settings["batching"], norb,
                 ">=" if _settings["trimmed_by_threshold"] else "<",
                 _settings["trim_threshold"]))
    sqd_result = _loop(
        sqd_cfg=sqd_cfg, sqd_workdir=sqd_workdir, norb=norb, nelec=nelec,
        fcidump_path=fcidump_path, count_dict_path=count_dict_path,
        verbose=verbose, restart=restart)
    verbose.info("[SQD] best-iteration energy: %.10f Ha (over %d iter)",
                 sqd_result["best"]["energy"], len(sqd_result["history"]))

    # --- 3) the final single SBD job (RDM dumping only when a route needs it)
    #
    # `sqd.ext_sqd: false` asks for plain SQD -- the recovery loop's own best
    # subspace, with no dominant-configuration selection and no PyCI single
    # excitations.  Two cases, and the cheap one is worth taking:
    #
    #   * RDMs needed -> one SBD job with `--rdm 1` in the unaugmented
    #     subspace, because the loop ran `--rdm 0` throughout and so no RDMs
    #     exist for it;
    #   * RDMs not needed (the CI-coefficient assembly routes) -> no job at
    #     all.  `best` already carries the energy, the amplitudes and both
    #     determinant lists for exactly that subspace, so submitting SBD
    #     would re-solve a problem whose answer is in hand.
    _ext_on = resolve_ext_sqd(sqd_cfg)
    if needs_final_sbd_job(_ext_on, need_rdm):
        ext = _run_ext_sqd(sqd_cfg, sqd_workdir, norb, nelec, verbose=verbose,
                           restart=restart, with_rdm=need_rdm,
                           augment=_ext_on)
    else:
        print("[plain SQD] ext_sqd: false with no RDMs required -- returning "
              "the recovery loop's best subspace directly, with no final SBD "
              "job")
        ext = sqd_result["best"]

    # --- 4) Pack into the FCI/SCI return contract ---------------------------
    # The SBD energy includes the nuclear repulsion (FCIDUMP `nuc=0` so this
    # collapses to the electronic eigenvalue), exactly matching the
    # FCI / SCI / SCI_SBD return contract (electronic E of heff+eris).
    e_elec = float(ext["energy"])

    # Build a PySCF _SCIvector from the ext-SQD addresses + amplitudes so the
    # CI-amplitude assembly path (`selected_ci.to_fci(civec, ...)`) works
    # uniformly across all solvers.
    sci_coeff_mat = ext["sci_coeff_flat"].reshape(
        ext["ci_strs_a_unique"].size, ext["ci_strs_b_unique"].size)
    civec = _selected_ci._as_SCIvector(
        sci_coeff_mat, (ext["ci_strs_a_unique"], ext["ci_strs_b_unique"]))

    if need_rdm:
        dm1 = np.asarray(ext["rdm1"])
        dm2 = np.asarray(ext["rdm2"])
    else:
        dm1 = dm2 = None
    return e_elec, dm1, dm2, civec
