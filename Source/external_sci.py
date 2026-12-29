#!/usr/bin/env python
'''
Integration of the SBD (Selected Basis Diagonalization) eigensolver into PySCF's
Selected-CI workflow.

Design
------
PySCF's SCI driver ``selected_ci.kernel_float_space`` grows the determinant
space gradually (``enlarge_space`` -> ``select_strs`` -> C kernels) and, at every
iteration, diagonalizes the Hamiltonian *restricted to the current selected
subspace* via ``myci.eig(hop, ci0, precond, ...)``.

All three diagonalization call sites in ``selected_ci.py`` (the fixed-space
kernel, the growth loop, and the final solve) funnel through ``eig``.  Therefore
overriding ``eig`` is the single cleanest seam: it swaps the diagonalizer
everywhere while leaving the determinant-selection / link-table machinery
untouched.

Why SBD is a natural fit
------------------------
PySCF ``selected_ci`` is *itself* a tensor-product-basis (TPB) scheme.  Look at
``contract_2e`` (``fcivec = ci_coeff.reshape(na, nb)``) and ``enlarge_space``
(``strsa``/``strsb`` are grown *independently* and the CI vector is the dense
``na x nb`` outer product of the selected alpha and beta strings).  SBD uses the
exact same factorization -- it diagonalizes over the full cross product of an
alpha-determinant list and a beta-determinant list.  So there is *no*
representation mismatch: the determinant set PySCF hands SBD is precisely the
kind of space SBD is built to diagonalize.  See the notes at the bottom of this
file for the efficiency caveats.

Data transfer (files), per ``solver.py`` conventions
----------------------------------------------------
SBD is an external MPI executable driven through files.  In the SCI workflow:

* ``fci_dump.txt`` -- the FCIDUMP integrals.  Constant within one ``kernel``
  call, so it is written **once** per ``kernel`` (i.e. once per geometry).
* ``AlphaDets.txt`` / ``BetaDets.txt`` -- the *current* selected alpha/beta
  strings.  These change every SCI cycle, so they are rewritten **on every**
  ``eig`` call.
* Read back: the SCI energy from the SBD log, and ``matrixformwf.txt`` (or ``.bin``, ``sbd.sbd_wf_format``) for the
  full CI vector (needed both to seed the next cycle and to drive PySCF's
  ``enlarge_space`` selection).

Usage
-----
Local A/B test (no SBD binary needed) -- dense reference solver::

    myci = ExternalEigSelectedCI(mol)
    myci.external_solver = custom_eigensolver
    e, civec = myci.kernel(h1e, eri, norb, nelec)

Real SBD run on HPC::

    myci = ExternalEigSelectedCI(mol)
    myci.configure_sbd('config.yaml', workdir='SCI_SBD_tmp')
    e, civec = myci.kernel(h1e, eri, norb, nelec, ecore=ecore)
'''

import copy
import glob
import os
import shlex

try:
    import resource_probe
except ImportError:                     # optional: a run folder assembled
    resource_probe = None               # before this module existed still runs,
                                        # it just records no resource metrics
import subprocess
import sys
import time
import numpy
from pyscf import ao2mo, tools
from pyscf.fci import selected_ci
from pyscf.fci import direct_spin1
from pyscf.fci import cistring

import sbd_wrapper
import scratch_pruning
import scheduler


# ---------------------------------------------------------------------------
# SBD roles
# ---------------------------------------------------------------------------
# One `sbd:` block serves several call sites that may need different binaries,
# launchers or partitions -- notably a multi-root-capable build where a
# single-root one is enough elsewhere.  Rather than have each caller read a
# different block, every SBD call site resolves its settings through
# `role_config`, so which binary a solve uses is decided by WHERE it is called
# from and never by whichever block a caller happened to pick up.
#
# `'excited'` names a configuration overlay, not a physical state: a
# ground-state run with one multi-root binary needs no overlay at all and the
# excited role then IS the ground role.
# ---------------------------------------------------------------------------

SBD_ROLES = ('ground', 'excited')


def _merge_slurm(base, over):
    '''Merge an overlay's ``slurm`` block into the base one.

    One level down, so an overlay can change the preamble or the partition
    without restating mem/time/exclude; ``sbatch`` merges the same way, and
    ``sbatch.extra`` once more.  Scalars and the preamble REPLACE: a preamble is
    an environment, and splicing two environments line by line is how an
    OpenMPI PATH ends up in front of an MPICH binary.
    '''
    out = copy.deepcopy(base or {})
    for key, val in (over or {}).items():
        if key == 'sbatch' and isinstance(val, dict):
            sb = dict(out.get('sbatch') or {})
            for k2, v2 in val.items():
                if k2 == 'extra' and isinstance(v2, dict):
                    extra = dict(sb.get('extra') or {})
                    extra.update(v2)
                    sb['extra'] = extra
                else:
                    sb[k2] = copy.deepcopy(v2)
            out['sbatch'] = sb
        else:
            out[key] = copy.deepcopy(val)
    return out


def role_config(sbd_cfg, role='ground'):
    '''The ``sbd`` block as seen by one role.

    ``role='ground'`` returns the block without its ``excited_state`` overlay.
    ``role='excited'`` applies ``sbd.excited_state`` on top: any key it sets
    replaces the base value, except ``slurm``, which is merged (see
    :func:`_merge_slurm`).  Shared settings -- Davidson block, tolerance, RDM
    options -- are therefore stated once and inherited.

    With no ``excited_state`` block the excited role IS the ground role.  That
    fallback is deliberate: a site with one multi-root-capable binary needs no
    overlay, and the local test configs work that way.  ``_role`` and
    ``_role_source`` record what was resolved, for :func:`describe_role`.

    The result is a deep copy, so a caller can never mutate the shared config.
    '''
    if role not in SBD_ROLES:
        raise ValueError("SBD role %r is not recognised; expected one of %s."
                         % (role, ', '.join(SBD_ROLES)))
    if not sbd_cfg:
        return sbd_cfg
    out = copy.deepcopy({k: v for k, v in sbd_cfg.items()
                         if k != 'excited_state'})
    overlay = sbd_cfg.get('excited_state') if role == 'excited' else None
    if overlay:
        if not isinstance(overlay, dict):
            raise ValueError("sbd.excited_state must be a mapping of sbd keys "
                             "to override; got %r." % (overlay,))
        for key, val in overlay.items():
            if key == 'excited_state':
                raise ValueError("sbd.excited_state cannot itself contain "
                                 "an excited_state block.")
            if key == 'slurm' and isinstance(val, dict):
                out['slurm'] = _merge_slurm(out.get('slurm'), val)
            else:
                out[key] = copy.deepcopy(val)
    out['_role'] = role
    out['_role_source'] = ('sbd.excited_state' if overlay
                           else ('sbd (no excited_state block: excited role '
                                 'uses the ground-state settings)'
                                 if role == 'excited' else 'sbd'))
    return out


# ---------------------------------------------------------------------------
# Scratch pruning (disk-storage optimisation)
# ---------------------------------------------------------------------------
# `sbd.prune_scratch`, the SCI_SBD/FCI_SBD counterpart of `sqd.prune_scratch`:
# same three levels, same Tier-1 file list (both come from
# `scratch_pruning`), different Tier-2 rule, because what a restart needs
# differs between the paths.
#
# What this path leaves on disk, measured on one acetone-sized fragment
# (norb 23, four SCI cycles) -- 39.2 MB for a single cluster at a single
# geometry step:
#
#     iter_001..004/   4 x 7.2 MB   (7.1 MB of it matrixformwf.txt)
#     rdm/             9.2 MB       (7.1 MB matrixformwf.txt + 2.0 MB 2pRDM.txt)
#     fci_dump.txt     200 KB
#     sci_converged_wf000000   1.0 MB
#
# So ~90% of it is wavefunction dumps and Tier 1 alone recovers ~0.25%, the
# same ratio the SQD engines show.  Tier 2 is the whole point.
#
# **Why Tier 2 is unconditionally safe here, unlike on the SQD paths.**  This
# path has no mid-solve restart to protect: `_sbd_iter` is an in-process
# counter, `_submit_sbd_and_wait` writes SUBMITTED and resubmits
# unconditionally rather than skipping a cycle whose status says DONE, and a
# fragment that is restarted therefore re-runs its SCI growth loop from cycle
# 1.  Nothing ever re-reads an earlier cycle's directory.  So each cycle's
# wavefunction is dead the moment `_matrixform_to_dense` has turned it into
# `C`, and the RDM texts are dead the moment `get_rdm1_and_rdm2` has parsed
# them.
#
# Two things are deliberately kept even at `aggressive`:
#
# * the LATEST cycle's `matrixformwf.txt` -- when the loop ends that is the
#   converged wavefunction, it costs one file, and it is self-describing (SBD
#   writes `<coeff> # <ia>: <alpha_bits> <ib>: <beta_bits>`), so it stays
#   interpretable after its AlphaDets/BetaDets have gone (with
#   `sbd.sbd_wf_format: bin` the dump is `matrixformwf.bin`, amplitudes only,
#   so that cycle's AlphaDets/BetaDets are kept with it:
#   `scratch_pruning.prune_tier1` / `prune_wf_dump`);
# * everything in `scratch_pruning.KEEP_ALWAYS`, plus `fci_dump.txt` and
#   `sci_converged_wf*` at the scratch root.  The FCIDUMP is re-read by every
#   later cycle AND by the final RDM job, and the `*_wf*` binary is what that
#   job warm-starts from.  Both live at the root and none of the pruners
#   below ever touch the root, which is the mechanism that keeps them safe.

# Files whose only consumer is an in-process parse, so they are dead weight
# once the call that asked for them has returned (Tier 2).
_PRUNE_RDM_FILES = ("1pRDM.txt", "2pRDM.txt")
# The wavefunction dump (matrixformwf.txt, or .bin) is removed through
# scratch_pruning.prune_wf_dump.


def _prune_report(verbose, label, removed, level):
    if not removed:
        return
    msg = ('  SBD: pruned %d scratch file(s) in %s (prune_scratch=%s)'
           % (removed, label, level))
    if verbose:
        verbose.info(msg)
    else:
        print(msg, flush=True)


def prune_sci_cycle(sbd_workdir, iteration, level, verbose=None):
    '''Prune after one SCI cycle's SBD job (``iter_<iteration>/``).

    Tier 1 on the cycle just finished, and at ``aggressive`` the
    ``matrixformwf.txt`` (or ``.bin``) of every *earlier* cycle -- so the wavefunction kept
    on disk is always the most recent one, which is the converged one once the
    growth loop stops.

    Call this only after the cycle's wavefunction has been read back
    (:func:`_matrixform_to_dense`); it is what makes the file disposable.
    '''
    if level not in ('safe', 'aggressive'):
        return 0
    cur = os.path.join(sbd_workdir, 'iter_%03d' % iteration)
    removed = scratch_pruning.prune_tier1(cur)
    if level == 'aggressive':
        for prev in range(1, iteration):
            removed += scratch_pruning.prune_wf_dump(
                os.path.join(sbd_workdir, 'iter_%03d' % prev))
    _prune_report(verbose, 'iter_%03d' % iteration, removed, level)
    return removed


def prune_sbd_rdm_dir(workdir, level, verbose=None, prune_wf=True):
    '''Prune after an SBD ``--rdm 1`` job, once its RDMs have been parsed.

    Tier 1 always; at ``aggressive`` also ``1pRDM.txt`` / ``2pRDM.txt`` (read
    exactly once, by :func:`sbd_wrapper.get_rdm1_and_rdm2`) and, unless
    ``prune_wf`` is false, the ``matrixformwf.txt`` (or ``.bin``) that job dumped.

    ``prune_wf=False`` is for :func:`fci_sbd_solve` with ``need_civec``, where
    the same directory's wavefunction is the returned CI vector's only
    on-disk form.  :meth:`ExternalEigSelectedCI.make_rdm12_sbd` never reads
    its dump at all -- see the note in that method.
    '''
    if level not in ('safe', 'aggressive'):
        return 0
    removed = scratch_pruning.prune_tier1(workdir)
    if level == 'aggressive':
        for fn in _PRUNE_RDM_FILES:
            removed += scratch_pruning.try_remove(os.path.join(workdir, fn))
        if prune_wf:
            removed += scratch_pruning.prune_wf_dump(workdir)
    _prune_report(verbose, os.path.basename(workdir.rstrip(os.sep)),
                  removed, level)
    return removed


# ---------------------------------------------------------------------------
# Dense reference path (matrix-in).  Kept for correctness baselines / A-B tests.
# ---------------------------------------------------------------------------
def build_subspace_hamiltonian(op, ndim, dtype=float):
    '''Materialize the dense Hamiltonian of the *current* selected subspace.

    ``op`` is the matrix-vector product H @ x supplied by the SCI driver
    (internally ``contract_2e`` over the selected determinants).  Applying it to
    each Cartesian unit vector reconstructs the full (small) subspace matrix.

    Cheap because the selected space is, by construction, small.  Use it when a
    solver wants an explicit matrix rather than a matvec.
    '''
    H = numpy.empty((ndim, ndim), dtype=dtype)
    e = numpy.zeros(ndim, dtype=dtype)
    for i in range(ndim):
        e[i] = 1.0
        H[:, i] = op(e)
        e[i] = 0.0
    # Symmetrize to kill any tiny asymmetry from the matvec kernels.
    H = 0.5 * (H + H.T)
    return H


def custom_eigensolver(op, x0, precond, nroots=1, ndim=None, verbose=None,
                       **kwargs):
    '''Dense reference eigensolver: materialize H and call ``numpy.eigh``.

    Correct but not efficient -- it exists so the integration can be validated
    without the SBD binary, and so the external-solver hook can be exercised on a
    laptop.  Returns ``(e_list, c_list)``; ``ExternalEigSelectedCI.eig`` unpacks
    the ``nroots == 1`` case to PySCF's convention.
    '''
    if ndim is None:
        ndim = x0[0].size
    H = build_subspace_hamiltonian(op, ndim)
    w, v = numpy.linalg.eigh(H)
    e = [float(w[i]) for i in range(nroots)]
    c = [numpy.ascontiguousarray(v[:, i]) for i in range(nroots)]
    return e, c


# ---------------------------------------------------------------------------
# SBD configuration / command construction.
# ---------------------------------------------------------------------------
def load_sbd_config(config_path):
    '''Load the eigensolver-relevant keys from ``config.yaml``.'''
    import yaml
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def sbd_parallel_layout(cfg):
    '''Single source of truth for SBD's parallel layout.

    The SBD ``mpirun -np`` rank count AND the Slurm allocation
    (``--ntasks`` / ``--gres`` / ``--cpus-per-task``) are derived together
    from here, so the command SBD launches and the resources Slurm grants can
    never disagree (the previous footgun was ``mpirun -np`` and
    ``--ntasks``/``--gres`` being set independently).

    Knobs:

    * ``gpus_per_batch`` -- GPU runs: how many GPUs to request
      (``--gres=gpu:<n>``).
    * ``cpus_per_gpu`` -- GPU runs: support MPI ranks PER GPU (default 8).
      SBD's GPU build runs CPU MPI ranks that feed each GPU, so the rank count
      MUST stay tied to the GPU count -- ``nranks = gpus_per_batch *
      cpus_per_gpu`` -- otherwise the GPUs are not engaged (too few support
      ranks) and the binary falls back to the CPU cores of the GPU node.
      Tunable (the old hardcoded 16 is now this knob); >= 8 recommended.
    * ``cpus_per_batch`` -- CPU runs only: the MPI rank count (ignored for GPU).
    * ``sbd_omp_threads`` -- OMP threads per rank (both modes).
    * ``gpu_type`` -- GPU runs, optional: a Slurm GPU type (e.g. ``'a100'``).
      When set, GPUs are requested as ``--gpus-per-node=<type>:<n>`` so the job
      lands only on that GPU model (e.g. MSU, where only a100 nodes are usable).

    Returns a dict::

        nranks        -- mpirun -np
                         (GPU: gpus_per_batch * cpus_per_gpu; CPU: cpus_per_batch)
        omp           -- OMP_NUM_THREADS    (threads per rank)
        ntasks        -- Slurm --ntasks          (== nranks)
        cpus_per_task -- Slurm --cpus-per-task   (== omp)
        gpus_per_node -- Slurm --gpus-per-node  GPU count, or None (CPU runs)
    '''
    proc_type = cfg['proc_type']
    if proc_type not in (0, 1):
        raise ValueError("proc_type must be 0 (CPU) or 1 (GPU); got %r"
                         % proc_type)
    # OMP_NUM_THREADS per rank, honoured for BOTH modes (default 1).
    omp = int(cfg.get('sbd_omp_threads', 1) or 1)
    if proc_type == 1:        # GPU: nranks = gpus * support-ranks-per-gpu
        ngpu = int(cfg['gpus_per_batch'])
        if ngpu < 1:
            raise ValueError("gpus_per_batch must be >= 1 for proc_type=1 (GPU)")
        cpus_per_gpu = int(cfg.get('cpus_per_gpu', 8))
        if cpus_per_gpu < 1:
            raise ValueError("cpus_per_gpu must be >= 1 (SBD GPU mode needs "
                             "support ranks per GPU; >= 8 recommended)")
        nranks = ngpu * cpus_per_gpu
        # Optional GPU type: when ``gpu_type`` is set (e.g. 'a100' on MSU, where
        # only a100 nodes may be used) the request becomes
        # ``--gpus-per-node=<type>:<n>`` so Slurm pins the job to that GPU model;
        # otherwise it is the plain count ``--gpus-per-node=<n>``.
        gpu_type = cfg.get('gpu_type')
        gpus_per_node = f"{gpu_type}:{ngpu}" if gpu_type else ngpu
        # GPU SBD runs on ONE node (its gpus_per_batch GPUs).  Pin all ranks to
        # a single node via --ntasks-per-node (= nranks) so the job never spans
        # nodes -- the robust way to force single-node placement WITHOUT relying
        # on --nodes, which some Slurm configs reject.  NB: this only schedules
        # if one node can host nranks*omp cores; size cpus_per_gpu/omp so that
        # gpus_per_batch * cpus_per_gpu * sbd_omp_threads <= cores/node.
        return dict(nranks=nranks, omp=omp, ntasks=nranks,
                    cpus_per_task=omp, gpus_per_node=gpus_per_node,
                    ntasks_per_node=nranks)
    # CPU: nranks = cpus_per_batch
    ncpu = int(cfg['cpus_per_batch'])
    if ncpu < 1:
        raise ValueError("cpus_per_batch must be >= 1 for proc_type=0 (CPU)")
    return dict(nranks=ncpu, omp=omp, ntasks=ncpu,
                cpus_per_task=omp, gpus_per_node=None, ntasks_per_node=None)


def _mpi_env_arg(proc_type, name, value, flavor=None):
    '''Return the launcher flag that exports an environment variable, in the
    syntax of the MPI implementation used for this ``proc_type``.

    The GPU and CPU SBD builds use different MPI stacks with INCOMPATIBLE
    env-passing syntax, so the option must match the launcher:

    * ``proc_type == 0`` (CPU build, **OpenMPI**) -> ``-x NAME=VALUE``
    * ``proc_type == 1`` (GPU build, **MPICH/Hydra**) -> ``-env NAME VALUE``
      (space-separated; MPICH does NOT accept OpenMPI's ``-x``.  ``-genv`` is
      the equivalent "set for all ranks" form.)

    ``flavor`` ('openmpi' or 'mpich', from ``sbd.mpi_flavor``) overrides this
    default, e.g. for a GPU build whose MPI is OpenMPI (the NVIDIA HPC SDK's).
    '''
    if flavor is None:
        flavor = 'mpich' if proc_type == 1 else 'openmpi'
    if flavor == 'mpich':   # MPICH / Hydra
        return f"-env {name} {value}"
    return f"-x {name}={value}"   # OpenMPI


def _mpi_bind_arg(cfg, proc_type):
    '''``--bind-to <mode>`` for Open MPI's ``mpirun`` under LSF, or under
    Slurm when ``mpi_bind_to`` is set, else ``''``.

    Under LSF the SBD jobs get no per-job cpuset, and Open MPI's default
    binding put ``mpirun -np 1`` on core 0 of the host (with its SMT sibling);
    separate jobs on one host would then share that core (inferred, not
    tested).  On one LSF cluster the time of one such job outside SBD's logged
    phases (mostly the matrix-form wavefunction dump; one 5,975 x 5,975 batch,
    A100) was 690 s with the default binding and 404 s with ``--bind-to
    none``.  ``mode`` is ``mpi_bind_to`` (default ``none``); ``''``, ``null`` or
    ``false`` pass nothing.  The flavor is resolved as in :func:`_mpi_env_arg`
    (Open MPI unless it is ``mpich``).  MPICH is unchanged.

    Under Slurm nothing is added unless ``mpi_bind_to`` is set: Open MPI's
    default binding made ``mpirun`` fail on one Slurm cluster (CPU build), and
    ``mpi_bind_to: none`` avoids it there; elsewhere the default is kept.'''
    if scheduler.get(cfg).name != 'lsf' and 'mpi_bind_to' not in cfg:
        return ''
    flavor = cfg.get('mpi_flavor')
    if flavor is None:
        flavor = 'mpich' if proc_type == 1 else 'openmpi'
    if flavor == 'mpich':
        return ''
    mode = cfg.get('mpi_bind_to', 'none')
    mode = '' if mode is None or mode is False else str(mode).strip()
    return f"--bind-to {mode} " if mode else ''


def _count_det_strings(path):
    """Number of determinant bitstrings (non-empty lines) in a det file, or
    ``-1`` if the file is missing/unreadable so the caller can fall back to the
    static comm sizes."""
    try:
        with open(path) as fh:
            return sum(1 for ln in fh if ln.strip())
    except OSError:
        return -1


def _auto_comm_sizes(cfg, nranks, n_alpha, n_beta):
    """Pick ``(adet, bdet, task)`` wavefunction-partition sizes from the number
    of alpha strings, using the ascending ladder ``cfg['sbd_comm_size_tiers']``
    (each entry ``[min_alpha_strings, adet, bdet, task]``).

    The highest tier whose ``min_alpha_strings <= n_alpha`` wins.  This is the
    main guardrail against SBD OOM: each rank holds W ~ (n_alpha/adet)*(n_beta/
    bdet), so a bigger subspace triggers a finer split and less memory per GPU.

    Safety: the chosen split is only used if it is physically valid -- every
    factor must fit its determinant count (adet<=n_alpha, bdet<=n_beta) and the
    product must divide ``nranks`` (SBD needs h_comm_size = nranks/product to be
    a positive integer).  Otherwise it falls back to ``(1, 1, 1)`` (no split),
    which is always safe because an un-splittable subspace is necessarily small.
    """
    tiers = cfg.get("sbd_comm_size_tiers") or [[0, 1, 1, 1]]
    adet = bdet = task = 1
    for entry in sorted(tiers, key=lambda e: int(e[0])):
        if n_alpha >= int(entry[0]):
            adet, bdet, task = int(entry[1]), int(entry[2]), int(entry[3])
    if (adet < 1 or bdet < 1 or task < 1 or adet > n_alpha or bdet > n_beta
            or nranks % (adet * bdet * task) != 0):
        return 1, 1, 1
    return adet, bdet, task


def _build_sbd_command(cfg, fcidump_path, adet_path, bdet_path, rdm=0,
                       savename=None, loadname=None, dump_wf=True):
    '''Assemble the SBD ``mpirun`` command, mirroring ``solver.py``.

    ``savename`` / ``loadname`` wire up SBD's binary wavefunction restart
    (``--savename`` writes the converged vector; ``--loadname`` seeds the
    Davidson start with a previously saved vector instead of the HF guess).
    Used to warm-start the final ``--rdm 1`` job from the converged SCI
    wavefunction so it skips straight to RDM construction.  ``LoadWavefunction``
    maps the saved vector onto the current determinant space *by matching
    bitstrings* (unmatched determinants are zero-filled and the result is
    renormalized), so the loaded state only sets the initial guess -- the final
    eigenvector, energy and RDMs are still whatever Davidson converges to.

    The ``-np`` rank count and ``OMP_NUM_THREADS`` come from
    :func:`sbd_parallel_layout` -- the SAME source the Slurm ``--ntasks`` /
    ``--gres`` / ``--cpus-per-task`` are derived from -- so the launched
    command and the requested allocation are guaranteed consistent.  The
    ``OMP_NUM_THREADS`` export uses the launcher syntax matching the MPI stack
    of the selected build (OpenMPI ``-x`` for CPU, MPICH ``-env`` for GPU); see
    :func:`_mpi_env_arg`.

    Two differences vs. ``solver.py`` are deliberate and important for SCI:

    * ``--rdm`` defaults to ``0`` -- RDMs are not needed *inside* the SCI growth
      loop (the subspace is still changing).  After convergence the caller may
      request ``rdm=1`` for a single final diagonalization so SBD emits the
      1-/2-RDMs directly (see :meth:`ExternalEigSelectedCI.make_rdm12_sbd`),
      instead of rebuilding the 2-RDM single-threaded with PySCF.
    * carryover is left **disabled** (``--carryover_type`` is never passed, so it
      defaults to 0).  SBD must diagonalize in *exactly* the space PySCF selected
      and must not grow it on its own -- PySCF's ``enlarge_space`` owns subspace
      growth.  ``--dump_matrix_form_wf`` makes SBD write the full CI vector.
    '''
    # The generated Slurm script ``cd``s into the (absolute) workdir before
    # launching this command, so every file path passed to the SBD binary must
    # be ABSOLUTE -- a relative ``workdir/AlphaDets.txt`` would be resolved
    # against the already-cd'd workdir and double its prefix, so SBD would fail
    # to open its det / FCIDUMP / wavefunction files.  (matrixformwf.txt stays a
    # bare basename on purpose: it is an OUTPUT written into the cwd = workdir.)
    fcidump_path = os.path.abspath(fcidump_path)
    adet_path = os.path.abspath(adet_path)
    if bdet_path:
        bdet_path = os.path.abspath(bdet_path)
    if savename:
        savename = os.path.abspath(savename)
    if loadname:
        loadname = os.path.abspath(loadname)

    layout = sbd_parallel_layout(cfg)
    proc_type = cfg['proc_type']
    exe = cfg['sbd_exe_path_gpu'] if proc_type == 1 else cfg['sbd_exe_path_cpu']
    omp_env = _mpi_env_arg(proc_type, "OMP_NUM_THREADS", layout['omp'],
                           cfg.get('mpi_flavor'))
    # The launcher may be an ABSOLUTE path (sbd.mpi_launcher) so it resolves
    # without depending on PATH -- avoids "mpirun: command not found" on nodes
    # where the module/PATH setup did not apply or the MPI install isn't mounted.
    launcher = cfg.get('mpi_launcher', 'mpirun')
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
    # pre-guardrail behaviour of commit 0000c598, EXCEPT that the comm sizes are
    # passed on GPU too -- see below.
    if not bool(cfg.get('sbd_advanced_memory', False)):
        # This branch used to read ``if proc_type == 0``, on the belief recorded
        # in its own comment that "the comm_size options are ignored in GPU
        # runs".  They are not: the advanced branch below says so explicitly
        # ("VERIFIED that the SBD_THRUST (GPU) build honours these"), and
        # omitting them does not mean "no split" -- it means SBD falls back to
        # 1/1/1, so h_comm_size = nranks / 1 = nranks.  The mem:separate GPU
        # build (build_gpu_sep) SEGFAULTS for h_comm_size > 1, which is exactly
        # what every SCI_SBD GPU run did: signal 11 immediately after
        # makeQChamDiagTerms, reported by Slurm as FAILED 139.  sqd_solver.py
        # already carried this fix, which is why SQD GPU runs succeeded on the
        # same node, same binary and same footprint while SCI GPU runs died --
        # the two command builders had silently diverged.
        if proc_type == 0 or 'sbd_adet_comm_size' in cfg:
            # Defaulting a missing factor to 1 would silently shrink the
            # product -- e.g. adet alone gives 2 where 8 ranks need 8 -- and
            # SBD then runs with h_comm_size > 1.  A partially specified split
            # is a config error, not something to paper over, so validate the
            # product the same way the advanced branch below does.
            adet_cs = int(cfg.get('sbd_adet_comm_size', 1))
            bdet_cs = int(cfg.get('sbd_bdet_comm_size', 1))
            task_cs = int(cfg.get('sbd_task_comm_size', 1))
            comm_prod = adet_cs * bdet_cs * task_cs
            if comm_prod < 1 or layout['nranks'] % comm_prod != 0:
                raise ValueError(
                    f"SBD comm-size product adet*bdet*task = {comm_prod} "
                    f"({adet_cs}/{bdet_cs}/{task_cs}) must be a positive "
                    f"divisor of nranks = {layout['nranks']} (SBD sets "
                    f"h_comm_size = nranks / product). Set all three of "
                    f"sbd.sbd_adet_comm_size / sbd_bdet_comm_size / "
                    f"sbd_task_comm_size, or adjust gpus_per_batch / "
                    f"cpus_per_gpu.")
            if proc_type == 1 and comm_prod != layout['nranks']:
                raise ValueError(
                    f"SBD comm-size product adet*bdet*task = {comm_prod} "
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
        # Wavefunction partition across ranks -- passed for BOTH CPU and GPU.
        # VERIFIED that the SBD_THRUST (GPU) build honours these: MakeHelpers +
        # BasisInitVector size each rank's W as (n_alpha/adet)*(n_beta/bdet), so
        # raising them shrinks the Davidson vectors -- the dominant GPU
        # allocation for large subspaces -- linearly across GPUs.  When
        # sbd_auto_comm_size is on (GPU), the split is chosen from the number of
        # strings in the det files so small clusters run un-split and large ones
        # distribute automatically; otherwise the static sbd_*_comm_size are used.
        if proc_type == 1 and cfg.get('sbd_auto_comm_size', False):
            n_a = _count_det_strings(adet_path)
            n_b = _count_det_strings(bdet_path) if bdet_path else n_a
            if n_a > 0 and n_b > 0:
                adet_cs, bdet_cs, task_cs = _auto_comm_sizes(
                    cfg, layout['nranks'], n_a, n_b)
            else:   # unreadable det file -> fall back to the static knobs
                adet_cs = int(cfg.get('sbd_adet_comm_size', 1))
                bdet_cs = int(cfg.get('sbd_bdet_comm_size', 1))
                task_cs = int(cfg.get('sbd_task_comm_size', 1))
        else:
            adet_cs = int(cfg.get('sbd_adet_comm_size', 1))
            bdet_cs = int(cfg.get('sbd_bdet_comm_size', 1))
            task_cs = int(cfg.get('sbd_task_comm_size', 1))
        comm_prod = adet_cs * bdet_cs * task_cs
        if comm_prod < 1 or layout['nranks'] % comm_prod != 0:
            raise ValueError(
                f"SBD comm-size product adet*bdet*task = {comm_prod} must be a "
                f"positive divisor of nranks = {layout['nranks']} (SBD sets "
                f"h_comm_size = nranks / product, which must be a positive "
                f"integer). Adjust sbd_adet_comm_size / sbd_bdet_comm_size / "
                f"sbd_task_comm_size, gpus_per_batch, or cpus_per_gpu.")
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
            use_pre = int(cfg.get('sbd_use_precalculated_dets', 0))
            base += f"--use_precalculated_dets {use_pre} "
            max_gb = int(cfg.get('sbd_max_memory_gb_dets', 0))
            if use_pre == 0 and max_gb > 0:
                base += f"--max_memory_gb_for_determinants {max_gb} "
    base += (
        f"--init {cfg['sbd_init']} --shuffle {cfg['sbd_shuffle']} "
        f"--carryover_ratio {cfg['sbd_carryover_ratio']}"
    )
    base += f" --rdm {int(rdm)}"
    # The CI vector is dumped as TEXT, so its size grows with the determinant
    # space: ~0.4 GB at 7e6 determinants, which extrapolates to tens of GB for
    # a full-CI space.  The selected-CI path needs it (PySCF owns the next
    # growth cycle and must see the coefficients); the FCI-SBD path does not
    # when only the energy and the RDMs are wanted, so it is made optional
    # rather than always paid for.
    # sbd.sbd_wf_format 'bin' writes matrixformwf.bin instead (amplitudes only;
    # sbd_wrapper.wf_dump_name raises unless sbd_shuffle is 0).  Checked only
    # when a dump is asked for: dump_wf false still passes no dump option.
    if dump_wf:
        base += f" --dump_matrix_form_wf {sbd_wrapper.wf_dump_name(cfg)}"
    if savename:
        base += f" --savename {savename}"
    if loadname:
        base += f" --loadname {loadname}"
    return base


# ---------------------------------------------------------------------------
# Slurm submission for each SBD diagonalization.
#
# Every SCI growth cycle submits its SBD run as its own Slurm job whose
# resources come from the ``slurm`` block of config.yaml, then blocks until the
# job finishes.  The pattern (status-file driven, no squeue/sacct polling)
# mirrors EWF-CI_Geom_Opt_HPC.py: the job writes RUNNING/DONE/FAILED to a status
# file and the driver only reads the local filesystem.
# ---------------------------------------------------------------------------
def _write_sbd_job_script(workdir, run_cmd, log_path, status_path, cfg,
                            extra_exclude=None):
    '''Write the per-cycle SBD Slurm batch script and return its path.

    ``extra_exclude`` is an iterable of node names to add to ``--exclude`` on
    top of any user-configured ``sbatch.extra.exclude`` -- used by the bad-node
    auto-retry in :func:`sbd_eigensolver` to steer a resubmission away from a
    node whose environment cannot run ``mpirun``.

    Resource consistency
    --------------------
    ``--ntasks``, ``--gpus-per-node`` and ``--cpus-per-task`` are NOT taken from
    ``slurm.sbatch``; they are DERIVED from :func:`sbd_parallel_layout`
    (``proc_type`` + ``gpus_per_batch`` / ``cpus_per_gpu`` / ``cpus_per_batch``)
    so the Slurm allocation always matches the SBD ``mpirun -np``.  GPUs are
    requested with ``--gpus-per-node=<n>`` (more reliable than ``--gres=gpu:<n>``
    on some Slurm versions).  Any of these keys -- including a legacy ``gres`` --
    found in ``slurm.sbatch`` is dropped (with a warning if it conflicts with the
    derived value); they are single-sourced, not duplicated.

    Everything else under ``cfg['slurm']['sbatch']`` (partition, nodes, mem,
    time, account/``extra``, ...) is emitted verbatim as ``#SBATCH --key=value``.
    The SBD command's own stdout/stderr go to ``log_path`` (so the existing
    parsers still work); the Slurm-level stdout/stderr go to
    ``slurm.out``/``slurm.err``.

    Environment preamble
    --------------------
    ``cfg['slurm']['preamble']`` (a block string or a list of lines) is emitted
    verbatim inside the sub-job script, right before ``mpirun``, so the GPU/MPI
    environment (``module load ...``, ``export PATH/LD_LIBRARY_PATH ...``) is set
    up ON the compute node itself.  This guarantees the right environment even
    when the parent job's exported env does not reach the node -- the cause of
    intermittent ``mpirun`` failures on some merzk-a100 nodes.
    '''
    # Every file path written into the generated script MUST be absolute: the
    # child SBD job's working directory is the sbatch submission dir, which is
    # NOT guaranteed to be the directory that holds a relative workdir -- so a
    # relative status/log/workdir path resolves against the wrong cwd and the
    # job fails with "No such file or directory" (the status write happens
    # before the in-script `cd`, and the log redirect after it doubles a
    # relative workdir prefix).  abspath() runs here in the PARENT process,
    # whose cwd is the run directory, so it yields the correct locations.
    workdir = os.path.abspath(workdir)
    status_path = os.path.abspath(status_path)
    log_path = os.path.abspath(log_path)
    # No dump of an earlier attempt (either format) may be read as this job's.
    sbd_wrapper.remove_wf_dumps(workdir, cfg)

    # Settings block of the chosen scheduler (sbd.slurm or sbd.lsf), and its
    # resource options (sbatch / bsub).
    sched = scheduler.get(cfg)
    slurm = cfg.get(sched.name, {}) or {}
    sbatch = dict(slurm.get(sched.resources_key, {}) or {})

    if sched.name == "slurm":
        # Merge configured exclude (sbatch.extra.exclude) with any dynamically
        # discovered bad nodes (extra_exclude) into a single --exclude list.
        extra = dict(sbatch.get('extra', {}) or {})
        excl = []
        for n in str(extra.get('exclude', '')).split(','):
            if n.strip():
                excl.append(n.strip())
        for n in (extra_exclude or []):
            if n and n not in excl:
                excl.append(n)
        if excl:
            extra['exclude'] = ','.join(excl)
            sbatch['extra'] = extra

        # Strip the layout-controlled keys from the user block (warn on conflict),
        # then inject the authoritative derived values -- one source of truth.  A
        # user-supplied 'gres' is always dropped: GPUs are requested via
        # --gpus-per-node, so a stray gres would double-request.
        layout = sbd_parallel_layout(cfg)
        derived = {'ntasks': layout['ntasks'],
                   'ntasks_per_node': layout['ntasks_per_node'],
                   'gpus_per_node': layout['gpus_per_node'],
                   'cpus_per_task': layout['cpus_per_task'],
                   'gres': None}
        for key, dval in derived.items():
            for variant in {key, key.replace('_', '-')}:
                if variant in sbatch:
                    uval = sbatch.pop(variant)
                    if dval is not None and str(uval) != str(dval):
                        print(f"[warn] sbd.slurm.sbatch.{variant}={uval!r} overridden "
                              f"-> {dval} (derived from proc_type + gpus_per_batch/"
                              f"cpus_per_gpu/cpus_per_batch).", file=sys.stderr)
                    elif key == 'gres':
                        print(f"[warn] sbd.slurm.sbatch.{variant}={uval!r} dropped; "
                              f"GPUs are requested via --gpus-per-node.",
                              file=sys.stderr)
        sbatch['ntasks'] = layout['ntasks']
        if layout['ntasks_per_node'] is not None:
            sbatch['ntasks_per_node'] = layout['ntasks_per_node']
        if layout['gpus_per_node'] is not None:
            sbatch['gpus_per_node'] = layout['gpus_per_node']
        if layout['cpus_per_task'] > 1:
            sbatch['cpus_per_task'] = layout['cpus_per_task']

    else:
        # Other schedulers: excluded hosts come from the block's 'exclude'
        # list plus the bad-node retry; the back end renders the layout.
        excl = slurm.get('exclude') or []
        if isinstance(excl, str):
            excl = excl.split(',')
        excl = [str(h).strip() for h in excl if str(h).strip()]
        excl += [h for h in (extra_exclude or []) if h and h not in excl]
        sbatch = sched.sub_job_resources(sbatch, sbd_parallel_layout(cfg), excl)

    job_name = 'sbd_' + os.path.basename(workdir)
    slurm_out = os.path.join(workdir, 'slurm.out')
    slurm_err = os.path.join(workdir, 'slurm.err')

    header = sched.header(job_name, slurm_out, slurm_err, sbatch)

    # Optional environment preamble (sbd.slurm.preamble): module loads + PATH /
    # LD_LIBRARY_PATH exports emitted verbatim INSIDE the sub-job script, so the
    # GPU/MPI environment is guaranteed on the compute node even when the parent
    # job's environment does not propagate to it (observed on some merzk-a100
    # nodes -> mpirun failure).  Accepts a block string or a list of lines.
    preamble = slurm.get('preamble', '')
    if isinstance(preamble, (list, tuple)):
        preamble = "\n".join(str(x) for x in preamble)
    preamble = str(preamble).strip()
    preamble_block = ""
    if preamble:
        preamble_block = (
            f"# --- sbd.{sched.name}.preamble: set up GPU/MPI env on this node --------\n"
            "set +u  # module/env scripts commonly reference unset variables\n"
            f"{preamble}\n"
            "set -u\n"
        )

    # Fail FAST and CLEARLY if the MPI launcher is not resolvable on this node
    # (the "mpirun: command not found" that strikes only some merzk-a100 nodes
    # when the MPICH install isn't mounted there, or the module/PATH setup did
    # not apply).  Turns a cryptic shell error into a node-identifying message
    # and a clean FAILED status (via the EXIT trap) the driver can report.
    launcher = cfg.get('mpi_launcher', 'mpirun')
    ql = shlex.quote(launcher)
    node_marker = os.path.join(workdir, 'mpirun_missing.node')
    # The node and, with the node checks (LSF), the reason (scheduler.Slurm.node_checks).
    marker_write = (f'{{ hostname -s; echo "MPI launcher {ql} not found"; }}'
                    if sched.node_checks else "hostname -s")
    launcher_guard = (
        f"if ! command -v {ql} >/dev/null 2>&1; then\n"
        # Record the bad node so the driver can resubmit elsewhere (auto-retry).
        f"    {marker_write} > {shlex.quote(node_marker)} 2>/dev/null || true\n"
        f"    echo \"ERROR: MPI launcher {ql} not found on node $(hostname -s).\" >&2\n"
        f"    echo \"  The MPICH install is likely not mounted on this node, or the\" >&2\n"
        f"    echo \"  env preamble (module load / PATH export) did not apply.\" >&2\n"
        f"    echo \"  The driver will resubmit on another node (excluding this one).\" >&2\n"
        f"    echo \"  PATH=$PATH\" >&2\n"
        f"    exit 127\n"
        f"fi\n"
    )

    # Peak device/host memory for this job.  Injected here rather than through
    # sbd.slurm.preamble because the preamble is emitted BEFORE the `cd` above,
    # so a sampler there would write every job's samples into the submission
    # directory instead of the job's own.  The block takes an absolute path and
    # installs no EXIT trap; see Source/resource_probe.py.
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
    gpu_guard = ''
    if cfg['proc_type'] == 1 and sched.node_checks:
        gpu_guard = scheduler.gpu_guard(node_marker, int(cfg['gpus_per_batch']))

    # The job manages its own status file (DONE / FAILED <rc>) via an EXIT trap
    # so the driver never has to query the Slurm controller.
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

    sh_path = os.path.join(workdir, 'sbd_job.sh')
    with open(sh_path, 'w') as fh:
        fh.write(header + "\n\n" + body)
    os.chmod(sh_path, 0o755)
    return sh_path


def _submit_job(sh_path, cfg=None):
    '''Submit ``sh_path`` with the scheduler chosen in ``cfg`` (default Slurm:
    ``sbatch --parsable <sh_path>``) -> job id (str); surface stderr on fail.'''
    sched = scheduler.get(cfg)
    proc = subprocess.run(sched.submit_command(sh_path),
                          input=sched.submit_input(sh_path),
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        prog = sched.submit_program
        raise RuntimeError(
            f"{prog} failed (exit {proc.returncode}) for {sh_path}\n"
            f"--- {prog} stdout ---\n{proc.stdout}\n"
            f"--- {prog} stderr ---\n{proc.stderr}\n"
            f"Hint: check the {sched.directive} directives generated from the "
            f"'{sched.name}' block of config.yaml (e.g. "
            f"{'unknown flags, unavailable partition' if sched.name == 'slurm' else sched.submit_hint}).")
    return sched.parse_job_id(proc.stdout)


def _read_status(path):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except FileNotFoundError:
        return ""


def _wait_for_job(status_path, poll_interval=15, log_path=None, jid=None,
                  cfg=None, node_marker=None, verbose=None):
    '''Block until the job's status file reaches a terminal state and return it
    (``"DONE"`` or ``"FAILED <rc>"``).  The caller decides how to handle a
    failure (e.g. the bad-node auto-retry in :func:`sbd_eigensolver`).  A job
    that ended without writing its status becomes ``FAILED lost``
    (:class:`scheduler.LivenessCheck`).'''
    live = scheduler.LivenessCheck(cfg)
    while True:
        s = _read_status(status_path)
        if s.startswith("DONE") or s.startswith("FAILED"):
            return s
        live.check([(status_path, jid, node_marker)], log=verbose)
        time.sleep(poll_interval)


def _matrixform_to_dense(workdir, strsa, strsb):
    '''Map SBD's ``matrixformwf.txt`` (or ``.bin``) back onto PySCF's dense ``na x nb`` vector.

    SBD writes one line per (alpha, beta) pair::

        <coeff> # <ia>: <alpha_bits> <ib>: <beta_bits>

    so ``sbd_wrapper.extract_bitstring_column(path, 0)`` and ``(path, 1)`` pull
    the two bitstring columns (text indices 3 and 5).  Their alpha/beta labelling
    is *not* relied upon here: SBD may re-sort/shuffle the strings and different
    builds disagree on column order, so the orientation is detected from set
    membership against the PySCF ``strsa``/``strsb`` we sent in.  (Under
    spin-symmetric spaces the two are identical and orientation is irrelevant.)

    ``strsa`` and ``strsb`` are sorted ascending (PySCF stores them that way), so
    the mapping uses ``searchsorted``.
    '''
    # With sbd.sbd_wf_format 'bin' the dump is matrixformwf.bin, read with the
    # det files (sbd_wrapper.read_matrix_form_wf: text columns 3 and 5);
    # without one, matrixformwf.txt is read exactly as before.
    if os.path.isfile(os.path.join(workdir, sbd_wrapper.WF_BIN)):
        path = os.path.join(workdir, sbd_wrapper.WF_BIN)
        coeffs, ints_lo, ints_hi = sbd_wrapper.read_matrix_form_wf(workdir)
    else:
        path = os.path.join(workdir, 'matrixformwf.txt')
        coeffs = numpy.asarray(sbd_wrapper.extract_sci_coeff(path), dtype=float)
        col_lo = sbd_wrapper.extract_bitstring_column(path, 0)   # text column 3
        col_hi = sbd_wrapper.extract_bitstring_column(path, 1)   # text column 5
        ints_lo = numpy.array([int(s, 2) for s in col_lo], dtype=numpy.int64)
        ints_hi = numpy.array([int(s, 2) for s in col_hi], dtype=numpy.int64)

    sa = numpy.asarray(strsa, dtype=numpy.int64)
    sb = numpy.asarray(strsb, dtype=numpy.int64)
    na, nb = len(sa), len(sb)
    if coeffs.size != na * nb:
        raise RuntimeError(
            "SBD returned %d coefficients but the selected space is %d x %d = %d. "
            "Check that SBD carryover is disabled (it must not grow the space)."
            % (coeffs.size, na, nb, na * nb))

    setA = set(sa.tolist())
    setB = set(sb.tolist())
    sample = slice(0, min(ints_lo.size, 128))
    lo_is_alpha = (set(ints_lo[sample].tolist()) <= setA and
                   set(ints_hi[sample].tolist()) <= setB)
    if lo_is_alpha:
        a_ints, b_ints = ints_lo, ints_hi
    else:
        a_ints, b_ints = ints_hi, ints_lo

    ia = numpy.searchsorted(sa, a_ints)
    ib = numpy.searchsorted(sb, b_ints)
    if not (numpy.all(sa[ia] == a_ints) and numpy.all(sb[ib] == b_ints)):
        raise RuntimeError(
            "%s contains determinants not present in the PySCF "
            "selected space -- alpha/beta column orientation may be wrong."
            % os.path.basename(path))

    C = numpy.zeros((na, nb))
    C[ia, ib] = coeffs
    return C


# Basename (under sbd_workdir) of the binary wavefunction SBD saves each SCI
# cycle via --savename and reloads for the final --rdm 1 job via --loadname.
# SBD appends a 6-digit per-rank tag, so the rank-0 file is
# ``<sbd_workdir>/<_SCI_WF_BASENAME>000000``.
_SCI_WF_BASENAME = 'sci_converged_wf'


def _warm_start_enabled(cfg):
    '''True when the final SBD-direct RDM job should warm-start from the SCI
    wavefunction.  Only meaningful with ``rdm_from_sbd`` (otherwise no SBD RDM
    job runs); both default on because they are strictly beneficial and safe
    (loadname only sets the Davidson initial guess).'''
    return (bool(cfg.get('rdm_from_sbd', True))
            and bool(cfg.get('rdm_warm_start', True)))


def _submit_sbd_and_wait(workdir, cmd, cfg, verbose=None, label='SBD'):
    '''Submit one SBD ``mpirun`` job (``cmd``) as a scheduler job in ``workdir``
    and block until it reports DONE, with the bad-node auto-retry: a job whose
    node has no MPI launcher or (LSF only, see ``scheduler.Slurm.node_checks``)
    no usable GPU records the node in ``mpirun_missing.node`` and is
    resubmitted elsewhere, at most ``max_node_retries`` times.

    Factored out of :func:`sbd_eigensolver` so the per-cycle SCI diagonalizations
    and the final ``--rdm 1`` RDM job (:meth:`ExternalEigSelectedCI.make_rdm12_sbd`)
    share identical submission / status-file / bad-node-exclusion handling.
    Returns the ``sbd_solver_logfile.log`` path on success; raises on failure.
    '''
    log_path = os.path.join(workdir, 'sbd_solver_logfile.log')
    status_path = os.path.join(workdir, 'sbd_job.status')
    node_marker = os.path.join(workdir, 'mpirun_missing.node')
    sl = cfg.get(scheduler.get(cfg).name, {}) or {}
    poll = int(sl.get('poll_interval', 15))
    max_node_retries = int(sl.get('max_node_retries', 5))

    excluded = []
    retries = 0
    reason = ''
    while True:
        if os.path.exists(node_marker):     # clear stale marker from a prior try
            os.remove(node_marker)
        sh_path = _write_sbd_job_script(
            workdir, cmd, log_path, status_path, cfg, extra_exclude=excluded)
        with open(status_path, 'w') as fh:
            fh.write('SUBMITTED\n')
        jid = _submit_job(sh_path, cfg)
        if verbose:
            verbose.info('  %s: submitted %s job %s%s, waiting ...', label,
                         scheduler.get(cfg).label, jid,
                         (' [excluding %s]' % ','.join(excluded)) if excluded else '')
        status = _wait_for_job(status_path, poll_interval=poll,
                               log_path=log_path, jid=jid, cfg=cfg,
                               node_marker=node_marker, verbose=verbose)
        if status.startswith('DONE'):
            # Reduce this job's resource samples to peaks and record them
            # beside the log, so the measurement is available without having
            # to parse the raw sample stream later.  Never fatal.
            try:
                rec = (resource_probe.summarize(workdir, label=label)
                       if resource_probe is not None else None)
                if rec and verbose:
                    line = resource_probe.format_peak(rec)
                    if line:
                        print('  %s: %s' % (label, line), flush=True)
            except Exception:
                pass
            return log_path

        # FAILED: did the job find its node unusable?  Resubmit elsewhere.
        bad_node, reason = scheduler.read_node_marker(node_marker)
        tries = retries if scheduler.get(cfg).node_checks else len(excluded)
        if bad_node and tries < max_node_retries:
            retries += 1
            if bad_node not in excluded:
                excluded.append(bad_node)
            if verbose and scheduler.get(cfg).node_checks:
                verbose.info('  %s: node %s unusable (%s); '
                             'resubmitting (retry %d/%d), excluding %s',
                             label, bad_node, reason, retries,
                             max_node_retries, ','.join(excluded))
            elif verbose:
                verbose.info('  %s: mpirun unavailable on node %s; '
                             'resubmitting (retry %d/%d), excluding %s',
                             label, bad_node, len(excluded),
                             max_node_retries, ','.join(excluded))
            continue

        # Different failure, or out of bad-node retries -> give up.
        if scheduler.get(cfg).node_checks:
            extra = scheduler.retry_note(retries, excluded, reason)
        else:
            extra = (' after %d bad-node retr%s (excluded %s)'
                     % (len(excluded), 'y' if len(excluded) == 1 else 'ies',
                        ','.join(excluded))) if excluded else ''
        raise RuntimeError(
            "SBD " + scheduler.get(cfg).label + " job failed (%s)%s; inspect %s and the slurm.out/slurm.err "
            "next to it." % (status, extra, log_path))


def sbd_eigensolver(op, x0, precond, nroots=1, ndim=None, myci=None,
                    verbose=None, **kwargs):
    '''Diagonalize the current selected subspace with the external SBD binary.

    Follows the ``custom_eigensolver`` contract but additionally needs the run
    context, which ``ExternalEigSelectedCI.eig`` threads through as ``myci``:
    the current alpha/beta strings (captured in ``make_hdiag``), ``norb``,
    ``ecore``, the FCIDUMP path, and the loaded ``config.yaml``.
    '''
    if myci is None:
        raise RuntimeError("sbd_eigensolver requires myci context; use it via "
                           "ExternalEigSelectedCI.configure_sbd().")
    if nroots != 1:
        raise NotImplementedError(
            "SBD method 0 returns the ground state only (nroots=1).")

    strsa, strsb = myci._sbd_ci_strs
    norb = myci._sbd_norb
    ecore = myci._sbd_ecore
    cfg = myci.sbd_config
    na, nb = len(strsa), len(strsb)
    if ndim is None:
        ndim = x0[0].size
    assert na * nb == ndim, (na, nb, ndim)

    myci._sbd_iter += 1
    workdir = os.path.join(myci.sbd_workdir, 'iter_%03d' % myci._sbd_iter)
    os.makedirs(workdir, exist_ok=True)

    # Write the current determinant lists (rewritten every cycle).
    sbd_wrapper.write_into_dets(workdir, sbd_wrapper.gen_dets(strsa, norb), 'Alpha')
    sbd_wrapper.write_into_dets(workdir, sbd_wrapper.gen_dets(strsb, norb), 'Beta')

    # When the final RDM will be built by SBD with a warm start, persist this
    # cycle's converged wavefunction to a STABLE absolute path (overwritten each
    # cycle, so after convergence it holds the last cycle's vector).  The path
    # must be absolute because the SBD job runs with cwd = this iter dir.
    savename = None
    if _warm_start_enabled(cfg):
        savename = os.path.join(myci.sbd_workdir, _SCI_WF_BASENAME)

    cmd = _build_sbd_command(
        cfg, myci._sbd_fcidump,
        os.path.join(workdir, 'AlphaDets.txt'),
        os.path.join(workdir, 'BetaDets.txt'), rdm=0, savename=savename)

    # Submit this SBD diagonalization as its own Slurm job (resources from the
    # config.yaml 'slurm' block) and block until it finishes, with the
    # bad-node auto-retry (see _submit_sbd_and_wait).
    t0 = time.time()
    log_path = _submit_sbd_and_wait(
        workdir, cmd, cfg, verbose=verbose,
        label='SBD cycle %d (dim %d x %d)' % (myci._sbd_iter, na, nb))
    wall = time.time() - t0

    e_tot = sbd_wrapper.extract_energy(log_path)
    if e_tot is None:
        raise RuntimeError(
            "SBD did not report an energy; see %s" % log_path)

    # SBD energy already includes the FCIDUMP core energy (nuc=ecore was written
    # in), but PySCF's kernel adds ecore *after* eig returns -- so hand back the
    # electronic energy only.
    e_elec = e_tot - ecore

    C = _matrixform_to_dense(workdir, strsa, strsb)
    c = C.reshape(-1)
    nrm = numpy.linalg.norm(c)
    if nrm > 0:
        c = c / nrm

    if verbose:
        try:
            ndav = sbd_wrapper.extract_float_from_last_davidson(log_path)
        except Exception:
            ndav = None
        verbose.info('  SBD cycle %d: dim %d x %d = %d  E(elec) = %.12g  '
                     'davidson=%s  wall=%.1fs',
                     myci._sbd_iter, na, nb, ndim, e_elec, ndav, wall)

    # The wavefunction is now in `c`, so this cycle's scratch is disposable.
    # Pruning here rather than after the loop means peak disk usage is bounded
    # by one cycle's dump instead of growing with the number of cycles.
    prune_sci_cycle(myci.sbd_workdir, myci._sbd_iter,
                    scratch_pruning.resolve_prune_level(cfg), verbose=verbose)

    return [e_elec], [numpy.ascontiguousarray(c)]


def fci_sbd_solve(h1e, eri, norb, nelec, cfg, workdir, ecore=0.0,
                  need_rdm=True, need_civec=False, verbose=None):
    '''Exact diagonalization of a cluster Hamiltonian by the external SBD
    binary, in the COMPLETE determinant space.

    FCI-SBD stands to FCI as SCI-SBD stands to SCI: the determinant space and
    the Hamiltonian are PySCF's, the eigensolver is SBD.  Here the space is
    simply every string of the right electron count, so there is no selection
    and no growth loop -- a single SBD job does the whole job.

    Why it exists.  PySCF's own Davidson holds the full subspace on one node:
    a 17-orbital, 9+9-electron cluster is 5.9e8 determinants, 4.4 GB per
    vector, and a ``max_space=12`` Davidson therefore needs of order 100 GB on
    a single machine.  SBD distributes the vectors over MPI ranks and a GPU,
    which is what makes the same diagonalization routine.  Because the space
    is complete, the result carries no determinant-selection error and --
    unlike SCI and SQD -- it is a smooth function of the geometry, which is
    what a finite-difference gradient check requires.

    Parameters
    ----------
    h1e, eri : ndarray
        Cluster one- and two-electron integrals (``eri`` in any PySCF
        symmetry; restored to 8-fold before the FCIDUMP is written).
    norb : int
    nelec : int or (int, int)
    cfg : dict
        The ``sbd:`` block of ``config.yaml``.
    workdir : str
        Scratch directory for this fragment's FCIDUMP, determinant lists and
        SBD output.
    ecore : float
        Core energy written into the FCIDUMP.  SBD reports ``E_elec + ecore``;
        the electronic part alone is returned, matching ``solve_cluster_fci``.
    need_rdm : bool
        Request ``--rdm 1`` so SBD emits the spin-summed 1-/2-RDMs.
    need_civec : bool
        Also dump and parse the CI vector.  Off by default: SBD writes it as
        text, which is tens of GB at full-CI dimensions, and only the
        CI-amplitude assembly routes ever read it.  With
        ``sbd.sbd_wf_format: bin`` (needs ``sbd_shuffle: 0``) the dump is
        ``matrixformwf.bin``, float64 amplitudes only, read back with the
        det files written here (:func:`sbd_wrapper.read_matrix_form_wf`).

    Returns
    -------
    (e_elec, dm1, dm2, civec)
        ``dm1``/``dm2`` are ``None`` unless ``need_rdm``; ``civec`` is ``None``
        unless ``need_civec``, and otherwise a dense ``(na, nb)`` array
        carrying ``._strs``.
    '''
    if cfg is None:
        raise ValueError(
            "cluster solver 'FCI_SBD' was requested but no 'sbd:' config "
            "block was supplied (SBD executable paths, proc_type, and the "
            "'sbd.slurm' / 'sbd.lsf' resources).")
    if isinstance(nelec, (int, numpy.integer)):
        nelecb = nelec // 2
        neleca = nelec - nelecb
    else:
        neleca, nelecb = nelec

    os.makedirs(workdir, exist_ok=True)

    # The complete space: every string of the right electron count.  These are
    # the same strings PySCF's direct_spin1 would enumerate, in the same order,
    # so the RDMs come back in PySCF's convention.
    strsa = cistring.make_strings(range(norb), neleca)
    strsb = (strsa if neleca == nelecb
             else cistring.make_strings(range(norb), nelecb))
    na, nb = len(strsa), len(strsb)
    ndet = na * nb

    fcidump_path = os.path.join(workdir, 'fci_dump.txt')
    tools.fcidump.from_integrals(
        fcidump_path, h1e, ao2mo.restore(8, numpy.asarray(eri), norb),
        norb, (neleca, nelecb), nuc=ecore, ms=abs(neleca - nelecb))

    sbd_wrapper.write_into_dets(workdir, sbd_wrapper.gen_dets(strsa, norb),
                                'Alpha')
    sbd_wrapper.write_into_dets(workdir, sbd_wrapper.gen_dets(strsb, norb),
                                'Beta')

    cmd = _build_sbd_command(
        cfg, fcidump_path,
        os.path.join(workdir, 'AlphaDets.txt'),
        os.path.join(workdir, 'BetaDets.txt'),
        rdm=1 if need_rdm else 0, dump_wf=bool(need_civec))

    t0 = time.time()
    log_path = _submit_sbd_and_wait(
        workdir, cmd, cfg, verbose=verbose,
        label='SBD full-CI (dim %d x %d = %d)' % (na, nb, ndet))
    wall = time.time() - t0

    e_tot = sbd_wrapper.extract_energy(log_path)
    if e_tot is None:
        raise RuntimeError("SBD did not report an energy; see %s" % log_path)
    e_elec = e_tot - ecore

    dm1 = dm2 = None
    if need_rdm:
        dm1, dm2 = sbd_wrapper.get_rdm1_and_rdm2(workdir)
        dm1 = numpy.asarray(dm1)
        dm2 = numpy.asarray(dm2)

    civec = None
    if need_civec:
        C = _matrixform_to_dense(workdir, strsa, strsb)
        nrm = numpy.linalg.norm(C)
        if nrm > 0:
            C = C / nrm
        civec = selected_ci._as_SCIvector(numpy.ascontiguousarray(C),
                                          (strsa, strsb))

    if verbose:
        verbose.info('  FCI-SBD: dim %d x %d = %d  E(elec) = %.12g  '
                     'wall = %.1f s', na, nb, ndet, e_elec, wall)
    else:
        print('[FCI_SBD] dim %d x %d = %d  E(elec) = %.12f  wall = %.1f s'
              % (na, nb, ndet, e_elec, wall), flush=True)

    # One job, one directory, and everything wanted from it is now in memory:
    # the energy from the log, the RDMs parsed, the CI vector densified.  The
    # wavefunction dump is kept at `aggressive` when it was requested, since
    # for this solver it is the returned `civec`'s only on-disk form and the
    # full-CI space makes it the one artifact that could not be regenerated
    # cheaply.  FCIDUMP is kept at every level (not in PRUNE_SAFE_FILES).
    prune_sbd_rdm_dir(workdir, scratch_pruning.resolve_prune_level(cfg),
                      verbose=verbose, prune_wf=not need_civec)
    return e_elec, dm1, dm2, civec


class ExternalEigSelectedCI(selected_ci.SelectedCI):
    '''Selected-CI solver whose diagonalization step is delegated to an
    external eigensolver (SBD, or the dense reference for testing).

    Set ``external_solver`` to a callable following the ``custom_eigensolver``
    contract, or call ``configure_sbd(...)`` to wire up the real SBD binary.
    Leave ``external_solver`` as ``None`` to reproduce stock PySCF Davidson SCI.
    '''

    # Callable(op, x0, precond, nroots, ndim, myci=..., **kwargs) -> (e, c).
    external_solver = None
    sbd_config = None
    sbd_workdir = None

    _keys = selected_ci.SelectedCI._keys | {
        'external_solver', 'sbd_config', 'sbd_workdir'}

    # ----- SBD wiring -----------------------------------------------------
    def configure_sbd(self, config_path=None, config=None, workdir='SCI_SBD_tmp'):
        '''Attach the SBD eigensolver and its configuration.

        Parameters
        ----------
        config_path : str
            Path to ``config.yaml`` (uses the eigensolver keys).
        config : dict
            Pre-loaded config dict (alternative to ``config_path``).
        workdir : str
            Root directory for per-cycle SBD scratch (dets, logs, wavefunction).
        '''
        if config is None:
            if config_path is None:
                raise ValueError("provide config_path or config")
            config = load_sbd_config(config_path)
        self.sbd_config = config
        self.sbd_workdir = os.path.abspath(workdir)
        self.external_solver = sbd_eigensolver
        return self

    # ----- capture context for the external solver ------------------------
    def make_hdiag(self, h1e, eri, ci_strs, norb, nelec, compress=False):
        # make_hdiag is called with the *current* ci_strs immediately before
        # every eig() call (selected_ci.py:405/427/458).  This is the reliable
        # place to capture the selected space -- self._strs is stale at eig entry
        # because enlarge_space does not update it.
        self._sbd_ci_strs = (numpy.asarray(ci_strs[0]),
                             numpy.asarray(ci_strs[1]))
        return selected_ci.make_hdiag(h1e, eri, ci_strs, norb, nelec, compress)

    def kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0, **kwargs):
        # Write the (constant) FCIDUMP once per kernel call and initialize the
        # per-cycle scratch bookkeeping, then run the stock float-space driver.
        if self.external_solver is sbd_eigensolver:
            self._sbd_setup(h1e, eri, norb, nelec, ecore)
        return selected_ci.kernel_float_space(
            self, h1e, eri, norb, nelec, ci0=ci0, ecore=ecore, **kwargs)

    def _sbd_setup(self, h1e, eri, norb, nelec, ecore):
        nelec_t = direct_spin1._unpack_nelec(nelec, self.spin)
        self._sbd_norb = norb
        self._sbd_nelec = nelec_t
        self._sbd_ecore = ecore
        self._sbd_iter = 0
        os.makedirs(self.sbd_workdir, exist_ok=True)
        # Drop any warm-start wavefunction left by a previous run/geometry step:
        # its determinant space (and even norb) may differ, and make_rdm12_sbd
        # must only ever load a save produced by THIS run's SCI loop.  The loop
        # re-creates these files from scratch each cycle.
        if _warm_start_enabled(self.sbd_config):
            for f in glob.glob(
                    os.path.join(self.sbd_workdir, _SCI_WF_BASENAME + '*')):
                try:
                    os.remove(f)
                except OSError:
                    pass
        self._sbd_fcidump = os.path.join(self.sbd_workdir, 'fci_dump.txt')
        # FCIDUMP carries the core energy; SBD then reports E_elec + ecore and we
        # subtract ecore back out in sbd_eigensolver.
        tools.fcidump.from_integrals(
            self._sbd_fcidump, h1e, ao2mo.restore(8, numpy.asarray(eri), norb),
            norb, nelec_t, nuc=ecore, ms=abs(nelec_t[0] - nelec_t[1]))

    # ----- SBD-direct RDMs (skip PySCF's single-node make_rdm2) -----------
    def make_rdm12_sbd(self, civec, norb, nelec):
        '''Build the spin-summed 1- and 2-RDM for the converged selected space
        by running ONE additional SBD job with ``--rdm 1``, instead of PySCF's
        single-threaded ``selected_ci.make_rdm2``.

        The 2-RDM build in ``selected_ci`` runs on the driver node only and
        materializes the ``norb**4`` tensor plus link tables there; for the
        large clusters ``SCI_SBD`` targets that becomes a CPU/memory bottleneck.
        SBD is the distributed MPI eigensolver already provisioned for this
        cluster, so we let it emit the RDMs directly.

        Reuses the FCIDUMP written in :meth:`_sbd_setup` and the determinant
        space carried by the converged ``civec`` (``civec._strs``).  The SBD
        RDM files are parsed by ``sbd_wrapper.get_rdm1_and_rdm2`` -- the *same*
        parser (and hence the same spin-summed, chemist-notation PySCF
        convention) the SQD solver already uses in production -- so the returned
        ``(dm1, dm2)`` match ``selected_ci.make_rdm12`` up to the eigensolver's
        determinant-selection noise.

        Returns
        -------
        (dm1, dm2) : ndarray(norb, norb), ndarray(norb, norb, norb, norb)
        '''
        if self.sbd_config is None or not getattr(self, '_sbd_fcidump', None):
            raise RuntimeError(
                "make_rdm12_sbd needs a configured SBD run; call kernel() first.")
        ci_strs = getattr(civec, '_strs', None)
        if ci_strs is None:
            raise ValueError(
                "make_rdm12_sbd needs a selected-CI vector carrying ._strs "
                "(the converged determinant space).")
        strsa = numpy.asarray(ci_strs[0])
        strsb = numpy.asarray(ci_strs[1])

        workdir = os.path.join(self.sbd_workdir, 'rdm')
        os.makedirs(workdir, exist_ok=True)
        # Diagonalize in EXACTLY the converged space (carryover stays disabled
        # in _build_sbd_command), so the RDM is for the same wavefunction PySCF
        # would have built from civec.
        sbd_wrapper.write_into_dets(
            workdir, sbd_wrapper.gen_dets(strsa, norb), 'Alpha')
        sbd_wrapper.write_into_dets(
            workdir, sbd_wrapper.gen_dets(strsb, norb), 'Beta')

        # Warm start: seed Davidson with the converged SCI wavefunction the loop
        # saved via --savename, so the residual is already below tolerance and
        # SBD proceeds almost immediately to RDM construction (davidson.h breaks
        # on norm_R < eps).  LoadWavefunction matches by bitstring and only sets
        # the initial guess, so the converged RDM is unchanged -- just reached
        # without repeating the Davidson iterations.  Guard on the rank-0 save
        # file actually being present (SBD appends a 6-digit per-rank tag).
        loadname = None
        if _warm_start_enabled(self.sbd_config):
            prefix = os.path.join(self.sbd_workdir, _SCI_WF_BASENAME)
            if os.path.exists(prefix + '000000'):
                loadname = prefix

        # dump_wf=False: this job is asked for RDMs and nothing reads its CI
        # vector -- `_matrixform_to_dense` is only ever called on a cycle
        # directory or on `fci_sbd_solve`'s own workdir, never on `rdm/`.  The
        # flag was being passed by default, so every fragment wrote a
        # wavefunction dump nobody opened: 7.1 MB per cluster per geometry
        # step on an acetone-sized cluster, and it scales with the converged
        # space.  Not writing it is better than pruning it afterwards, and
        # `dump_wf=False` is the same already-exercised path FCI_SBD takes
        # whenever `need_civec` is false.
        cmd = _build_sbd_command(
            self.sbd_config, self._sbd_fcidump,
            os.path.join(workdir, 'AlphaDets.txt'),
            os.path.join(workdir, 'BetaDets.txt'), rdm=1, loadname=loadname,
            dump_wf=False)
        _submit_sbd_and_wait(
            workdir, cmd, self.sbd_config,
            label='SBD RDM%s (dim %d x %d)'
                  % (' [warm start]' if loadname else '', len(strsa), len(strsb)))

        dm1, dm2 = sbd_wrapper.get_rdm1_and_rdm2(workdir)
        # The RDMs are in memory now and this is the fragment's last SBD job,
        # so nothing in this directory will be read again.  (`prune_wf` is
        # left on, but the dump is no longer requested above, so it is a
        # no-op here except on scratch left by an older run.)
        prune_sbd_rdm_dir(
            workdir, scratch_pruning.resolve_prune_level(self.sbd_config))
        return numpy.asarray(dm1), numpy.asarray(dm2)

    # ----- the diagonalization seam --------------------------------------
    def eig(self, op, x0=None, precond=None, **kwargs):
        # Stock behavior when no external solver is configured.
        if self.external_solver is None:
            return direct_spin1.FCISolver.eig(self, op, x0, precond, **kwargs)

        # Mirror direct_spin1.eig's matrix-in shortcut.
        if isinstance(op, numpy.ndarray):
            self.converged = True
            import scipy.linalg
            return scipy.linalg.eigh(op)

        nroots = kwargs.pop('nroots', 1)
        ndim = x0[0].size
        e, c = self.external_solver(op, x0, precond, nroots=nroots, ndim=ndim,
                                    myci=self, **kwargs)
        # The external solver owns convergence; assume converged on return.
        self.converged = True

        if nroots == 1:
            return e[0], c[0]
        return e, c


SBDSelectedCI = ExternalEigSelectedCI  # alias for the SBD use case
