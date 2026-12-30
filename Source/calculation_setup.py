#!/usr/bin/env python
"""
calculation_setup.py -- interactive generator for a FOCUSED config.yaml
=======================================================================

``config.yaml`` for this workflow has grown many options spanning several run
types (fragmented EWF, unfragmented limits, multi-solver, the external SBD
eigensolver on CPU/GPU).  Most are irrelevant to any single run.

This script asks a handful of questions and writes a config.yaml that contains
ONLY the blocks relevant to the requested calculation, with every other option
populated from sensible defaults.  The result is a short, readable template --
you still have to fill in the run-specific values it marks with ``<-- UPDATE``
(geometry, basis, resources).

HPC site definitions
--------------------
The scheduler/environment specifics of a cluster (SBD executables, MPI
launchers, whether it uses ``--account`` / ``--time`` / ``--partition``, per-job-type
partitions and time limits -- or, for an LSF cluster, queues, ``-W`` limits and
memory conventions -- and the CPU/GPU module + PATH setup) live in a
``<name>_HPC_settings.yaml`` file (see :mod:`hpc_settings`).  An LSF site gives
``job_scheduler: lsf`` and ``lsf:`` blocks in the generated config.yaml.  This script
discovers those files in the working directory and asks which cluster to target;
generate one first with ``Utilities/hpc_settings_setup.py`` if none exist.

Run:
    python calculation_setup.py
"""

import os
import sys

import hpc_settings

# --- Geometry-optimizer backends -------------------------------------------
# Menu label -> config token written as ``geomopt.optimizer``.  GeomeTRIC and
# Sella drive Cartesian/internal optimisation; Berny is PyBerny.
OPTIMIZER_TOKENS = {
    "GeomeTRIC": "geometric",
    "Sella": "sella",
    "Berny": "berny",
}

# --- Shipped HPC site definitions ------------------------------------------
# The example CCF/MSU site definitions live in Examples/HPC_Settings/, not next
# to this script, so resolve them relative to the repository root (one level up
# from Source/).  Used only as a fallback when the working directory holds no
# settings file of its own -- see :func:`select_hpc_settings`.
SHIPPED_HPC_SETTINGS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "Examples", "HPC_Settings")


def _warn_shipped_fallback(found):
    """Tell the user we are about to configure their run from someone else's
    cluster definition, because they did not supply one of their own.

    Worth being loud about: the presets carry CCF/MSU executable paths,
    partitions, accounts and module loads, so a config generated from them will
    look complete yet fail on submission at a different site.
    """
    labels = ", ".join(lbl for lbl, _ in found)
    print("\nWARNING: no '*_HPC_settings.yaml' found in the current directory "
          f"({os.getcwd()}).\n"
          f"         Falling back to the example presets shipped in\n"
          f"         {SHIPPED_HPC_SETTINGS_DIR}  ({labels}).\n"
          "         These describe other clusters -- their SBD executable "
          "paths, MPI\n"
          "         launchers, partitions, accounts and module loads will "
          "almost certainly\n"
          "         not match your site, so review every '<-- UPDATE' line "
          "in the\n"
          "         generated config.yaml before submitting.\n"
          "         To define your own cluster instead:\n"
          "             ewf-hpc-setup                            "
          "(installed package)\n"
          "             python Utilities/hpc_settings_setup.py   "
          "(from a checkout)\n"
          "         or copy one of the presets above here and edit it.",
          file=sys.stderr)


def select_hpc_settings(question="Which HPC settings to use?"):
    """Discover ``*_HPC_settings.yaml`` in the CWD and return a loaded settings
    dict, prompting when more than one is found.

    When the working directory has none, fall back to the shipped CCF/MSU
    presets in ``Examples/HPC_Settings/`` so the script still works out of the
    box -- but warn first, since those describe other people's clusters.  Exits
    with a helpful message when no settings exist anywhere.
    """
    # Prefer settings files in the working directory; only if there are none
    # fall back to the CCF/MSU presets shipped under Examples/HPC_Settings/.
    # This keeps a user's own definitions un-cluttered while still working out
    # of the box.
    found = hpc_settings.discover([os.getcwd()])
    if not found:
        found = hpc_settings.discover([SHIPPED_HPC_SETTINGS_DIR])
        if found:
            _warn_shipped_fallback(found)
    if not found:
        # Both forms are named because neither is always available: an
        # installed package has no Utilities/ path on disk, and a bare
        # checkout has no console scripts.
        print("\nERROR: no '*_HPC_settings.yaml' file found in the current "
              "directory.\nGenerate one first with:\n"
              "   ewf-hpc-setup                            "
              "(installed package)\n"
              "   python Utilities/hpc_settings_setup.py   "
              "(from a checkout)\n"
              "(or copy an existing <name>_HPC_settings.yaml here).",
              file=sys.stderr)
        sys.exit(1)
    if len(found) == 1:
        label, path = found[0]
        print(f"\nUsing HPC settings: {label}  ({os.path.basename(path)})")
    else:
        labels = [lbl for lbl, _ in found]
        chosen = ask_choice(question, labels)
        path = dict(found)[chosen]
    return hpc_settings.load(path)


def confirm_install_mode(H, number="2b"):
    """Show the site's install layout and allow a per-run override.

    Whether a run folder uses the installed package or flat ``Source/*.py``
    copies is a property of THAT FOLDER, while ``*_HPC_settings.yaml`` describes
    a cluster -- and the same cluster hosts both.  So the settings file supplies
    the default and this confirms it, rather than the run silently inheriting a
    site-wide verdict.

    Returns a settings dict (a copy when the answer changes anything); the
    caller passes it to :func:`build_config`, whose ``slurm.python_executable``
    must agree with however the submit script invokes the driver.
    """
    mode = hpc_settings.install_mode(H)
    prefix = hpc_settings.env_prefix(H)
    py = hpc_settings.python_executable(H)
    print(f"\n   HPC '{H.get('name', '')}' is configured for:")
    if mode == "package":
        if prefix:
            print(f"     installed package  ->  {hpc_settings.console_script(H)}")
            print(f"     sub-job interpreter -> {py}")
        else:
            print("     installed package  ->  ewf-geom-opt  (no environment"
                  " pinned, so it")
            print("                            must be active when the job"
                  " runs)")
    else:
        print("     flat source files  ->  python EWF-CI_Geom_Opt_HPC.py"
              "  (needs Source/*.py")
        print("                            copied into this run folder)")
        print(f"     sub-job interpreter -> {py}")
    if ask_yesno(f"{number}) Use that for this run folder?"):
        return H

    out = dict(H)
    if mode == "package":
        out["install"] = {"mode": "source", "env_prefix": ""}
        out["python_executable"] = ask_text(
            "   Python interpreter for the sub-jobs?  (absolute path if the "
            "compute nodes do not inherit your env)",
            py if os.path.isabs(py) else "python")
        print("   -> this run uses flat source files: remember to copy "
              "Source/*.py here.")
        return out
    # source -> package: the prefix is what makes the switch complete, since it
    # pins the console script AND the interpreter in one answer.
    new_prefix = ask_text(
        "   Environment prefix that holds ewf-geom-opt?  (the directory whose "
        "bin/ has\n   the 'ewf-geom-opt' command; blank = activate it by hand "
        "in the submit script)", "").strip()
    if len(new_prefix) > 1:
        new_prefix = new_prefix.rstrip("/")
    out["install"] = {"mode": "package", "env_prefix": new_prefix}
    if new_prefix:
        out["python_executable"] = os.path.join(new_prefix, "bin", "python")
        console = os.path.join(new_prefix, "bin", "ewf-geom-opt")
        if os.path.isdir(new_prefix) and not os.path.exists(console):
            print(f"   WARNING: {new_prefix} has no bin/ewf-geom-opt -- check "
                  "the prefix.")
    else:
        out["python_executable"] = "python"
    print("   -> this run uses the installed package: no Source/*.py needed "
          "in this folder.")
    return out


def select_gpu_type(H, question="GPU model?"):
    """Return the GPU-model name to use for a GPU run: the sole model if the
    site defines one, otherwise ask.  Returns None if the site defines none."""
    names = hpc_settings.gpu_type_names(H)
    if not names:
        return None
    if len(names) == 1:
        return names[0]
    return ask_choice(question, names)


# ---------------------------------------------------------------------------
# Interactive prompts
# ---------------------------------------------------------------------------
def ask_choice(prompt, choices):
    """Ask until the user picks one of ``choices`` (case-insensitive; a 1-based
    number is also accepted).  Returns the canonical choice string."""
    canon = {c.lower(): c for c in choices}
    menu = "   ".join(f"[{i + 1}] {c}" for i, c in enumerate(choices))
    while True:
        ans = input(f"\n{prompt}\n   {menu}\n> ").strip()
        if ans.isdigit() and 1 <= int(ans) <= len(choices):
            return choices[int(ans) - 1]
        if ans.lower() in canon:
            return canon[ans.lower()]
        print(f"   Please answer one of: {', '.join(choices)} (or its number).")


def ask_yesno(prompt):
    while True:
        ans = input(f"\n{prompt} [y/n]\n> ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("   Please answer yes or no.")


def ask_text(prompt, default):
    """Free-form text answer; an empty reply keeps ``default``."""
    ans = input(f"\n{prompt}\n   [press Enter for default: {default}]\n> ").strip()
    return ans or default


# ---------------------------------------------------------------------------
# Config rendering helpers
# ---------------------------------------------------------------------------
def _emit_sbd_exe_paths(a, H, gpu, gpu_type):
    """Emit the SBD executable paths + MPI launcher from the HPC settings.

    The GPU executable comes from the selected GPU model (``gpu_type``); the
    CPU executable and the (proc-appropriate) launcher come from the site."""
    a(f"  sbd_exe_path_cpu: '{hpc_settings.sbd_exe(H, gpu=False)}'")
    a(f"  sbd_exe_path_gpu: '{hpc_settings.sbd_exe(H, gpu=True, gpu_type=gpu_type)}'")
    a(f"  mpi_launcher: '{hpc_settings.mpi_launcher(H, gpu)}'   "
      "# absolute path (PATH-independent)")
    flavor = hpc_settings.mpi_flavor(H)
    if flavor:
        a(f"  mpi_flavor: {flavor}"
          f"{' ' * max(1, 9 - len(flavor))}"
          "# how mpirun passes env vars: openmpi (-x) | mpich (-env)")
    else:
        # Without mpi_flavor the CPU command uses OpenMPI's '-x VAR=val', which
        # an MPICH/hydra mpirun rejects ("unrecognized argument x").
        a("  mpi_flavor: mpich      # <-- UPDATE: set 'mpich' if mpi_launcher is "
          "MPICH/hydra (env via -env); default openmpi (-x)")

def _emit_gpu_type(a, H, gpu_type):
    """Emit ``gpu_type`` only when the selected GPU model needs a
    --gpus-per-node type qualifier (e.g. 'a100' -> --gpus-per-node=a100:<n>)."""
    if hpc_settings.is_lsf(H):
        return      # LSF: the GPU model goes into the bsub block (gmodel)
    qual = hpc_settings.gpus_per_node_type(H, gpu_type)
    if qual:
        a(f"  gpu_type: {qual}"
          f"{' ' * max(1, 9 - len(str(qual)))}"
          f"# GPU model -> --gpus-per-node={qual}:<n>")


def _emit_slurm_preamble(a, H, gpu):
    """Emit the per-SBD-sub-job env preamble (module load + PATH exports) for
    the chosen processor, or a commented placeholder when the site defines none."""
    lines = hpc_settings.env_preamble(H, gpu)
    if lines:
        a("    preamble: |               # <-- UPDATE if your environment changes")
        for ln in lines:
            a(f"      {ln}")
    else:
        a("    # preamble: |             # <-- add module load / PATH exports if needed")


def _emit_sub_job_block(a, L, H, gpu, gpu_type, what, slurm_comment):
    """Emit the scheduler block of the SBD sub-jobs (``sbd.slurm`` /
    ``sqd.slurm`` or, for an LSF site, ``sbd.lsf`` / ``sqd.lsf``).
    ``slurm_comment`` holds the comment lines above the Slurm block."""
    if hpc_settings.is_lsf(H):
        a(f"  # LSF for each {what}: bsub options without the dash.  The code")
        a("  # adds -n (ranks x threads), span[ptile], -gpu num=..:mode=shared:")
        a("  # j_exclusive=yes and the excluded hosts; GPU jobs check the node's")
        a("  # GPUs before mpirun.")
        a("  lsf:")
        a("    poll_interval: 15")
        a("    max_node_retries: 5       # resubmit elsewhere if mpirun is missing or no GPU is usable")
        _emit_slurm_preamble(a, H, gpu)
        a("    # exclude: [host1, host2]   # hosts to skip")
        a("    bsub:")
        L.extend(hpc_settings.bsub_lines(
            H, 6, "gpu" if gpu else "parent", "sbd",
            gpu_type=gpu_type if gpu else None, sub_job=True))
        return
    for ln in slurm_comment:
        a(ln)
    a("  slurm:")
    a("    poll_interval: 15")
    a("    max_node_retries: 5       # resubmit on another node if mpirun is missing")
    _emit_slurm_preamble(a, H, gpu)
    a("    sbatch:")
    mem = "500G" if gpu else "1T"   # <-- UPDATE to your node size
    L.extend(hpc_settings.sbatch_lines(
        H, 6, "gpu" if gpu else "parent", "sbd", ntasks=None, mem=mem))
    if gpu:
        a("      extra:")
        a("        exclude: m003   # skip nodes that fail mpirun")
    else:
        a("      # extra:")
        a("      #   exclude: node01,node02   # skip nodes that fail mpirun")


def _factor_comm_sizes(nranks):
    """Split ``nranks`` into (adet, bdet, task) whose product EQUALS nranks.

    The ``mem:separate`` GPU build segfaults on SBD's own default split, so a
    GPU run must always be given one explicitly, and SBD derives
    ``h_comm_size = nranks / (adet*bdet*task)`` -- so the product has to divide
    nranks, and we want it to equal nranks (h_comm_size == 1), which is the
    combination the December 2026 build was verified with (see
    ``Documentation/INSTALL_SBD.md``: 8 ranks as 2/2/2 or 4/2/1).

    The split is built from nranks' own factors rather than hardcoded, so it
    stays correct when ``cpus_per_gpu`` or ``gpus_per_batch`` change: the CCF
    preset ships ``cpus_per_gpu: 8`` today but advanced mode takes it from the
    site settings, where it has been 16.  Balanced factors first (2/2/2 for 8,
    4/2/2 for 16), which matches the verified rows most closely.
    """
    n = max(1, int(nranks))
    best = (1, 1, n)
    for adet in range(1, n + 1):
        if n % adet:
            continue
        rest = n // adet
        for bdet in range(1, rest + 1):
            if rest % bdet:
                continue
            task = rest // bdet
            # Prefer the most balanced triple: minimise the largest factor,
            # then the spread.
            cand = (adet, bdet, task)
            if (max(cand), max(cand) - min(cand)) < (max(best), max(best) - min(best)):
                best = cand
    return best


def _emit_sbd_exec_options(a, advanced, gpu, sqd, nranks=None):
    """Emit the SBD execution / memory-management options (sbd_block, iteration,
    tolerance and -- only in advanced mode -- the GPU VRAM/determinant caps and
    the wavefunction-partition comm sizes).

    These are exactly the options gated by the interactive "advanced SBD memory
    management" question.  ``advanced=False`` reproduces the pre-guardrail,
    stable behaviour of commit 0000c598 (sbd_block 20, the basic iteration
    count, NO determinant-cache or GPU comm-size keys, comm sizes only on CPU).
    ``advanced=True`` emits the experimental GPU RAM/VRAM guardrails (tuned
    sbd_block, det-cache VRAM caps, and the auto/static comm-size split).  The
    ``sbd_advanced_memory`` flag records the choice so the runtime command
    builders (external_sci / sqd_solver) select the matching code path.
    ``sqd`` picks the SQD vs SCI_SBD block/iteration/tolerance values.
    """
    a(f"  sbd_advanced_memory: {'true' if advanced else 'false'}   "
      "# EXPERIMENTAL when true: GPU RAM/VRAM guardrails (det-cache caps, "
      "comm-size split, tuned block). false = stable defaults (commit 0000c598)")
    if not advanced:
        # One setting for BOTH solvers, matching the configuration the
        # published SQD production runs used and that the matched-resource
        # campaign validated across all nine representative fragments
        # (norb 14-33, subspaces to 6.6e7 determinants).
        a("  sbd_block: 8            # Davidson subspace size; ~(2*block+1) "
          "state-vectors per GPU")
        a("  sbd_dav_iteration: 30   # outer restarts; the validated set never "
          "needed more than 3")
        a("  sbd_tolerance: 1.e-5    # same for SQD and SCI_SBD -- measured to "
          "change neither the")
        a("  #                         selected determinants nor the energy "
          "vs 1.e-8 (see below).")
        a("  #                         Keep this exact '1.e-5' notation.")
        if not gpu:
            a("  sbd_adet_comm_size: 2   # 'comm_size' options apply to CPU runs only")
            a("  sbd_bdet_comm_size: 2")
            a("  sbd_task_comm_size: 2")
        else:
            # GPU: the product must EQUAL the rank count, because SBD's own
            # default split (h_comm_size > 1) segfaults in the mem:separate
            # build.  Derived from gpus_per_batch * cpus_per_gpu as emitted
            # just above, NOT hardcoded -- a fixed 2/2/2 is only right while
            # that product is 8.
            adet, bdet, task = _factor_comm_sizes(nranks or 8)
            a(f"  sbd_adet_comm_size: {adet}     # adet*bdet*task == "
              f"gpus_per_batch*cpus_per_gpu = {adet * bdet * task}")
            a(f"  sbd_bdet_comm_size: {bdet}")
            a(f"  sbd_task_comm_size: {task}")
        return
    # --- advanced (experimental) GPU RAM/VRAM guardrails ---
    # Advanced mode keeps its larger GPU allocation, which is what it exists
    # for, but takes the same convergence criterion as basic mode so the
    # tolerance is one value everywhere.
    a(f"  sbd_block: {8 if sqd else 10}"
      "           # Davidson subspace size (~2*block state-vectors per GPU)")
    a("  sbd_dav_iteration: 30   # outer restarts; the validated set never "
      "needed more than 3")
    a("  sbd_tolerance: 1.e-5    # same for SQD and SCI_SBD; keep this exact "
      "'1.e-5' notation")
    if gpu:
        a("  # GPU determinant-cache RAM control (SBD_THRUST only; ignored by the")
        a("  # CPU build). use_precalculated_dets 0 recomputes each Slater determinant")
        a("  # on the fly instead of caching the whole bra-block table (the single")
        a("  # largest GPU allocation); max_memory_gb_dets caps the scratch that")
        a("  # replaces it. Accuracy-neutral (memory vs. recompute trade-off).")
        a("  sbd_use_precalculated_dets: 0   # 0 = recompute dets on the fly (low GPU RAM); 1 = cache table (faster, high RAM)")
        a("  # PER-RANK cap on GPU *VRAM* (GiB) for the det scratch -- NOT host RAM,")
        a("  # NOT the whole run. Each GPU is shared by cpus_per_gpu ranks, so det")
        a("  # memory on one card is ~cpus_per_gpu * this value and must coexist with")
        a("  # the Davidson vectors, integrals, RDM buffers, and CUDA contexts in the")
        a("  # same VRAM. Rule of thumb ~(usable_VRAM_per_GPU / cpus_per_gpu) / 2 (e.g.")
        a("  # A100-40GB, cpus_per_gpu=16 -> ~1). Never set this to the host mem. <=0 = off.")
        a("  sbd_max_memory_gb_dets: 1       # per-rank GPU VRAM (GiB); used only when sbd_use_precalculated_dets = 0")
    if not gpu:
        a("  sbd_adet_comm_size: 2   # split alpha-dets across ranks")
        a("  sbd_bdet_comm_size: 2   # split beta-dets across ranks")
        a("  sbd_task_comm_size: 2   # split H columns across ranks")
    else:
        cpg = 16
        a("  # Wavefunction partition across ranks -- VERIFIED to work on GPU: each")
        a("  # rank stores W ~ (n_alpha/adet)*(n_beta/bdet), so raising these splits")
        a("  # the Davidson vectors (the dominant GPU allocation for large subspaces)")
        a("  # across GPUs -- the main guardrail against SBD OOM. Constraints:")
        a("  # adet*bdet*task must divide nranks (= gpus_per_batch*cpus_per_gpu) and")
        a("  # each factor <= its determinant count.")
        a("  # sbd_auto_comm_size picks the split from the alpha-string count (lines")
        a("  # in the AlphaDets file) via sbd_comm_size_tiers: the highest tier whose")
        a("  # min_alpha_strings <= n_alpha wins; small clusters run un-split, large")
        a("  # ones distribute across GPUs. An invalid tier for a cluster (factor >")
        a("  # its det count, or product does not divide nranks) falls back to no split.")
        a("  # No split replicates W on all cpus_per_gpu ranks/GPU, so it OOMs above")
        a("  # ~2500-3000 alpha strings on 40 GB cards; full distribution holds ~W/")
        a("  # gpus_per_batch per GPU. Add GPUs for even larger subspaces.")
        a("  sbd_auto_comm_size: true")
        a("  sbd_comm_size_tiers:      # [min_alpha_strings, adet, bdet, task]")
        a("    - [0,    1, 1,  1]      # small subspace: no split (fits replicated)")
        a(f"    - [2500, 4, {cpg}, 1]      # large subspace: full distribution across GPUs")
        a("  # Static fallback (used only when sbd_auto_comm_size is false):")
        a("  sbd_adet_comm_size: 1")
        a("  sbd_bdet_comm_size: 1")
        a("  sbd_task_comm_size: 1")


def build_config(hpc, run_mode, multi, external, proc, geometry="geometry.txt",
                 optimizer="sella", advanced_sbd=False,
                 run_task="geomopt", hf_gpu=False, hf_density_fit=False,
                 gpu_type=None, fcidump=None):
    """Assemble the focused config.yaml text for the chosen options.

    ``hpc`` is a loaded HPC-settings dict (see :mod:`hpc_settings`) describing
    the target cluster -- SBD executables, MPI launchers, whether it uses
    account/time/partition, per-job-type partitions and time limits, and the
    CPU/GPU environment.  All Slurm placement and environment lines are rendered
    from it via the ``hpc_settings`` helpers.

    ``run_task`` selects what the driver produces at the input geometry:
    ``'geomopt'`` (optimise), ``'gradient'`` (single-point E + gradient),
    ``'energy'`` (single-point E only), or ``'circuits'`` (LUCJ quantum-circuit
    size analysis for the SQD fragments -- no solve).  For ``'circuits'`` a
    minimal ``sqd:`` block with just the LUCJ / IBM-backend knobs is emitted
    and no ``sbd:`` block / processor choice is needed.

    ``fcidump`` names an existing FCIDUMP file and selects ``run_mode:
    fcidump``: the whole Hamiltonian is read from it, so the emitted config
    carries ``calculation.fcidump_file`` and NO geometry / basis / charge /
    spin / symmetry keys and no ``hf:`` block -- none of them have a meaning
    when no molecule is built and no SCF runs.  That mode is energy-only (a
    FCIDUMP has no nuclei, so no gradient exists), which the driver enforces.

    ``external`` is one of ``'NONE'`` (no external eigensolver -- pure
    FCI/SCI), ``'SCI_SBD'`` (PySCF SCI growth + external SBD eigensolver),
    ``'FCI_SBD'`` (the COMPLETE determinant space, diagonalized by SBD: no
    determinant selection, so no selection error and no step-to-step
    reselection -- use it when the energy must be a smooth function of the
    geometry, e.g. for finite-difference gradient checks), or
    ``'SQD'`` (sample-based quantum diagonalization built on top of SBD).
    ``'SCI_SBD'``, ``'FCI_SBD'`` and ``'SQD'`` all emit an SBD-style sub-job block
    (``sbd:`` or ``sqd:`` respectively) sharing the same processor / GPU /
    Slurm machinery.

    ``optimizer`` ('geometric' / 'berny' / 'sella') selects the geometry-
    optimisation backend; only that backend's options block is emitted.

    ``hf_gpu`` / ``hf_density_fit`` populate the ``hf:`` block: run the initial
    SCF on GPU (gpu4pyscf) and/or density-fit it.  A density-fitted mean field
    propagates into Vayesta's MP2 bath automatically.
    """
    H = hpc                                    # loaded HPC-settings dict
    circuits = (run_task == "circuits")
    is_ewf = (run_mode == "ewf")
    from_fcidump = (run_mode == "fcidump")
    gpu = (proc == "GPU")
    # Circuit-size analysis never runs SBD, so suppress the sbd:/proc machinery
    # even though 'circuits' rides on the SQD (LUCJ) sampling code.
    sbd = (external in ("SCI_SBD", "FCI_SBD")) and not circuits
    sqd = (external == "SQD")

    # --- solver selection from the answers ---------------------------------
    # t1_diagnostic defaults to CCSD: the diagnostic is DEFINED on CCSD t1
    # amplitudes, and reaching them from a CI vector (T1 = c1/c0) degrades
    # exactly where the diagnostic matters -- when the reference weight |c0|
    # is small, i.e. when the cluster is multireference.  CCSD is also cheap
    # enough at these cluster sizes to run on every fragment.
    t1diag = (run_task == "t1_diagnostic")
    plain_solver = "CCSD" if t1diag else "SCI"  # non-SBD default
    if sbd:
        external_solver = external          # SCI_SBD or FCI_SBD
    elif sqd:
        external_solver = "SQD"
    else:
        external_solver = plain_solver
    if multi:
        high_solver = "FCI"
        approx_solver = external_solver        # SCI / SCI_SBD / FCI_SBD / SQD
        single_solver = plain_solver           # ewf.solver (ignored in multi)
    else:
        single_solver = external_solver

    L = []
    a = L.append
    lsf = hpc_settings.is_lsf(H)
    sched_word = "LSF" if lsf else "Slurm"
    gpu_req = "-gpu num=<n>" if lsf else "--gpus-per-node"

    # --- header -------------------------------------------------------------
    a("# ===========================================================================")
    a("# config.yaml generated by calculation_setup.py")
    a(f"#   HPC settings       : {H.get('name', '')}")
    a(f"#   run_task           : {run_task}")
    a(f"#   run_mode           : {run_mode}")
    if from_fcidump:
        a(f"#   Hamiltonian        : read from {fcidump} (no geometry, no SCF)")
    else:
        a(f"#   HF acceleration    : gpu={'yes' if hf_gpu else 'no'}, "
          f"density_fit={'yes' if hf_density_fit else 'no'}")
    if is_ewf:
        a(f"#   multi-solver       : {'yes' if multi else 'no'}")
    if circuits:
        a("#   external eigsolver : none (LUCJ circuit-size analysis only, no solve)")
    elif sbd:
        a(f"#   external eigsolver : SCI-SBD ({proc})")
    elif sqd:
        a(f"#   external eigsolver : SQD ({proc})")
    else:
        a("#   external eigsolver : none")
    a("#")
    a("# FOCUSED template -- only the options relevant to this run type are shown;")
    a("# everything else uses the driver defaults.  Review and UPDATE every line")
    if from_fcidump:
        a("# marked '<-- UPDATE' (the FCIDUMP path, account/partition, resources)")
    else:
        a("# marked '<-- UPDATE' (geometry, basis, paths, account/partition, resources)")
    a("# before submitting.")
    a("# ===========================================================================")
    a("")
    if hpc_settings.is_lsf(H):
        a("# Job scheduler (from the HPC settings): the job blocks below are 'lsf:'")
        a("# blocks of bsub options without the dash.")
        a("job_scheduler: lsf")
        a("")

    # --- ewf block ----------------------------------------------------------
    a("ewf:")
    if is_ewf:
        a("  bath_threshold: 1.0e-5      # bath truncation threshold")
        a(f"  solver: {single_solver}"
          f"{' ' * max(1, 16 - len(single_solver))}# single-solver value"
          f" (ignored when multi_solver.enabled is true)")
        # Only meaningful for a SCI / SCI_SBD solver; SQD draws its subspace
        # from quantum samples, so omit the line entirely for SQD runs (in
        # multi-solver mode the high-accuracy solver is FCI, which also ignores
        # it, so no fragment uses the cutoff when the approximate solver is SQD).
        if not sqd:
            a("  sci_select_cutoff: 1.0e-3   # SCI / SCI_SBD determinant-selection cutoff")
        if multi:
            a("  multi_solver:")
            a("    enabled: true")
            a("    norb_threshold: 13        # clusters with norb < this -> high_accuracy_solver")
            a(f"    high_accuracy_solver: {high_solver}")
            a(f"    approximate_solver: {approx_solver}")
        if run_task in ("energy", "t1_diagnostic"):
            a("  # ENERGY-ONLY fast path: sums the per-fragment energy directly")
            a("  # (cluster cumulant x cluster ERIs) instead of assembling the")
            a("  # global density, so the nmo^4 tensors are never formed.  Same")
            a("  # energy as 'democratic', but O(nfrag*norb^4) instead of")
            a("  # O(nmo^4) -- the only practical route for large (100+")
            a("  # fragment) single points.  It yields no density, so it cannot")
            a("  # be used for gradient / geomopt runs.")
            a("  assembly: cluster_energy    # energy-only"
              " (rdm_t_lambda / rdm_t / ci / projected_lambda / democratic)")
        else:
            a("  assembly: rdm_t_lambda      # density-assembly route"
              " (rdm_t_lambda / rdm_t / ci / projected_lambda / democratic)")
            a("  # Convergence of the global Λ (Z-vector) solve of the")
            a("  # 'rdm_t_lambda' route.  Commented out -> PySCF defaults")
            a("  # (conv_tol_normt = 1.0e-5, max_cycle = 50).  A loosely")
            a("  # converged Λ feeds the relaxed density, the energy and the")
            a("  # gradient alike.  Ignored by every other assembly route.")
            a("  # lambda_conv_tol_normt: 1.0e-9")
            a("  # lambda_max_cycle: 200")
    else:
        a(f"  solver: {single_solver}"
          f"{' ' * max(1, 16 - len(single_solver))}# full-system solver: FCI / SCI / SCI_SBD / FCI_SBD / SQD")
        # Omit for SQD (uses quantum samples, not a determinant cutoff).
        if not sqd:
            a("  sci_select_cutoff: 1.0e-3   # used by SCI / SCI_SBD (ignored by FCI)")
        if from_fcidump and sqd:
            a("  # NOTE: what is validated from a FCIDUMP depends on sqd.engine.")
            a("  # legacy is exercised end to end from this input -- the shipped")
            a("  # Examples/Unfragmented_SQD_from_FCIDUMP_* run the recovery loop")
            a("  # and the ext-SQD SBD job on ethane/sto-3g and land within")
            a("  # ~1.6e-04 Ha of the exact FCI energy in reference_energies.json.")
            a("  # upstream (the default this generator writes below) has not yet")
            a("  # been run from a FCIDUMP: the engine is well exercised from the")
            a("  # fragmented path, but this entry point is new, so cross-check the")
            a("  # total against that FCI reference or against engine: legacy.")
    a("")

    # --- calculation block --------------------------------------------------
    a("calculation:")
    if from_fcidump:
        a(f"  run_task: {run_task}"
          f"{' ' * max(1, 16 - len(run_task))}"
          "# energy only -- a FCIDUMP has no nuclei, so no gradient exists "
          "and geomopt/gradient are refused")
    else:
        a(f"  run_task: {run_task}"
          f"{' ' * max(1, 16 - len(run_task))}"
          "# geomopt | gradient (single-point E+grad) | energy (E only) | "
          "t1_diagnostic (E + per-cluster multireference metrics) | "
          "circuits (LUCJ circuit-size analysis, no solve)")
    a(f"  run_mode: {run_mode}")
    if from_fcidump:
        # No geometry_file / basis / charge / spin / symmetry: the FCIDUMP IS
        # the Hamiltonian, so there is no molecule to build and nothing for
        # those keys to describe.  The electron count and orbital count come
        # from the file's NELEC / NORB.
        a(f"  fcidump_file: {fcidump}"
          f"{' ' * max(1, 19 - len(str(fcidump)))}"
          "# <-- UPDATE: the FCIDUMP to solve (its NORB / NELEC / ECORE are used)")
        a("  # No geometry_file / basis / charge / spin / symmetry here: this mode")
        a("  # builds no molecule and runs no SCF, so none of them would be read.")
        a("  # The dump must be spin-restricted and closed-shell (MS2 = 0, even")
        a("  # NELEC); an open-shell or IUHF dump is refused with an explanation.")
        a("  # NOTE: the dump's ORBITAL ORDER is the reference determinant -- SCI /")
        a("  # SCI_SBD / SQD start selecting from the first NELEC/2 orbitals AS")
        a("  # LISTED.  The driver reports whether that order is the aufbau order")
        a("  # for this Hamiltonian and warns if it is not (FCI / FCI_SBD span the")
        a("  # complete space and are unaffected).")
    else:
        a(f"  geometry_file: {geometry}"
          f"{' ' * max(1, 18 - len(str(geometry)))}# geometry file (Element x y z, one atom per line)")
        a("  basis: sto-3g                  # <-- UPDATE: basis set")
        a("  charge: 0                      # <-- UPDATE if non-neutral")
        a("  spin: 0                        # closed-shell required (esp. true_unfragmented)")
        a("  symmetry: false")
    a("  workdir: jobs")
    a("  fci_conv_tol: 1.0e-12")
    if from_fcidump:
        # There is no SCF to cache and no geometry steps to skip, so restart
        # here only picks up completed SCI_SBD / SQD sub-jobs.
        a("  # Workflow-level restart.  In this mode there is no SCF to cache and")
        a("  # no geometry steps to skip, so it only reuses completed SCI_SBD / SQD")
        a("  # sub-jobs (iter_*/[batch_*/]sbd_job.status == DONE and any existing")
        a("  # sqd_scratch_*/count_dict.txt).  Default off: wipe stale files and rerun.")
    else:
        a("  # Workflow-level restart: when true (or when the driver is invoked with")
        a("  # --restart) the driver scans the workdir and reuses every artefact that")
        a("  # is already complete -- step_<NNN>/result.json (cached E + gradient),")
        a("  # step_<NNN>/hf.chk (cached converged RHF), per-fragment cluster_<i>.h5")
        a("  # / rdm_<i>.h5, and completed SCI_SBD / SQD sub-jobs (iter_*/[batch_*/]")
        a("  # sbd_job.status == DONE, plus any existing sqd_scratch_*/count_dict.txt).")
        a("  # Default off: wipe stale files and rerun.")
    a("  restart: false                 # true | false  (or use --restart on CLI)")
    a("")

    # --- hf block (Hartree-Fock acceleration) -------------------------------
    # Omitted entirely for run_mode: fcidump -- that mode runs no SCF, so an
    # 'hf:' block would be read by nothing and would only mislead.
    if not from_fcidump:
        a("# Hartree-Fock acceleration (both optional; both default off = classic")
        a("# CPU, 4-index-ERI SCF).  gpu: run the initial SCF on GPU via gpu4pyscf")
        a("# (needs gpu4pyscf on the compute node).  density_fit: build")
        a("# RHF(mol).density_fit(); the density-fitted mean field propagates into")
        a("# Vayesta's MP2 bath automatically (CDERI-based BNO bath).  Independent")
        a("# of these, every driver SCF also caches the converged AO integrals as")
        a("# .npy next to hf.chk (hf_npy/) to accelerate restart on large systems.")
        a("hf:")
        a(f"  gpu: {str(hf_gpu).lower():<20}# run the initial SCF on GPU (gpu4pyscf)")
        a(f"  density_fit: {str(hf_density_fit).lower():<12}# RHF(mol).density_fit(); DF flows into the Vayesta MP2 bath")
        a("")

    # --- slurm block (EWF only: DUMP + per-solver solve waves) --------------
    if is_ewf:
        if hpc_settings.is_lsf(H):
            a("# LSF resources for the fragmented DUMP + solve waves.")
            a("lsf:")
        else:
            a("# Slurm resources for the fragmented DUMP + solve waves.")
            a("slurm:")
        # This interpreter launches the per-fragment DUMP/solve sub-jobs, so it
        # must be able to import the driver.  Under install.mode: package with
        # an env_prefix it IS that environment's python (hpc_settings derives
        # it), which is what keeps it in step with the console script the
        # submit script runs.
        py = hpc_settings.python_executable(H)
        if py != "python":
            a(f"  python_executable: {py}   # explicit interpreter"
              " (compute nodes lack an active env)")
        else:
            a("  python_executable: python")
        a("  poll_interval: 15")
        a("  # Throttle for the SOLVE wave: max per-fragment solve jobs kept in")
        a("  # flight at once.  0 = unlimited (submit all -- historical default).")
        a("  # For large systems (many fragments) whose solve jobs spawn nested")
        a("  # SBD sub-jobs (SCI_SBD / SQD), set a finite cap (e.g. 16-32) so the")
        a(f"  # parent jobs do not exhaust the per-user {sched_word} job / GPU budget and")
        a("  # starve their own SBD children (which otherwise sit queued forever).")
        a("  max_concurrent_solve: 0")
        if py != "python":
            # Per-sub-job env: the parent job's active env does not always
            # propagate to the DUMP/solve sub-jobs, so put the interpreter's bin
            # on PATH explicitly (together with the absolute python_executable
            # above this fixes 'No module named yaml' on such nodes).
            env_bin = os.path.dirname(py)
            a("  preamble: |                # env setup inside each DUMP/solve sub-job")
            a(f'      export PATH="{env_bin}:$PATH"')
        a("  dump:                        # integral / cluster dump wave")
        L.extend(hpc_settings.resource_lines(H, 4, "dump", "dump", ntasks=2, mem="100G"))
        a("  # Per-solver solve-wave blocks (one job per fragment uses the block named")
        a("  # after the solver that runs in it).  FCI / plain SCI are light; the")
        a("  # SCI_SBD / SQD orchestrator jobs use the 'parent' partition/time.")
        solvers_needed = ({high_solver, approx_solver} if multi else {single_solver})
        for s in ("FCI", "SCI", "CCSD", "SCI_SBD", "SQD"):
            if s in solvers_needed:
                if s in ("SCI_SBD", "SQD"):
                    pkey, tkey, mem = "parent", "parent", "170G"
                else:
                    pkey, tkey, mem = "fci", "fci", "10G"
                a(f"  {s}:")
                L.extend(hpc_settings.resource_lines(
                    H, 4, pkey, tkey, ntasks=2, mem=mem))
        a("")

    # --- sbd block (only when a solver is SCI_SBD) -------------------------
    if sbd:
        a("# External SBD eigensolver (present because a solver is SCI_SBD).")
        a("sbd:")
        _emit_sbd_exe_paths(a, H, gpu, gpu_type)
        a(f"  proc_type: {1 if gpu else 0}            # {'1 = GPU (CPUs as support)' if gpu else '0 = CPU-only'}")
        if gpu:
            if advanced_sbd:
                # advanced mode keeps the larger allocation it exists for
                gpb = 4
                cpg = hpc_settings.cpus_per_gpu(H, gpu_type)
            else:
                # the configuration the published SQD production runs used,
                # validated for SCI_SBD across all nine representative
                # fragments: 8 ranks on one GPU at Davidson block 8
                gpb, cpg = 1, 8
            a(f"  gpus_per_batch: {gpb}       # GPUs per SBD job -> {gpu_req}")
            a(f"  cpus_per_gpu: {cpg}"
              f"{' ' * max(1, 8 - len(str(cpg)))}"
              "# support MPI ranks PER GPU (>=8; ranks = gpus*cpus_per_gpu)")
            _emit_gpu_type(a, H, gpu_type)
        else:
            a("  cpus_per_batch: 96      # MPI ranks (-np / --ntasks) for the CPU run")
        # The GPU (Thrust) SBD build aborts with OMP_NUM_THREADS == 1
        # ("host-side work needs OpenMP threads > 1"), so GPU runs get >= 2.
        omp = max(2, int(hpc_settings.sbd_omp_threads(H) or 1)) if gpu else 1
        a(f"  sbd_omp_threads: {omp}"
          f"{' ' * max(1, 7 - len(str(omp)))}"
          "# OMP threads/rank (keep gpus*cpus_per_gpu*omp <= cores/node)"
          + ("; GPU build needs >= 2" if gpu else ""))
        _emit_sbd_exec_options(a, advanced_sbd, gpu, sqd=False,
                               nranks=(gpb * cpg if gpu else None))
        a("  sbd_init: 0")
        a("  sbd_shuffle: 0")
        a("  sbd_carryover_ratio: 0.5")
        a("  # After the SCI loop converges, build the cluster 1-/2-RDMs with one")
        a("  # extra SBD '--rdm 1' job on the distributed allocation (true) instead")
        a("  # of PySCF's single-node make_rdm12 (false).  Recommended for the large")
        a("  # clusters SCI_SBD targets, where the norb^4 2-RDM build dominates.")
        a("  # Ignored by the CI-coefficient assembly routes (need no RDMs).")
        a("  rdm_from_sbd: true")
        a("  # Warm-start that final '--rdm 1' job from the converged SCI")
        a("  # wavefunction (saved each cycle via --savename), so Davidson starts")
        a("  # below tolerance and goes almost straight to RDM build.  Safe")
        a("  # (loadname only sets the initial guess; the converged RDM is")
        a("  # unchanged) and strictly faster.  Only used when rdm_from_sbd: true.")
        a("  rdm_warm_start: true")
        a("  # Trim the per-cycle SBD scratch to save disk.  none = keep")
        a("  # everything; safe = delete the regenerated det inputs and the SBD")
        a("  # outputs nothing reads back; aggressive = safe + the wavefunction")
        a("  # dump of every cycle but the latest, and the RDM text files once")
        a("  # they have been parsed.  Roughly 90% of this path's scratch is")
        a("  # wavefunction dumps, so 'safe' recovers ~0.25% and 'aggressive' is")
        a("  # where the saving is.  Logs, job status, slurm.out/err, the FCIDUMP")
        a("  # and the warm-start wavefunction are kept at every level.")
        a("  prune_scratch: none       # none | safe | aggressive")
        _emit_sub_job_block(a, L, H, gpu, gpu_type, "per-cycle SBD sub-job", [
            "  # Slurm for each per-cycle SBD sub-job.  --ntasks/--gpus-per-node/",
            "  # --cpus-per-task are auto-derived from the knobs above; set only",
            "  # placement / mem / time (and optional extra.exclude)."])
        a("")

    # --- sqd block (only when SQD external eigensolver is selected) --------
    if sqd and circuits:
        # Minimal block for run_task: circuits -- only the LUCJ / IBM-backend
        # knobs the circuit-size analysis needs.  No SBD exe/proc/Slurm and no
        # recovery loop: the LUCJ circuit is built per SQD fragment, transpiled
        # for qiskit_backend, and its size written to circuit_metadata.json; no
        # IBM Runtime job is submitted and no SBD runs.
        a("# Quantum-circuit size analysis (calculation.run_task: circuits).")
        a("# Only the LUCJ ansatz + IBM-backend knobs below are used.  The LUCJ")
        a("# circuit is built per SQD fragment and transpiled for qiskit_backend;")
        a("# its size (num_qubits / depth / two-qubit depth / gate counts) is")
        a("# written to circuit_metadata.json.  No Runtime job is submitted and")
        a("# no SBD runs, so no SBD executable / processor / Slurm settings appear.")
        a("sqd:")
        a("  qiskit_backend: ibm_cleveland   # IBM backend the LUCJ ansatz is transpiled for")
        a("  n_reps: 1                       # LUCJ ansatz repetitions")
        a("  maximum_alpha_beta_connections: 4   # max LUCJ alpha-beta interaction pairs (placed on orbitals 0,4,8,...); caps the alpha-beta coupling qubits")
        a("  thresh_two_q: 1.0               # ffsim two-qubit-gate threshold")
        a("  thresh_meas: 0.10               # ffsim measurement threshold")
        a("  default_shots: 100000           # recorded in metadata only (no job submitted)")
        a("  sample_on_the_fly: true         # build the LUCJ circuit on the fly")
        a("")
    elif sqd:
        a("# Sample-based Quantum Diagonalization (SQD) -- present because a solver")
        a(f"# is SQD.  Each SQD iteration submits 'n_batches' parallel SBD {sched_word} jobs")
        a(f"# (the SBD binary is the same one used by SCI_SBD); a final ext-SQD {sched_word}")
        a("# job augments the recovered subspace with single excitations and")
        a("# runs SBD with --rdm 1 to produce the per-fragment 1- and 2-RDMs.")
        a("sqd:")
        # Emitted EXPLICITLY, and first, because the driver's fallback when the
        # key is absent is `legacy` -- so a generated config that stayed silent
        # here quietly selected the in-tree loop while the shipped examples ran
        # the upstream one, and nothing in the config said so.  Writing the
        # value makes the choice visible and reviewable in every run folder.
        a("  # --- which SQD implementation runs ---------------------------------")
        a("  # upstream = qiskit-addon-sqd's diagonalize_fermionic_hamiltonian, with")
        a("  # the SBD eigensolver injected through its `sci_solver` hook (needs the")
        a("  # 'sqd' extra: pip install 'ewf-geom-opt[sqd]').  legacy = the in-tree")
        a("  # loop that produced the published results; it owns its own per-iteration")
        a("  # state and is what the driver assumes when this key is MISSING.")
        a("  engine: upstream          # upstream | legacy")
        a("  batching: standard        # standard | trim  (trim requires engine: upstream)")
        _emit_sbd_exe_paths(a, H, gpu, gpu_type)
        a(f"  proc_type: {1 if gpu else 0}            # {'1 = GPU (CPUs as support)' if gpu else '0 = CPU-only'}")
        if gpu:
            if advanced_sbd:
                gpus_per_batch = 4
                a(f"  gpus_per_batch: 4       # GPUs per SBD batch -> {gpu_req}")
                cpus_per_gpu = hpc_settings.cpus_per_gpu(H, gpu_type)
            else:
                # Basic (stable) SQD default: a light single-GPU footprint.
                gpus_per_batch = 1
                a(f"  gpus_per_batch: 1       # GPUs per SBD batch -> {gpu_req}")
                cpus_per_gpu = 8
            a(f"  cpus_per_gpu: {cpus_per_gpu}"
              f"{' ' * max(1, 8 - len(str(cpus_per_gpu)))}"
              "# support MPI ranks PER GPU (>=8; ranks = gpus*cpus_per_gpu)")
            _emit_gpu_type(a, H, gpu_type)
        else:
            a("  cpus_per_batch: 96      # MPI ranks (-np / --ntasks) for the CPU run")
        # The GPU (Thrust) SBD build aborts with OMP_NUM_THREADS == 1
        # ("host-side work needs OpenMP threads > 1"), so GPU runs get >= 2.
        omp = max(2, int(hpc_settings.sbd_omp_threads(H) or 1)) if gpu else 1
        a(f"  sbd_omp_threads: {omp}"
          f"{' ' * max(1, 7 - len(str(omp)))}"
          "# OMP threads/rank (keep gpus*cpus_per_gpu*omp <= cores/node)"
          + ("; GPU build needs >= 2" if gpu else ""))
        _emit_sbd_exec_options(a, advanced_sbd, gpu, sqd=True,
                               nranks=(gpus_per_batch * cpus_per_gpu
                                       if gpu else None))
        a("  sbd_init: 0")
        a("  sbd_shuffle: 0")
        a("  sbd_carryover_ratio: 0.5")
        a("  # --- SQD recovery loop --------------------------------------------")
        a("  iterations: 5            # number of SQD configuration-recovery cycles")
        a("  n_batches: 4             # parallel SBD batches submitted per iteration")
        a("  samples_per_batch: 2000   # bitstrings sampled per batch")
        a("  energy_tol: 1.0e-8       # energy convergence between SQD iterations")
        a("  occupancies_tol: 1.0e-5  # orbital-occupancy convergence between iterations")
        a("  carryover_threshold: 1.0e-4  # |c| above which a determinant survives to the next iteration")
        a("  symmetrize_spin: true    # symmetrise alpha/beta when n_alpha == n_beta")
        a("  add_hf_string: true      # always include the Hartree-Fock determinant in each batch")
        a("  # The ext-SQD finalisation: select the dominant configurations of")
        a("  # the loop's best batch, expand them by single excitations,")
        a("  # and solve that augmented subspace once.  true = the published")
        a("  # route.  false = plain SQD, which solves the loop's own best")
        a("  # subspace instead: with an assembly route")
        a("  # that reads only CI coefficients it needs no final SBD job at")
        a("  # all.  Turn it off to measure what the augmentation is worth.")
        a("  ext_sqd: true")
        a("  ext_sqd_dprime_cutoff: 1.0e-5  # |c|^2 cutoff for the ext-SQD dominant determinants (ignored when ext_sqd: false)")
        a("  # Code that adds their single excitations: qiskit (qiskit-addon-sqd, any")
        a("  # OS) or pyci (the original PyCI step; `pyci` extra, Linux only).  Same")
        a("  # determinants either way.")
        a("  ext_sqd_expansion: qiskit")
        a("  # Split the SQD clusters themselves: those with norb >= this run")
        a("  # TrimSQD, the smaller ones keep `batching` above.  With")
        a("  # ewf.multi_solver that gives three layers in one run (FCI / SQD /")
        a("  # TrimSQD).  Needs engine: upstream, and cannot be combined with")
        a("  # batching: trim, which already trims every cluster.  Commented")
        a("  # out because the right boundary depends on your cluster sizes --")
        a("  # read them off the solve log, then set it between the two bands.")
        a("  # trim_norb_threshold: 20")
        # Per-batch detail.  Defaulted ON by the driver for run_mode: fcidump
        # (one Hamiltonian, examined closely) and OFF for the fragmented modes,
        # where n_fragments * iterations * n_batches blocks would bury the log.
        # Emitted explicitly only where it is on, so the fragmented templates
        # stay as short as they were.
        if from_fcidump:
            a("  # Print every batch's energy and subspace dimension for each SQD")
            a("  # iteration, then the lowest batch and its index -- plus a consolidated")
            a("  # across-iteration table (with the batch energy SPREAD) at the end.")
            a("  # Defaults to true for run_mode: fcidump, which exists for exactly this")
            a("  # kind of analysis; set it false to silence the per-iteration blocks.")
            a("  report_batches: true")
        a("  # Disk-storage optimisation for the per-iteration SBD scratch.  Each")
        a("  # iteration always writes a durable iter_<NNN>/iteration_summary.json")
        a("  # (per-batch energies, lowest-energy batch, its occupancies) that")
        a("  # restart and analysis read.  none = keep every file; safe = also")
        a("  # delete regenerated det inputs + SBD dead-weight files never read")
        a("  # back; aggressive = safe + keep only the lowest-energy batch's")
        a("  # matrixformwf.txt per iteration.  slurm.out/err and")
        a("  # sbd_solver_logfile.log are always kept.")
        a("  prune_scratch: aggressive   # none | safe | aggressive")
        a("  # NOTE: restart across SQD iterations is driven by the workflow-level")
        a("  # calculation.restart flag (or --restart on the CLI); per-solver")
        a("  # restart knobs are intentionally not exposed here.  See the header of")
        a("  # calculation.restart in the 'calculation:' block above.")
        # ACTIVE, not commented out, because `engine: upstream` above makes it a
        # hard requirement for restart: an upstream restart REPLAYS
        # qiskit-addon-sqd's loop and can only rebuild the same subspaces from a
        # fixed seed, so the driver refuses upstream + --restart without one.
        # Left commented (as it was) a generated config looked fine until the
        # first job died and could not be resumed.  It costs nothing with live
        # sampling, whose hardware draw this does not seed.
        a("  seed: 42                 # RNG seed for batch sub-sampling"
          " (REQUIRED by engine: upstream + restart)")
        a("  # max_dim: 200000         # cap on selected determinants per spin sector")
        a("  # --- quantum-sampling source --------------------------------------")
        a("  # EITHER run ffsim + Qiskit SamplerV2 on an IBM backend each time")
        a("  # (sample_on_the_fly: true, the default -- requires qiskit-ibm-runtime,")
        a("  # ffsim, and an IBM Quantum account in the compute-node environment),")
        a("  # OR point to a pre-collected count_dict.txt (single path or a per-")
        a("  # fragment mapping) and set sample_on_the_fly: false.")
        a("  sample_on_the_fly: true")
        a("  # count_dict_path: /path/to/count_dict.txt")
        a("  # per_fragment_samples:")
        a("  #   0: /path/to/cluster_0_count_dict.txt")
        a("  #   1: /path/to/cluster_1_count_dict.txt")
        a("  qiskit_backend: ibm_cleveland   # IBM backend name for SamplerV2")
        a("  default_shots: 100000           # shots per Qiskit SamplerV2 job")
        a("  n_reps: 1                       # LUCJ ansatz repetitions")
        a("  maximum_alpha_beta_connections: 4   # max LUCJ alpha-beta interaction pairs (placed on orbitals 0,4,8,...); caps the alpha-beta coupling qubits")
        a("  thresh_two_q: 1.0               # ffsim two-qubit-gate threshold")
        a("  thresh_meas: 0.10               # ffsim measurement threshold")
        _emit_sub_job_block(a, L, H, gpu, gpu_type,
                            "SBD sub-job (one per SQD batch + one for ext-SQD)", [
            "  # Slurm for each SBD sub-job (one per SQD batch + one for ext-SQD).",
            "  # --ntasks/--gpus-per-node/--cpus-per-task are auto-derived from the",
            "  # knobs above; set only placement / mem / time (and optional extra.exclude)."])
        a("")

    # --- geomopt block ------------------------------------------------------
    # enabled is driven by calculation.run_task: only 'geomopt' optimises; the
    # single-point / circuit tasks set it false.
    a("geomopt:")
    a(f"  enabled: {'true' if run_task == 'geomopt' else 'false'}"
      f"{' ' * (18 if run_task == 'geomopt' else 17)}"
      "# driven by calculation.run_task (true only for run_task: geomopt)")
    # The optimizer, per-step prefix/subdir, and the optimizer's own options
    # block are only meaningful for the geomopt task; the single-point (gradient
    # / energy) and circuit tasks emit just `enabled: false` above (the driver
    # fills defaults for the rest but never uses them).
    if run_task == "geomopt":
        a(f"  optimizer: {optimizer}            # geometric | berny | sella")
        a(f"  prefix: {run_mode}_geomopt")
        a('  step_subdir_fmt: "step_{step:03d}"')
        if optimizer == "geometric":
            # Keys forwarded verbatim to geometric.optimize.run_optimizer.
            a("  geometric:")
            a("    maxiter: 100")
            a("    coordsys: tric")
            a("    convergence_energy: 1.0e-3   # Eh")
            a("    convergence_grms:   5.0e-3   # Eh / Bohr")
            a("    convergence_gmax:   5.0e-3   # Eh / Bohr")
            a("    convergence_drms:   1.2e-2   # Angstrom")
            a("    convergence_dmax:   1.8e-2   # Angstrom")
        elif optimizer == "berny":
            # Keys forwarded verbatim to berny.Berny(...); thresholds are in a.u.
            # and mirror Gaussian's default convergence set.
            a("  berny:")
            a("    maxsteps:    100")
            a("    gradientmax: 4.5e-4   # Eh / Bohr")
            a("    gradientrms: 3.0e-4   # Eh / Bohr")
            a("    stepmax:     1.8e-3   # Bohr")
            a("    steprms:     1.2e-3   # Bohr")
        elif optimizer == "sella":
            # fmax (eV/Angstrom) and steps drive Sella.run(); other keys are
            # forwarded to sella.Sella(...).
            a("  sella:")
            a("    fmax:  0.1           # eV / Angstrom (max-force convergence)")
            a("    steps: 25            # max optimizer steps")
            a("    order: 0            # 0 = minimisation (default), 1 = saddle")
            a("    internal: true      # use internal coordinates")
    a("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    print("=" * 75)
    print("  EWF / unfragmented geometry-optimization config.yaml generator")
    print("=" * 75)
    print("Answer a few questions to produce a focused config.yaml for one run type.")

    # NEW first question: what the run produces.  'circuits' takes a dedicated,
    # minimal path (fragmented EWF, LUCJ circuits for the SQD fragments only --
    # no solve, no SBD, no CPU/GPU choice).
    runtype_label = ask_choice(
        "1) Choice of runtype?",
        ["geometry optimization", "gradient", "energy only",
         "T1 diagnostic", "quantum circuits analysis"])
    run_task = {
        "geometry optimization": "geomopt",
        "gradient": "gradient",
        "energy only": "energy",
        "T1 diagnostic": "t1_diagnostic",
        "quantum circuits analysis": "circuits",
    }[runtype_label]
    circuits = (run_task == "circuits")

    H = select_hpc_settings("2) Which HPC settings to use?")
    # Numbered 2b rather than 3 so the questions below keep the numbers they
    # have had since the docs and READMEs started quoting them.
    H = confirm_install_mode(H, number="2b")

    # Hartree-Fock acceleration.  Independent yes/no answers: "yes" to both
    # runs the initial SCF on GPU (gpu4pyscf) AND density-fits it; the
    # density-fitted mean field then propagates into Vayesta's MP2 bath.
    hf_gpu = ask_yesno("3) Use GPU-accelerated HF?")
    hf_density_fit = ask_yesno("4) Use density fitting?")

    fcidump = None                  # set only by the FCIDUMP branch below
    if circuits:
        # Quantum-circuit size analysis: fragmented EWF, circuits built for the
        # SQD fragments.  No optimizer, no external-eigensolver / CPU-GPU / SBD
        # choices (no cluster solve happens).  multi-solver only decides whether
        # circuits are built for ALL fragments or just those above norb_threshold.
        run_mode = "ewf"
        optimizer = "geometric"        # emitted but unused (geomopt disabled)
        geometry = ask_text("5) Geometry file name?", "geometry.txt")
        multi = ask_yesno(
            "6) Utilize the per-fragment multi-solver?  (yes -> build circuits "
            "only for fragments with norb >= norb_threshold; no -> build "
            "circuits for all fragments)")
        external = "SQD"               # circuits ARE the LUCJ ansatz for SQD
        proc = None
        gpu_type = None
        advanced_sbd = False
    else:
        # The geometry optimizer only matters for run_task 'geomopt'; the
        # gradient / energy tasks do a single point and never optimize, so we
        # skip the question and leave the (unused) default -- build_config emits
        # only 'geomopt: enabled: false' for them.
        if run_task == "geomopt":
            optimizer_label = ask_choice(
                "5) Geometry optimizer?", ["Sella", "GeomeTRIC", "Berny"])
            optimizer = OPTIMIZER_TOKENS[optimizer_label]  # config token
        else:
            optimizer = "sella"

        run_mode = ask_choice(
            "6) Fragmentation type?",
            ["EWF", "unfragmented_EWF_limit", "true_unfragmented"])
        run_mode = "ewf" if run_mode == "EWF" else run_mode  # config token

        # Only a single-point, unfragmented run can be started from a FCIDUMP:
        # the file carries no geometry (so no gradient / optimisation) and no
        # atoms or AO shells (so no IAO/DMET fragmentation).  Offer it only
        # where it is actually possible.
        if (run_task == "energy"
                and run_mode in ("unfragmented_EWF_limit", "true_unfragmented")
                and ask_yesno(
                    "7) Start from an existing FCIDUMP file instead of a "
                    "geometry?  (yes -> the whole Hamiltonian is read from the "
                    "file; no molecule is built and no SCF runs.  Useful when a "
                    "FCIDUMP is all that a third party supplied.)")):
            if run_mode == "unfragmented_EWF_limit":
                # The EWF functional needs the AO core Hamiltonian and an SCF
                # Fock matrix; a FCIDUMP's orbitals need not come from an SCF at
                # all, so the functional is undefined rather than unimplemented.
                print("\n   NOTE: the EWF-limit *functional* needs an SCF "
                      "reference (AO core Hamiltonian\n"
                      "   and Fock matrix), which a FCIDUMP does not carry, so "
                      "it is not available\n"
                      "   from a dump.  The run will report the exact "
                      "eigenvalue + the file's ECORE\n"
                      "   instead -- the same estimator as "
                      "'true_unfragmented'.")
            run_mode = "fcidump"
            fcidump = ask_text("8) FCIDUMP file name?", "system.fcidump")
            geometry = None
            print("\n   The dump must be spin-restricted and closed-shell "
                  "(MS2 = 0, even NELEC);\n"
                  "   an open-shell or IUHF dump is refused with an "
                  "explanation.  Note also that\n"
                  "   its ORBITAL ORDER sets the reference determinant that "
                  "SCI / SCI_SBD / SQD\n"
                  "   start selecting from; the driver reports whether that "
                  "order is the aufbau\n"
                  "   order for the dump's Hamiltonian and warns when it is "
                  "not.")
        else:
            geometry = ask_text("7) Geometry file name?", "geometry.txt")

        multi = False
        if run_mode == "ewf":
            multi = ask_yesno("8) Utilize the per-fragment multi-solver?")

        # 3-way external-eigensolver choice (SCI-SBD and SQD share the SBD binary).
        # t1_diagnostic runs CCSD in-process, so there is nothing for an
        # external eigensolver to do and no sbd:/sqd: block is emitted.
        if run_task == "t1_diagnostic":
            print("\n   NOTE: the T1 diagnostic runs CCSD in-process on every "
                  "cluster -- no external\n   eigensolver, no SBD binary, no "
                  "GPU.  Edit ewf.solver in the generated\n   config if you "
                  "want the diagnostic from a CI solver instead.")
            external_label = "none"
        else:
            external_label = ask_choice(
                "9) External eigensolver?", ["none", "SCI-SBD", "SQD"])
        if external_label == "SCI-SBD":
            external = "SCI_SBD"
        elif external_label == "SQD":
            external = "SQD"
        else:
            external = "NONE"

        proc = None
        gpu_type = None
        advanced_sbd = False
        if external in ("SCI_SBD", "SQD"):
            proc = ask_choice(
                f"10) GPU or CPU-only {external_label} calculation?",
                ["GPU", "CPU"])
            if proc == "GPU":
                # Pick the GPU model when the site defines more than one
                # (each has its own SBD build / cpus_per_gpu / --gpus-per-node).
                gpu_type = select_gpu_type(H, "11) GPU model?")
            # Master switch for the experimental SBD RAM/VRAM guardrails.  "no"
            # keeps the stabler pre-guardrail defaults (commit 0000c598) that
            # work well for routine / smaller calculations; "yes" turns on the
            # tuned sbd_block, GPU det-cache VRAM caps, and the wavefunction-
            # partition / auto comm-size split that let large subspaces avoid OOM.
            advanced_sbd = ask_yesno(
                '12) Use the advanced SBD memory management options?  [WARNING: '
                'these are experimental options.  Answer "no" for more routine '
                'runs.]')

    text = build_config(H, run_mode, multi, external, proc, geometry,
                        gpu_type=gpu_type, optimizer=optimizer,
                        advanced_sbd=advanced_sbd, run_task=run_task,
                        hf_gpu=hf_gpu, hf_density_fit=hf_density_fit,
                        fcidump=fcidump)

    # Optional sanity check: the produced text must be valid YAML.
    try:
        import yaml
        yaml.safe_load(text)
    except ImportError:
        pass
    except Exception as exc:  # pragma: no cover -- guards against template bugs
        print(f"\n[error] generated config is not valid YAML: {exc}", file=sys.stderr)
        return 1

    # Write it, without clobbering an existing config.yaml unasked.
    out = "config.yaml"
    if os.path.exists(out):
        if not ask_yesno(f"'{out}' already exists.  Overwrite it?"):
            out = input("Filename to write instead [config_new.yaml]> ").strip() \
                  or "config_new.yaml"
    with open(out, "w") as fh:
        fh.write(text)

    # Summary / next steps.
    print("\n" + "=" * 75)
    print(f"  Wrote focused config template -> {os.path.abspath(out)}")
    print("=" * 75)
    print("This is a TEMPLATE: it contains only the options relevant to your run,")
    print("with defaults elsewhere.  You STILL need to update the run-specific")
    print("values inside it before submitting -- in particular:")
    if run_mode == "fcidump":
        print("   * calculation.fcidump_file -- confirm the file exists and is")
        print("     spin-restricted and closed-shell (MS2 = 0, even NELEC)")
        print("   * nothing else describes the system: NORB, NELEC and ECORE all")
        print("     come from the dump, and no basis / charge / spin applies")
        if hf_gpu or hf_density_fit:
            print("   * NOTE: your HF answers (GPU / density fitting) were "
                  "DISCARDED -- this mode")
            print("     runs no SCF, so no 'hf:' block was written")
    else:
        print("   * calculation.basis (and charge/spin); confirm the geometry file exists")
    if hpc_settings.is_lsf(H):
        print("   * the LSF queue (q), run limit (W) and rusage[mem=] in every lsf"
              " block (from the HPC settings)")
    elif hpc_settings.uses_account(H):
        print("   * the Slurm 'account'"
              + (" and 'time'" if hpc_settings.uses_time(H) else "")
              + " in every sbatch block (from the HPC settings)")
    elif hpc_settings.uses_partition(H):
        print("   * the Slurm 'partition' in every sbatch block")
    sched_name = "LSF" if hpc_settings.is_lsf(H) else "Slurm"
    blk = "lsf" if hpc_settings.is_lsf(H) else "slurm"
    if run_mode == "ewf":
        print(f"   * the per-solver / dump {sched_name} resources ("
              + ("n, rusage[mem=]" if hpc_settings.is_lsf(H) else "ntasks, mem")
              + ")")
    if external == "SCI_SBD":
        print(f"   * the SBD executable paths, mpi_launcher, and the sbd.{blk}.preamble")
        print(f"     ({'GPU' if proc == 'GPU' else 'CPU'} run: check gpus_per_batch / "
              "cpus_per_gpu / cpus_per_batch vs your node)")
    elif external == "SQD":
        print(f"   * the SBD executable paths, mpi_launcher, and the sqd.{blk}.preamble")
        print(f"     ({'GPU' if proc == 'GPU' else 'CPU'} run: check gpus_per_batch / "
              "cpus_per_gpu / cpus_per_batch vs your node)")
        print("   * the quantum-sampling source -- either sqd.count_dict_path / "
              "sqd.per_fragment_samples (pre-collected counts) or sqd.sample_on_the_fly"
              " + sqd.qiskit_backend / default_shots / n_reps (live Qiskit sampling)")
        print("   * sqd.iterations / n_batches / samples_per_batch (recovery loop) and")
        print("     sqd.ext_sqd_dprime_cutoff (final ext-SQD subspace)")
    print("   * the solver choice (FCI / SCI / CCSD / SCI_SBD / SQD) if the "
          "default does not fit")
    # Both invocations are printed because both are supported, but the one this
    # run folder is configured for goes first and in full: printing only the
    # flat-file form -- as this once did -- tells someone who ran
    # `pip install .` to copy source files they do not have.
    if hpc_settings.is_package_install(H):
        print("\nRun it with (installed package -- how this folder is set up):")
        print(f"   {hpc_settings.console_script(H)} --config {out}")
        if not hpc_settings.env_prefix(H):
            print("   (activate the environment holding ewf-geom-opt first)")
        print("or, with Source/*.py copied into this folder:")
        print(f"   {hpc_settings.python_executable(H)} "
              f"EWF-CI_Geom_Opt_HPC.py --config {out}")
    else:
        print("\nRun it with (flat source files -- how this folder is set up):")
        print(f"   {hpc_settings.python_executable(H)} "
              f"EWF-CI_Geom_Opt_HPC.py --config {out}")
        print("   NOTE: copy Source/*.py into this folder first.")
        print("or, with the package installed:")
        print(f"   {hpc_settings.console_script(H)} --config {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
