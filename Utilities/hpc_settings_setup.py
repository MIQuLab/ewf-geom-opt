#!/usr/bin/env python
"""
hpc_settings_setup.py -- interactive generator for a custom HPC definition
==========================================================================

Creates a ``<name>_HPC_settings.yaml`` file describing one cluster's Slurm /
environment specifics, plus three matching submission scripts:

    submit_slurm_<name>_cpu.sh      # everything on CPU
    submit_slurm_<name>_gpu.sh      # GPU SBD sub-jobs, CPU HF
    submit_slurm_<name>_gpu_hf.sh   # GPU SBD sub-jobs AND GPU-accelerated HF

For a cluster whose scheduler is LSF (first question) it asks the LSF queue,
run limit (-W) and memory conventions instead of the Slurm ones, and writes
``submit_lsf_<name>_<mode>.sh`` scripts (``#BSUB`` directives; submit with
``bsub < submit_lsf_<name>_<mode>.sh``).

``calculation_setup.py`` and ``bulk_calculations_setup.py`` discover the
``*_HPC_settings.yaml`` files in the working directory and let you pick which
cluster to target -- so run this ONCE per cluster, then reuse the file.

The questions cover: the SBD executable(s) and MPI launcher(s); whether run
folders use an installed package or flat ``Source/*.py`` copies (and, when
installed, the environment prefix holding ``ewf-geom-opt`` -- which also
settles the sub-job interpreter); whether the scheduler uses ``--account`` /
``--time`` / ``--partition`` (and the values per job type); one or more GPU
models (each with its own SBD build, ``cpus_per_gpu`` and ``--gpus-per-node``
qualifier); and the CPU / GPU module-load + PATH-export environment.

This tool reuses ``Source/calculation_setup.py``'s prompt helpers and
``Source/hpc_settings.py``'s schema so the generated file always matches what
the setup tools expect.

Run:
    python hpc_settings_setup.py
"""

import os
import sys

# This tool lives in Utilities/, but it reuses the Source/ engine (hpc_settings)
# and calculation_setup's prompt helpers, so the settings file it writes always
# matches what the setup tools consume.
#
# Those two modules are reached by BARE name, under both of the supported
# layouts, and that is deliberate.  `calculation_setup` itself does a bare
# `import hpc_settings` internally, so a qualified `from ewf_geom_opt import
# hpc_settings` here would load that module twice under two names -- the
# split-import hazard documented in Source/__init__.py.  One style per process:
# all this shim does is make the bare names resolvable.
_HERE = os.path.dirname(os.path.abspath(__file__))
try:
    # Installed: importing the package puts its own directory on sys.path,
    # which is the whole job of Source/__init__.py.
    import ewf_geom_opt  # noqa: F401
except ImportError:
    # Flat checkout, nothing installed: Utilities/ sits beside Source/.
    _SOURCE = os.path.join(os.path.dirname(_HERE), "Source")
    if _SOURCE not in sys.path:
        sys.path.insert(0, _SOURCE)
try:
    import hpc_settings as hs
    import scheduler
    from calculation_setup import ask_text, ask_yesno, ask_choice
except Exception as exc:  # pragma: no cover - import-time environment issue
    sys.exit(
        f"ERROR: could not import the Source/ engine: {exc}\n"
        "Either run this from a checkout that still contains the Source/ "
        "folder,\nor install the package ('pip install -e .') and use the "
        "'ewf-hpc-setup' command.")


# ---------------------------------------------------------------------------
# Extra prompt helper
# ---------------------------------------------------------------------------
def ask_lines(prompt):
    """Collect a list of lines (module-load commands, PATH exports), one per
    input; a blank line ends the list."""
    print(f"\n{prompt}")
    print("   Enter one line at a time; press Enter on an empty line to finish.")
    out = []
    while True:
        try:
            ln = input("   > ").rstrip("\n")
        except EOFError:
            break
        if ln.strip() == "":
            break
        out.append(ln)
    return out


# ---------------------------------------------------------------------------
# Interactive settings builder
# ---------------------------------------------------------------------------
def ask_int(prompt, default):
    """Ask for an integer; fall back to ``default`` on a non-integer answer."""
    try:
        return int(ask_text(prompt, str(default)))
    except ValueError:
        return int(default)


def ask_install(interp_hint):
    """Question 3: how run folders on this cluster reach the driver.

    Returns ``(install_dict, python_executable)``.  In PACKAGE mode the
    interpreter is derived from the environment prefix rather than asked for
    separately: a console script is installed into the same ``bin/`` as the
    interpreter that owns it, so one answer pins both, and the submit script
    then needs no ``conda activate`` at all.  Asking for the two independently
    -- as this once did -- lets them disagree silently.
    """
    print("\n--- How run folders on this cluster reach the driver ---")
    print("   installed package: 'pip install ewf-geom-opt'; the run folder")
    print("                      holds inputs only (recommended).")
    print("   flat source files: 'cp Source/*.py' into every run folder, then")
    print("                      'python EWF-CI_Geom_Opt_HPC.py'.")
    mode = ask_choice("3) Which one do runs on this cluster use?",
                      ["installed package", "flat source files"])
    if mode == "flat source files":
        py = ask_text(f"3a) Python interpreter for the sub-jobs?  {interp_hint}",
                      "python")
        return {"mode": "source", "env_prefix": ""}, py

    prefix = ask_text(
        "3a) Environment prefix that holds ewf-geom-opt?\n"
        "    The directory whose bin/ contains the 'ewf-geom-opt' command --\n"
        "    e.g. /home/you/miniforge3/envs/ewf  ('conda info --envs' lists\n"
        "    them).  Giving it makes both the driver and the sub-job\n"
        "    interpreter absolute, so no activation is needed anywhere.\n"
        "    Leave blank only if you will activate the env by hand in the\n"
        "    submit script.", "").strip()
    if len(prefix) > 1:
        prefix = prefix.rstrip("/")
    if not prefix:
        print("   -> no environment pinned: the generated submit scripts will"
              " carry a\n      commented 'conda activate' you must complete by"
              " hand.")
        return {"mode": "package", "env_prefix": ""}, "python"
    # Validate rather than trust: a prefix that is wrong here produces a submit
    # script that dies on its first line, long after the typo.  This tool often
    # runs on the login node of the very cluster being described, so the check
    # usually means something; when it does not, it is only a warning.
    console = os.path.join(prefix, "bin", "ewf-geom-opt")
    if os.path.isdir(prefix) and not os.path.exists(console):
        print(f"   WARNING: {prefix} exists but has no bin/ewf-geom-opt.")
        print("            Install the package into it ('pip install"
              " ewf-geom-opt'), or")
        print("            re-check the prefix -- the generated scripts will"
              " use this path.")
    elif not os.path.isdir(prefix):
        print(f"   NOTE: {prefix} is not a directory on THIS machine -- fine if"
              " you are")
        print("         describing a remote cluster, wrong if you are on it.")
    return {"mode": "package", "env_prefix": prefix}, os.path.join(prefix, "bin", "python")


def collect_lsf_settings(name):
    """The questions for an LSF cluster; returns a (normalized) settings dict.

    Same structure as :func:`collect_settings`, with the LSF queue / run limit
    / memory conventions in place of Slurm's account / time / partition, and
    the GPU model as an LSF ``gmodel`` in place of the --gpus-per-node type.
    """
    D = hs.LSF_DEFAULTS
    print("\n--- SBD executable + MPI launcher (CPU and GPU builds) ---")
    exe_cpu = ask_text("2a) Path to the SBD executable (CPU build)?",
                       "/path/to/diag_cpu")
    launcher_cpu = ask_text("2b) Path to the MPI launcher (mpirun) for CPU runs?",
                            "mpirun")
    launcher_gpu = ask_text("2c) Path to the MPI launcher (mpirun) for GPU runs?",
                            launcher_cpu)
    flavor = ask_choice("2d) How does that mpirun pass environment variables?",
                        ["openmpi (-x)", "mpich (-env)"]).split()[0]
    omp = ask_int("2e) OpenMP threads per SBD rank?  (the SBD GPU build needs >= 2)", 1)

    install, py = ask_install(
        "(LSF passes the submitting environment, so 'python' usually works)")

    print("\n--- LSF queues (bsub -q) and run limits (bsub -W, minutes) ---")
    labels = {"main": "main EWF driver job", "dump": "fragment DUMP jobs",
              "fci": "FCI / plain-SCI solve jobs",
              "parent": "parent SCI_SBD / SQD jobs AND CPU-based child SBD jobs",
              "gpu": "GPU work (GPU HF and GPU SBD)", "sbd": "child SBD sub-jobs"}
    queue = {k: ask_text(f"4) Queue -- {labels[k]}?", D["queue"][k])
             for k in hs.QUEUE_KEYS}
    time = {k: hs._lsf_time(ask_text(f"5) Run limit (minutes or [hour:]minute) -- "
                                     f"{labels[k]}?", str(D["time"][k])))
            for k in hs.TIME_KEYS}
    mem_per = ask_choice("6a) Is rusage[mem=...] reserved per host or per slot on "
                         "this cluster?  (bparams -a: RESOURCE_RESERVE_PER_TASK = N "
                         "-> host, the LSF default; Y -> slot)", ["host", "slot"])
    mem_unit = ask_choice("6b) Unit of LSF memory limits (LSF_UNIT_FOR_LIMITS)?",
                          ["GB", "MB", "KB", "TB"])
    sub_job_mem = ask_int(f"6c) rusage[mem=...] of each SBD sub-job ({mem_unit} "
                          f"per {mem_per})?", D["sub_job_mem"])

    print("\n--- GPU model(s):  SBD GPU build + LSF gmodel + cpus_per_gpu ---")
    gtypes = {}
    first = True
    while True:
        if not first and not ask_yesno("Add another GPU model?"):
            break
        gname = ask_text("7) GPU model name (e.g. a100; use 'default' if the site "
                         "exposes a single GPU kind)", "default" if first else "")
        if not gname:
            break
        gexe = ask_text(f"   SBD GPU executable path for '{gname}'?",
                        "/path/to/diag_gpu")
        gmodel = ask_text(f"   LSF gmodel for '{gname}' (bhosts -gpu -l; blank = "
                          "any model)?", "")
        gcpg = ask_int(f"   support MPI ranks per GPU (cpus_per_gpu) for '{gname}'?", 4)
        gtypes[gname] = {"exe": gexe, "gmodel": gmodel, "cpus_per_gpu": gcpg}
        first = False
    if not gtypes:
        gtypes = {"default": dict(hs.DEFAULT_GPU_TYPE)}

    print("\n--- CPU environment (loaded inside each CPU sub-job) ---")
    cpu_modules = ask_lines("8a) 'module load ...' lines for CPU runs (if any):")
    cpu_paths = ask_lines("8b) 'export PATH/LD_LIBRARY_PATH ...' (or 'source ...') "
                          "lines for CPU runs:")
    print("\n--- GPU environment (loaded inside each GPU sub-job / GPU HF job) ---")
    if ask_yesno("Are the GPU environment lines the same as the CPU ones?"):
        gpu_modules, gpu_paths = list(cpu_modules), list(cpu_paths)
    else:
        gpu_modules = ask_lines("9a) 'module load ...' lines for GPU runs:")
        gpu_paths = ask_lines("9b) 'export PATH/LD_LIBRARY_PATH ...' (or 'source "
                              "...') lines for GPU runs:")

    raw = {
        "name": name,
        "job_scheduler": "lsf",
        "sbd": {
            "exe_cpu": exe_cpu,
            "mpi_launcher_cpu": launcher_cpu,
            "mpi_launcher_gpu": launcher_gpu,
            "mpi_flavor": flavor,
            "omp_threads": omp,
        },
        "install": install,
        "python_executable": py,
        "lsf": {"queue": queue, "time": time, "mem_per": mem_per,
                "mem_unit": mem_unit, "sub_job_mem": sub_job_mem},
        "env": {
            "cpu": {"modules": cpu_modules, "paths": cpu_paths},
            "gpu": {"modules": gpu_modules, "paths": gpu_paths},
        },
        "gpu": {"types": gtypes},
    }
    return hs.normalize(raw)


def collect_settings():
    """Ask the HPC-definition questions and return a (normalized) settings dict."""
    name = ask_text("1) Name for this HPC (used in the file + submit-script names)?",
                    "MyHPC")
    if ask_choice("1b) Job scheduler of this HPC?", ["Slurm", "LSF"]) == "LSF":
        return collect_lsf_settings(name)

    # --- 2) SBD executables + MPI launchers -------------------------------
    print("\n--- SBD executable + MPI launcher (CPU and GPU builds) ---")
    exe_cpu = ask_text("2a) Path to the SBD executable (CPU build)?",
                       "/path/to/diag_cpu")
    launcher_cpu = ask_text("2b) Path to the MPI launcher (mpirun) for CPU runs?",
                            "mpirun")
    launcher_gpu = ask_text("2c) Path to the MPI launcher (mpirun) for GPU runs?",
                            launcher_cpu)

    # --- 3) install layout (+ the interpreter it implies) -----------------
    install, py = ask_install(
        "(use an ABSOLUTE path if the compute nodes do not inherit your env)")

    # --- 4) account -------------------------------------------------------
    use_account = ask_yesno("4) Does this cluster require '--account' in each "
                            "#SBATCH block?")
    acct = ask_text("   Account name?", "") if use_account else ""

    # --- 5) time limits ---------------------------------------------------
    use_time = ask_yesno("5) Does this cluster require a '--time' limit in each "
                         "#SBATCH block?")
    time = dict(hs.DEFAULTS["scheduler"]["time"])
    if use_time:
        time["main"] = ask_text("   Time limit -- main EWF driver job?", "24:00:00")
        time["dump"] = ask_text("   Time limit -- fragment DUMP jobs?", "12:00:00")
        time["fci"] = ask_text("   Time limit -- FCI / plain-SCI solve jobs?", "12:00:00")
        time["parent"] = ask_text("   Time limit -- parent SCI_SBD / SQD jobs?", "24:00:00")
        time["sbd"] = ask_text("   Time limit -- child SBD sub-jobs?", "12:00:00")

    # --- 6) partitions ----------------------------------------------------
    use_partition = ask_yesno("6) Does this cluster use '--partition'?")
    part = dict(hs.DEFAULTS["scheduler"]["partition"])
    if use_partition:
        part["dump"] = ask_text("   Partition -- fragment DUMP jobs?", "")
        part["fci"] = ask_text("   Partition -- FCI / plain-SCI solve jobs?", "")
        part["parent"] = ask_text("   Partition -- parent SCI_SBD/SQD jobs AND "
                                  "CPU-based child SBD jobs?", "")
        part["gpu"] = ask_text("   Partition -- GPU work (GPU HF and GPU SBD)?", "")

    # --- 7) GPU models ----------------------------------------------------
    print("\n--- GPU model(s):  SBD GPU build + --gpus-per-node qualifier + "
          "cpus_per_gpu ---")
    gtypes = {}
    first = True
    while True:
        if not first and not ask_yesno("Add another GPU model?"):
            break
        default_name = "default" if first else ""
        gname = ask_text("7) GPU model name (e.g. a100; use 'default' if the site "
                         "exposes a single GPU kind)", default_name)
        if not gname:
            break
        gexe = ask_text(f"   SBD GPU executable path for '{gname}'?",
                        "/path/to/diag_gpu")
        gqual = ask_text(f"   --gpus-per-node type qualifier for '{gname}' "
                         "(e.g. a100; blank = plain count)?", "")
        gcpg = ask_text(f"   support MPI ranks per GPU (cpus_per_gpu) for "
                        f"'{gname}'?", "16")
        try:
            gcpg = int(gcpg)
        except ValueError:
            gcpg = 16
        gtypes[gname] = {"exe": gexe, "gpus_per_node_type": gqual,
                         "cpus_per_gpu": gcpg}
        first = False
    if not gtypes:
        gtypes = {"default": dict(hs.DEFAULT_GPU_TYPE)}

    # --- 8) environment (modules + PATH) ----------------------------------
    print("\n--- CPU environment (loaded inside each CPU sub-job) ---")
    cpu_modules = ask_lines("8a) 'module load ...' lines for CPU runs (if any):")
    cpu_paths = ask_lines("8b) 'export PATH/LD_LIBRARY_PATH ...' lines for CPU runs:")
    print("\n--- GPU environment (loaded inside each GPU sub-job / GPU HF job) ---")
    if ask_yesno("Are the GPU environment lines the same as the CPU ones?"):
        gpu_modules, gpu_paths = list(cpu_modules), list(cpu_paths)
    else:
        gpu_modules = ask_lines("9a) 'module load ...' lines for GPU runs:")
        gpu_paths = ask_lines("9b) 'export PATH/LD_LIBRARY_PATH ...' lines for GPU runs:")

    raw = {
        "name": name,
        "sbd": {
            "exe_cpu": exe_cpu,
            "mpi_launcher_cpu": launcher_cpu,
            "mpi_launcher_gpu": launcher_gpu,
        },
        "install": install,
        "python_executable": py,
        "scheduler": {
            "use_account": use_account, "account": acct,
            "use_time": use_time, "time": time,
            "use_partition": use_partition, "partition": part,
        },
        "env": {
            "cpu": {"modules": cpu_modules, "paths": cpu_paths},
            "gpu": {"modules": gpu_modules, "paths": gpu_paths},
        },
        "gpu": {"types": gtypes},
    }
    return hs.normalize(raw)


# ---------------------------------------------------------------------------
# Submission-script generation
# ---------------------------------------------------------------------------
def _driver_lines(H):
    """The lines that run the driver, shared by :func:`submit_script` and
    :func:`submit_script_lsf`."""
    # Two ways to invoke the driver, and `install.mode` says which one this
    # site's run folders use.  The other is kept as a commented one-line switch
    # rather than deleted, because both stay supported:
    #
    #   * package -- `ewf-geom-opt`, the console script from `pip install .`.
    #     The run folder then holds inputs only, which is the recommended
    #     layout.
    #   * source  -- `python EWF-CI_Geom_Opt_HPC.py`, which needs
    #     `cp Source/*.py` into the run folder.  What every archived campaign
    #     used.
    py = hs.python_executable(H)
    lines = []
    if not hs.is_package_install(H):
        lines.append("# Flat source files: this site is configured for"
                     " 'install.mode: source',")
        lines.append("# so Source/*.py must be copied into this run folder."
                     "  -u keeps the log")
        lines.append("# complete if the job is killed.")
        lines.append(f"{py} -u EWF-CI_Geom_Opt_HPC.py --config config.yaml \\")
        lines.append("       > EWF-CI_Geom_Opt_HPC.log 2>&1")
        lines.append("")
        lines.append("# Installed-package alternative (pip install .): no"
                     " source files in the folder.")
        lines.append("# export PYTHONUNBUFFERED=1")
        lines.append(f"# {hs.console_script(H)} --config config.yaml \\")
        lines.append("#        > EWF-CI_Geom_Opt_HPC.log 2>&1")
        return lines

    # Package mode.  A console script takes no -u, so unbuffered output is
    # requested through the environment instead; without it a killed job loses
    # the tail of its log, which is the part worth reading.
    console = hs.console_script(H)
    lines.append("# Unbuffered output: a console script takes no -u.")
    lines.append("export PYTHONUNBUFFERED=1")
    lines.append("")
    if os.path.isabs(console):
        # The site pinned its environment, so the driver is addressed by full
        # path: a console script lives in the same bin/ as the interpreter that
        # owns it, which is why one env_prefix answer settles both.
        lines.append("# Installed package (pip install .), addressed by full"
                     " path so that no")
        lines.append("# activation and no PATH setup is needed.  It comes from")
        if hs.env_prefix(H):
            lines.append(f"# install.env_prefix: {hs.env_prefix(H)}")
        else:
            lines.append(f"# the environment owning this site's interpreter"
                         f" ({py}).")
        lines.append(f"{console} --config config.yaml \\")
    else:
        # No prefix and no absolute interpreter: the job inherits whatever PATH
        # the compute node gives it, so the activation has to be added by hand.
        # The commented line below puts it in the right place.
        lines.append("# Installed package (pip install .).  This site pins no"
                     " environment")
        lines.append("# (install.env_prefix is empty), so the environment"
                     " holding ewf-geom-opt")
        lines.append("# must already be active here.  Uncomment and complete:")
        lines.append('# . /path/to/conda/etc/profile.d/conda.sh   #'
                     ' <-- UPDATE')
        lines.append("# conda activate <env-with-ewf-geom-opt>     #"
                     " <-- UPDATE")
        lines.append("#")
        lines.append("# Setting install.env_prefix for this site removes the"
                     " need for both lines.")
        lines.append("ewf-geom-opt --config config.yaml \\")
    lines.append("       > EWF-CI_Geom_Opt_HPC.log 2>&1")
    lines.append("")
    lines.append("# Flat-file alternative: needs Source/*.py copied into this"
                 " folder.")
    lines.append(f"# {py} -u EWF-CI_Geom_Opt_HPC.py --config config.yaml \\")
    lines.append("#        > EWF-CI_Geom_Opt_HPC.log 2>&1")
    return lines


def submit_script_lsf(H, mode):
    """Render one ``submit_lsf_<name>_<mode>.sh`` (``#BSUB`` directives, the
    same three modes as :func:`submit_script`); submit with ``bsub < file``."""
    gpu_hf = (mode == "gpu_hf")
    gpu_env = mode in ("gpu", "gpu_hf")
    L = H["lsf"]
    mem = hs._mem_amount("200G" if gpu_hf else "100G", L["mem_unit"])
    resources = {"q": L["queue"]["gpu" if gpu_hf else "main"],
                 "n": 1,
                 "W": L["time"]["main"],
                 "R": f"rusage[mem={mem}]"}
    if gpu_hf:
        gm = hs.gmodel(H, hs.default_gpu_type(H))
        # Not shared with other jobs (a shared GPU ran out of memory on an LSF
        # cluster; the sub-jobs use the same mode).
        resources["gpu"] = ("num=1:mode=shared:j_exclusive=yes"
                            + (f":gmodel={gm}" if gm else ""))
    header = scheduler.BACKENDS["lsf"].header(
        "g_opt_ewf", "EWF-CI_Geom_Opt_HPC.lsf.out", "EWF-CI_Geom_Opt_HPC.lsf.err",
        resources)
    lines = header.splitlines()
    lines.insert(1, f"# Submit with:  bsub < submit_lsf_{H['name']}_{mode}.sh")
    lines.insert(2, f"# rusage[mem=] is in {L['mem_unit']} per {L['mem_per']}"
                    "   <-- UPDATE to your run")
    lines.append("")
    preamble = hs.env_preamble(H, gpu=gpu_env)
    if preamble:
        lines.extend(preamble)
        lines.append("")
    lines.extend(_driver_lines(H))
    return "\n".join(lines) + "\n"


def submit_script(H, mode):
    """Render one ``submit_slurm_<name>_<mode>.sh`` for ``mode`` in
    ``{'cpu', 'gpu', 'gpu_hf'}``.

    * cpu    -- everything CPU; main job on the CPU ('parent') partition.
    * gpu    -- GPU SBD sub-jobs (a config.yaml choice); the driver's main job
                still runs HF on CPU, so it stays on the CPU partition but loads
                the GPU environment.
    * gpu_hf -- HF runs on GPU in the driver process, so the main job is placed
                on the GPU partition with --gpus-per-node.
    """
    gpu_hf = (mode == "gpu_hf")
    gpu_env = mode in ("gpu", "gpu_hf")
    part_key = "gpu" if gpu_hf else "parent"
    mem = "200G" if gpu_hf else "100G"

    lines = ["#!/bin/sh", ""]
    lines.append("#SBATCH --job-name=g_opt_ewf")
    lines.append("#SBATCH --ntasks=1")
    lines.append("#SBATCH --cpus-per-task=1")
    lines.append(f"#SBATCH --mem={mem}          # <-- UPDATE to your node size")
    if hs.uses_partition(H):
        p = hs.partition(H, part_key)
        if p:
            lines.append(f"#SBATCH --partition={p}")
    if hs.uses_account(H):
        lines.append(f"#SBATCH --account={hs.account(H)}")
    if hs.uses_time(H):
        lines.append(f"#SBATCH --time={hs.time_limit(H, 'main')}")
    if gpu_hf:
        qual = hs.gpus_per_node_type(H, hs.default_gpu_type(H))
        gpn = f"{qual}:1" if qual else "1"
        lines.append(f"#SBATCH --gpus-per-node={gpn}   # <-- UPDATE GPU count for HF")
    lines.append("")

    # Slurm exports the parent job's cpus-per-task into the environment, from
    # where it overrides the -c each child job asks for.  Clearing it is
    # harmless on any site (children then use their own directives) and it is
    # a known trap on at least one, so it goes in every generated script.
    lines.append("# Slurm would otherwise export this job's cpus-per-task into"
                 " every child")
    lines.append("# job's environment, overriding the -c that job asks for.")
    lines.append("unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK")
    lines.append("")

    preamble = hs.env_preamble(H, gpu=gpu_env)
    if preamble:
        lines.extend(preamble)
        lines.append("")

    lines.extend(_driver_lines(H))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _write(path, text, executable=False):
    if os.path.exists(path):
        if not ask_yesno(f"'{os.path.basename(path)}' already exists.  Overwrite it?"):
            print(f"   skipped {os.path.basename(path)}")
            return
    with open(path, "w") as fh:
        fh.write(text)
    if executable:
        os.chmod(path, 0o755)
    print(f"   wrote {path}")


def main():
    print("=" * 75)
    print("  Custom HPC settings generator")
    print("=" * 75)
    print("Answer a few questions to describe one cluster.  This writes a")
    print("<name>_HPC_settings.yaml plus three submit_slurm_<name>_*.sh scripts")
    print("(submit_lsf_<name>_*.sh for an LSF cluster)")
    print("into the current directory; calculation_setup.py / bulk_calculations_"
          "setup.py then discover the settings file here.")

    H = collect_settings()
    name = H["name"]

    outdir = os.getcwd()
    settings_path = os.path.join(outdir, f"{name}{hs.SETTINGS_SUFFIX}")

    print("\n" + "=" * 75)
    _write(settings_path, hs.dump_settings_yaml(H))
    for mode in ("cpu", "gpu", "gpu_hf"):
        if hs.is_lsf(H):
            _write(os.path.join(outdir, f"submit_lsf_{name}_{mode}.sh"),
                   submit_script_lsf(H, mode), executable=True)
        else:
            _write(os.path.join(outdir, f"submit_slurm_{name}_{mode}.sh"),
                   submit_script(H, mode), executable=True)

    print("=" * 75)
    print("Next steps:")
    print(f"  * Review {os.path.basename(settings_path)} and the submit scripts;")
    print("    fill in any '<-- UPDATE' values (mem, GPU counts).")
    print("  * Generate a config.yaml with:  python Source/calculation_setup.py")
    print("    (run it from a directory that contains this settings file).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
