"""HPC site definitions for the EWF workflow.

A single cluster's Slurm/environment quirks (SBD executables, MPI launchers,
whether it uses ``--account`` / ``--time`` / ``--partition``, per-job-type
partitions and time limits, and the CPU/GPU module + PATH setup) are captured in
a ``<name>_HPC_settings.yaml`` file.  ``Utilities/hpc_settings_setup.py``
generates one interactively; ``calculation_setup.py`` and
``bulk_calculations_setup.py`` discover the ``*_HPC_settings.yaml`` files in the
working directory and let the user pick which cluster to target, then this
module's render helpers turn the chosen settings into the ``config.yaml`` Slurm
blocks and the ``submit_slurm_*`` scripts.

This replaces the previously hardcoded ``CCF`` / ``MSU`` constants; those two
sites are shipped as example settings files generated from :data:`CCF_PRESET`
and :data:`MSU_PRESET`.

Schema (all keys optional except ``name``; missing keys fall back to
:data:`DEFAULTS`)::

    name: MyHPC
    job_scheduler: slurm                # slurm (default) | lsf -- see below
    sbd:
      exe_cpu                           # SBD CPU-build binary path
      mpi_launcher_cpu / mpi_launcher_gpu
      mpi_flavor: ""                    # openmpi | mpich | "" (driver default)
      omp_threads: 1                    # sbd_omp_threads of GPU configs (CPU: 1)
    install:
      mode: package                     # package (pip install) | source (Source/*.py)
      env_prefix: ""                    # env holding ewf-geom-opt (package mode)
    python_executable: python           # explicit interpreter for sub-jobs
    scheduler:
      use_account / account
      use_time   / time:      {main, dump, fci, parent, sbd}
      use_partition / partition: {dump, fci, parent, gpu}
    env:
      cpu: {modules: [...], paths: [...]}
      gpu: {modules: [...], paths: [...]}
    gpu:
      types:                            # one or more GPU models
        a100:
          exe: /path/to/diag_a100       # SBD GPU-build binary for this model
          gpus_per_node_type: "a100"    # "" -> --gpus-per-node=<n>; "a100" -> a100:<n>
          cpus_per_gpu: 16              # support MPI ranks per GPU
        v100:
          exe: /path/to/diag_v100
          gpus_per_node_type: "v100"
          cpus_per_gpu: 8

A site whose scheduler is LSF sets ``job_scheduler: lsf`` and an ``lsf`` block
instead of using ``scheduler`` (which holds the Slurm conventions)::

    job_scheduler: lsf
    lsf:
      queue:   {main, dump, fci, parent, gpu}   # bsub -q per job category
      time:    {main, dump, fci, parent, sbd}   # bsub -W: minutes or "[hour:]minute"
      mem_per: host                             # rusage[mem=] is per host | slot
      mem_unit: GB                              # the site's LSF_UNIT_FOR_LIMITS
      sub_job_mem: 8                            # rusage[mem=] of each SBD sub-job
    gpu:
      types:
        a100:
          exe: /path/to/diag
          gmodel: NVIDIAA100_SXM4_80GB          # -gpu "gmodel=..." (blank: any)
          cpus_per_gpu: 4

``install`` records HOW a run folder on this cluster reaches the driver, which
is what decides the invocation line of the generated submit scripts:

  * ``mode: package`` -- ``pip install ewf-geom-opt``; the run folder holds only
    inputs, and the driver is the ``ewf-geom-opt`` console script.  Give
    ``env_prefix``, the conda/venv prefix that holds it (the directory whose
    ``bin/`` has ``ewf-geom-opt``).  A console script lives in the same ``bin/``
    as the interpreter that owns it, so an explicit prefix makes BOTH the driver
    and ``python_executable`` absolute, and no ``conda activate`` is needed
    anywhere.  ``env_prefix`` therefore DERIVES ``python_executable`` as
    ``<env_prefix>/bin/python``, overriding any value set alongside it.
  * ``mode: source`` -- ``cp Source/*.py`` into the run folder and invoke
    ``python EWF-CI_Geom_Opt_HPC.py``.  ``python_executable`` is then asked for
    directly and used as given.

Leaving ``env_prefix`` empty keeps the pre-``install`` behaviour: the console
script is emitted unqualified and the environment must already be active when
the job starts.

``mem_per`` follows the cluster's ``RESOURCE_RESERVE_PER_TASK`` (``bparams
-a``): ``N``, LSF's default, reserves ``rusage[mem=]`` per host (``host``; jobs
the templates keep on one host request the whole job's memory), ``Y`` per slot
(``slot``; the job's memory is divided over its slots).  ``job`` is read as
``host``.

Paths may use shell variables (``$HOME/...``): they are written unquoted into
the job scripts, which expand them on the compute node.

Category meanings:
  * time.main   -- the top-level EWF driver job (the submit_slurm_* script)
  * time.dump / partition.dump   -- the fragment integral/cluster DUMP wave
  * time.fci  / partition.fci    -- light per-fragment solves (FCI / plain SCI)
  * time.parent / partition.parent -- the SCI_SBD / SQD orchestrator solve jobs
                                       AND their CPU-based child SBD sub-jobs
  * time.sbd    -- the child SBD sub-jobs
  * partition.gpu -- any GPU-enabled work (GPU HF and GPU SBD sub-jobs)
"""

import glob
import os
import re

import yaml

TIME_KEYS = ("main", "dump", "fci", "parent", "sbd")
PARTITION_KEYS = ("dump", "fci", "parent", "gpu")
QUEUE_KEYS = ("main", "dump", "fci", "parent", "gpu")
JOB_SCHEDULERS = ("slurm", "lsf")
INSTALL_MODES = ("package", "source")

SETTINGS_GLOB = "*_HPC_settings.yaml"
SETTINGS_SUFFIX = "_HPC_settings.yaml"


# ---------------------------------------------------------------------------
# Defaults / normalization
# ---------------------------------------------------------------------------
DEFAULT_GPU_TYPE = {"exe": "/path/to/diag_gpu", "gpus_per_node_type": "",
                    "cpus_per_gpu": 16}

DEFAULTS = {
    "name": "",
    "job_scheduler": "slurm",
    "sbd": {
        "exe_cpu": "/path/to/diag_cpu",
        "mpi_launcher_cpu": "mpirun",
        "mpi_launcher_gpu": "mpirun",
        "mpi_flavor": "",
        "omp_threads": 1,
    },
    "install": {"mode": "package", "env_prefix": ""},
    "python_executable": "python",
    "scheduler": {
        "use_account": False,
        "account": "",
        "use_time": False,
        "time": {k: "12:00:00" for k in TIME_KEYS},
        "use_partition": True,
        "partition": {k: "" for k in PARTITION_KEYS},
    },
    "env": {
        "cpu": {"modules": [], "paths": []},
        "gpu": {"modules": [], "paths": []},
    },
    "gpu": {"types": {"default": dict(DEFAULT_GPU_TYPE)}},
}

# Defaults of the ``lsf`` block, used only when ``job_scheduler`` is lsf.
LSF_DEFAULTS = {
    "queue": {k: "normal" for k in QUEUE_KEYS},
    "time": {"main": 1440, "dump": 60, "fci": 60, "parent": 1440, "sbd": 60},
    "mem_per": "host",
    "mem_unit": "GB",
    "sub_job_mem": 8,
}


def _lsf_time(v):
    """A ``bsub -W`` value: minutes (int) or an ``[hour:]minute`` string."""
    if isinstance(v, int) or str(v).strip().isdigit():
        return int(v)
    v = str(v).strip()
    if not re.fullmatch(r"\d+:\d{1,2}", v):
        raise ValueError(f"lsf.time values must be minutes or '[hour:]minute'; got {v!r}")
    return v


def _merge(base, override):
    """Recursive dict merge (override wins); lists/scalars replace wholesale."""
    out = {}
    for key, dval in base.items():
        if key in override and isinstance(dval, dict) and isinstance(override[key], dict):
            out[key] = _merge(dval, override[key])
        elif key in override and override[key] is not None:
            out[key] = override[key]
        else:
            out[key] = dval.copy() if isinstance(dval, dict) else (
                list(dval) if isinstance(dval, list) else dval)
    # Carry over any extra keys the user added that are not in the skeleton.
    for key, oval in override.items():
        if key not in out:
            out[key] = oval
    return out


def normalize(raw):
    """Fill a raw settings dict with :data:`DEFAULTS` and coerce types."""
    if not isinstance(raw, dict):
        raise ValueError("HPC settings must be a mapping")
    H = _merge(DEFAULTS, raw)
    sch = H["scheduler"]
    for flag in ("use_account", "use_time", "use_partition"):
        sch[flag] = bool(sch[flag])
    # Ensure every time / partition key exists.
    sch["time"] = {k: str(sch["time"].get(k, "12:00:00")) for k in TIME_KEYS}
    sch["partition"] = {k: str(sch["partition"].get(k, "")) for k in PARTITION_KEYS}
    for proc in ("cpu", "gpu"):
        e = H["env"].setdefault(proc, {})
        e["modules"] = [str(x) for x in (e.get("modules") or [])]
        e["paths"] = [str(x) for x in (e.get("paths") or [])]
    # GPU models: {name: {exe, gpus_per_node_type, cpus_per_gpu}}.  Read the
    # user's ``gpu.types`` from the RAW input (replace, don't deep-merge, so the
    # skeleton's placeholder 'default' entry does not leak in alongside real
    # models); guarantee at least one type exists.
    raw_gpu = raw.get("gpu") if isinstance(raw.get("gpu"), dict) else {}
    gtypes = raw_gpu.get("types")
    if not isinstance(gtypes, dict) or not gtypes:
        gtypes = {"default": dict(DEFAULT_GPU_TYPE)}
    norm_types = {}
    for tname, tconf in gtypes.items():
        tconf = tconf or {}
        norm_types[str(tname)] = {
            "exe": str(tconf.get("exe", DEFAULT_GPU_TYPE["exe"])),
            "gpus_per_node_type": str(tconf.get("gpus_per_node_type", "") or ""),
            "cpus_per_gpu": int(tconf.get("cpus_per_gpu", DEFAULT_GPU_TYPE["cpus_per_gpu"])),
        }
    H["gpu"] = {"types": norm_types}
    H["python_executable"] = str(H.get("python_executable") or "python")
    # How a run folder reaches the driver.  In package mode an explicit
    # env_prefix DERIVES python_executable, so that one answer makes both the
    # console script and the sub-job interpreter absolute and nothing anywhere
    # depends on an activated shell.  It therefore overrides a python_executable
    # given alongside it -- two independent answers that must agree is exactly
    # the trap this block exists to close.
    inst = H.get("install") if isinstance(H.get("install"), dict) else {}
    mode = str(inst.get("mode") or "package").lower()
    if mode not in INSTALL_MODES:
        raise ValueError(f"install.mode must be one of {', '.join(INSTALL_MODES)}; "
                         f"got {mode!r}")
    prefix = str(inst.get("env_prefix") or "").strip()
    if len(prefix) > 1:
        prefix = prefix.rstrip("/")
    if mode == "source":
        # A source-mode run folder has no console script, so a prefix would
        # only be a second, silently-unused answer.
        prefix = ""
    H["install"] = {"mode": mode, "env_prefix": prefix}
    if prefix:
        H["python_executable"] = os.path.join(prefix, "bin", "python")
    js = str(H.get("job_scheduler") or "slurm").lower()
    if js not in JOB_SCHEDULERS:
        raise ValueError(f"job_scheduler must be one of {', '.join(JOB_SCHEDULERS)}; "
                         f"got {js!r}")
    H["job_scheduler"] = js
    H["sbd"]["mpi_flavor"] = str(H["sbd"].get("mpi_flavor") or "")
    H["sbd"]["omp_threads"] = int(H["sbd"].get("omp_threads") or 1)
    if js == "lsf":
        raw_lsf = raw.get("lsf") if isinstance(raw.get("lsf"), dict) else {}
        L = _merge(LSF_DEFAULTS, raw_lsf)
        L["queue"] = {k: str(L["queue"].get(k, "normal") or "") for k in QUEUE_KEYS}
        L["time"] = {k: _lsf_time(L["time"].get(k, LSF_DEFAULTS["time"][k]))
                     for k in TIME_KEYS}
        L["mem_per"] = {"job": "host"}.get(str(L["mem_per"]).lower(),
                                           str(L["mem_per"]).lower())
        if L["mem_per"] not in ("host", "slot"):
            raise ValueError("lsf.mem_per must be 'host' or 'slot'")
        L["mem_unit"] = str(L["mem_unit"]).upper()
        if L["mem_unit"] not in ("KB", "MB", "GB", "TB"):
            raise ValueError("lsf.mem_unit must be KB, MB, GB or TB")
        L["sub_job_mem"] = int(L["sub_job_mem"])
        H["lsf"] = L
        for tname, tconf in gtypes.items():
            norm_types[str(tname)]["gmodel"] = str((tconf or {}).get("gmodel", "") or "")
    else:
        # Slurm sites keep the original schema (no new keys unless set).
        H.pop("lsf", None)
        H.pop("job_scheduler")
        if not H["sbd"]["mpi_flavor"]:
            H["sbd"].pop("mpi_flavor")
        if H["sbd"]["omp_threads"] == 1:
            H["sbd"].pop("omp_threads")
    return H


def load(path):
    """Load and normalize one ``*_HPC_settings.yaml`` file."""
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh) or {}
    H = normalize(raw)
    if not H.get("name"):
        # Fall back to the filename stem so a nameless file is still usable.
        base = os.path.basename(path)
        if base.endswith(SETTINGS_SUFFIX):
            base = base[: -len(SETTINGS_SUFFIX)]
        H["name"] = base
    return H


def discover(directories):
    """Find ``*_HPC_settings.yaml`` files across ``directories``.

    Returns a list of ``(label, path)`` in stable order, de-duplicated by
    resolved path.  ``label`` is the settings' ``name`` field (or filename
    stem); duplicate labels are disambiguated with the containing directory.
    """
    if isinstance(directories, str):
        directories = [directories]
    seen_paths = set()
    raw = []  # (label, path)
    for d in directories:
        for path in sorted(glob.glob(os.path.join(d, SETTINGS_GLOB))):
            rp = os.path.realpath(path)
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            try:
                H = load(path)
                label = H["name"]
            except Exception:
                base = os.path.basename(path)
                label = base[: -len(SETTINGS_SUFFIX)] if base.endswith(
                    SETTINGS_SUFFIX) else base
            raw.append((label, path))
    # Disambiguate duplicate labels by parent-directory name.
    counts = {}
    for label, _ in raw:
        counts[label] = counts.get(label, 0) + 1
    out = []
    for label, path in raw:
        if counts[label] > 1:
            parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
            out.append((f"{label} ({parent})", path))
        else:
            out.append((label, path))
    return out


# ---------------------------------------------------------------------------
# Accessors
# ---------------------------------------------------------------------------
def job_scheduler(H):
    """``'slurm'`` or ``'lsf'``: the back end the generated configs use."""
    return H.get("job_scheduler", "slurm") or "slurm"


def is_lsf(H):
    return job_scheduler(H) == "lsf"


def mpi_flavor(H):
    """``sbd.mpi_flavor`` for the configs, or '' to keep the driver default."""
    return H["sbd"].get("mpi_flavor", "") or ""


def sbd_omp_threads(H):
    """OpenMP threads per SBD rank written into GPU configs (default 1; CPU
    configs keep 1)."""
    return int(H["sbd"].get("omp_threads", 1) or 1)


def gmodel(H, gpu_type=None):
    """LSF ``-gpu gmodel=`` value of a GPU model ('' = any model)."""
    return _gpu_type_conf(H, gpu_type).get("gmodel", "") or ""


def python_executable(H):
    return H.get("python_executable", "python") or "python"


def install_mode(H):
    """``'package'`` (pip install + console script) or ``'source'``
    (``Source/*.py`` copied into the run folder)."""
    inst = H.get("install") or {}
    return inst.get("mode", "package") or "package"


def is_package_install(H):
    return install_mode(H) == "package"


def env_prefix(H):
    """The environment prefix holding ``ewf-geom-opt``, or '' if unset."""
    inst = H.get("install") or {}
    return inst.get("env_prefix", "") or ""


def console_script(H, name="ewf-geom-opt"):
    """Path the submit scripts use to invoke a console script of the package.

    An explicit ``install.env_prefix`` gives ``<prefix>/bin/<name>``.  Failing
    that, an ABSOLUTE ``python_executable`` still pins the environment -- a
    console script is installed into the same ``bin/`` as the interpreter that
    owns it -- so its directory is used.  Otherwise the bare name is returned
    and the caller must note that the environment has to be active already.
    """
    prefix = env_prefix(H)
    if prefix:
        return os.path.join(prefix, "bin", name)
    py = python_executable(H)
    if os.path.isabs(py):
        return os.path.join(os.path.dirname(py), name)
    return name


def gpu_type_names(H):
    """Ordered list of GPU-model names defined for this site."""
    return list(H["gpu"]["types"].keys())


def default_gpu_type(H):
    """First GPU-model name (used when a run does not specify one)."""
    names = gpu_type_names(H)
    return names[0] if names else None


def _gpu_type_conf(H, gpu_type):
    types = H["gpu"]["types"]
    name = gpu_type if (gpu_type in types) else default_gpu_type(H)
    return types.get(name, DEFAULT_GPU_TYPE)


def sbd_exe(H, gpu, gpu_type=None):
    if gpu:
        return _gpu_type_conf(H, gpu_type)["exe"]
    return H["sbd"]["exe_cpu"]


def mpi_launcher(H, gpu):
    return H["sbd"]["mpi_launcher_gpu" if gpu else "mpi_launcher_cpu"]


def gpus_per_node_type(H, gpu_type=None):
    return _gpu_type_conf(H, gpu_type).get("gpus_per_node_type", "") or ""


def cpus_per_gpu(H, gpu_type=None, default=16):
    return int(_gpu_type_conf(H, gpu_type).get("cpus_per_gpu", default))


def uses_partition(H):
    return bool(H["scheduler"]["use_partition"])


def uses_account(H):
    return bool(H["scheduler"]["use_account"])


def uses_time(H):
    return bool(H["scheduler"]["use_time"])


def account(H):
    return H["scheduler"].get("account", "")


def partition(H, key):
    return H["scheduler"]["partition"].get(key, "")


def time_limit(H, key):
    return H["scheduler"]["time"].get(key, "")


# ---------------------------------------------------------------------------
# Render helpers
# ---------------------------------------------------------------------------
def sbatch_lines(H, indent, partition_key, time_key, ntasks=None, mem=None):
    """Render the placement/limit lines of one ``#SBATCH``-equivalent YAML block.

    Emits, in order and only when the site uses them: ``partition`` (from
    ``partition[partition_key]``), ``account``, ``ntasks``, ``mem``, ``time``
    (from ``time[time_key]``).  ``ntasks`` is omitted (None) for the SBD
    sub-job block, whose task count is auto-derived by the driver.
    """
    pad = " " * indent
    sch = H["scheduler"]
    out = []
    if sch["use_partition"] and partition_key:
        part = sch["partition"].get(partition_key, "")
        if part:
            out.append(f"{pad}partition: {part}")
    if sch["use_account"]:
        out.append(f"{pad}account: {sch['account']}      # <-- UPDATE if needed")
    if ntasks is not None:
        out.append(f"{pad}ntasks: {ntasks}")
    if mem is not None:
        out.append(f"{pad}mem: {mem}")
    if sch["use_time"] and time_key:
        t = sch["time"].get(time_key, "")
        if t:
            out.append(f"{pad}time: '{t}'")
    return out


def _mem_amount(mem, unit):
    """Convert a Slurm-style size (``'100G'``, ``'500M'``, ``'1T'``) to a number
    in the LSF unit ``unit`` (KB / MB / GB / TB), rounded up."""
    m = str(mem).strip().upper()
    scale = {"K": 1, "M": 1024, "G": 1024 ** 2, "T": 1024 ** 3}
    num, suffix = (m[:-1], m[-1]) if m[-1:] in scale else (m, "M")
    kb = float(num) * scale[suffix]
    per = scale[{"KB": "K", "MB": "M", "GB": "G", "TB": "T"}.get(unit, "G")]
    return max(1, -(-int(kb) // per))


def bsub_lines(H, indent, queue_key, time_key, ntasks=None, mem=None,
               gpu_type=None, sub_job=False):
    """Render one LSF resource block (``bsub`` options without the dash) for
    an ``lsf:`` block of config.yaml.

    ``mem`` is the whole job's memory as in the Slurm templates (e.g.
    ``'100G'``); it is converted to the site's unit and, when ``mem_per`` is
    ``slot``, divided over the ``ntasks`` slots.  A sub-job block
    (``sub_job=True``) has no ``n`` (the driver derives it from the layout)
    and asks ``sub_job_mem`` per host or slot; with ``gpu_type`` it also emits
    the GPU model.  Multi-slot jobs stay on one host (``span[hosts=1]``); the
    driver adds ``span[ptile=..]`` to sub-jobs itself.
    """
    pad = " " * indent
    L = H["lsf"]
    out = []
    q = L["queue"].get(queue_key, "")
    if q:
        out.append(f"{pad}q: {q}")
    if ntasks is not None:
        out.append(f"{pad}n: {ntasks}")
    if time_key:
        out.append(f"{pad}W: {L['time'][time_key]}")
    if sub_job:
        out.append(f'{pad}R: "rusage[mem={L["sub_job_mem"]}]"'
                   f"   # {L['mem_unit']} per {L['mem_per']}")
    elif mem is not None:
        amount = _mem_amount(mem, L["mem_unit"])
        slots = int(ntasks or 1)
        if L["mem_per"] == "slot":
            amount = -(-amount // slots)
        span = " span[hosts=1]" if slots > 1 else ""
        out.append(f'{pad}R: "rusage[mem={amount}]{span}"'
                   f"   # {L['mem_unit']} per {L['mem_per']}")
    gm = gmodel(H, gpu_type) if gpu_type is not None else ""
    if gm:
        out.append(f'{pad}gpu: "gmodel={gm}"')
    return out


def resource_lines(H, indent, partition_key, time_key, ntasks=None, mem=None,
                   gpu_type=None, sub_job=False):
    """The resource block of one job for the site's scheduler: Slurm
    ``sbatch`` keys (:func:`sbatch_lines`) or LSF ``bsub`` options
    (:func:`bsub_lines`; the partition key names the queue category)."""
    if is_lsf(H):
        return bsub_lines(H, indent, partition_key, time_key, ntasks=ntasks,
                          mem=mem, gpu_type=gpu_type, sub_job=sub_job)
    return sbatch_lines(H, indent, partition_key, time_key, ntasks=ntasks, mem=mem)


def env_preamble(H, gpu):
    """The module-load + PATH-export lines for the CPU or GPU environment."""
    e = H["env"]["gpu" if gpu else "cpu"]
    return list(e.get("modules", [])) + list(e.get("paths", []))


# ---------------------------------------------------------------------------
# YAML serialization (used by the generator and to ship the presets)
# ---------------------------------------------------------------------------
def dump_settings_yaml(H):
    """Serialize a (normalized) settings dict to a commented YAML string."""
    header = (
        "# ==========================================================================\n"
        f"# HPC site definition for '{H.get('name', '')}'\n"
        "# Generated by Utilities/hpc_settings_setup.py; consumed by\n"
        "# calculation_setup.py / bulk_calculations_setup.py to render config.yaml\n"
        "# and the submit_slurm_* scripts.  Edit paths / partitions / accounts /\n"
        "# time limits / modules to match your cluster; keys are documented in\n"
        "# Source/hpc_settings.py.\n"
        "# ==========================================================================\n"
    )
    if is_lsf(H):
        # The Slurm conventions (scheduler, --gpus-per-node type) do not apply.
        H = dict(H)
        H.pop("scheduler", None)
        H["gpu"] = {"types": {
            name: {k: v for k, v in conf.items() if k != "gpus_per_node_type"}
            for name, conf in H["gpu"]["types"].items()}}
    body = yaml.safe_dump(H, sort_keys=False, default_flow_style=False, width=4096)
    return header + body


# ---------------------------------------------------------------------------
# Built-in presets (shipped as example CCF_/MSU_ settings files)
# ---------------------------------------------------------------------------
# The December 2026 shared SBD deployment under
# /mnt/isilon/w_ccls/merzklab/Softwares.  Everything SBD needs -- MPICH,
# OpenBLAS and the compilers it was built against -- lives in one conda
# environment there, so both the CPU and the GPU preamble reduce to putting
# $SBDENV on PATH and LD_LIBRARY_PATH.  The build itself and the reasoning
# behind each option are in Documentation/INSTALL_SBD.md.
_CCF_SHARED = "/mnt/isilon/w_ccls/merzklab/Softwares"
_CCF_SBDENV = f"{_CCF_SHARED}/miniforge3/envs/sbd"
_CCF_SBD_APP = "apps/chemistry_tpb_selected_basis_diagonalization/diag"

# Shared by both preambles.  `module purge` first because the login shell's
# default modules bring an MPI that shadows $SBDENV's, and the unset list
# clears the compiler/MPI variables those modules export -- they survive
# `module purge` and make SBD link against the wrong libraries.
_CCF_SBD_ENV_LINES = [
    "unset CPATH CPATH_modshare MPI_HOME MPI_RUN LD_RUN_PATH LD_RUN_PATH_modshare",
    f'export SBDENV="{_CCF_SBDENV}"',
    'export PATH="$SBDENV/bin:$PATH"',
    'export LD_LIBRARY_PATH="$SBDENV/lib:$LD_LIBRARY_PATH"',
]

CCF_PRESET = {
    "name": "CCF",
    "sbd": {
        "exe_cpu": f"{_CCF_SHARED}/sbd/build_cpu/{_CCF_SBD_APP}",
        "mpi_launcher_cpu": f"{_CCF_SBDENV}/bin/mpirun",
        "mpi_launcher_gpu": f"{_CCF_SBDENV}/bin/mpirun",
        # MPICH/hydra takes env vars as '-env VAR val'; the OpenMPI default
        # '-x VAR=val' makes it exit with "unrecognized argument x".
        "mpi_flavor": "mpich",
    },
    "python_executable": "python",
    "scheduler": {
        "use_account": False,
        "account": "",
        "use_time": False,
        "time": {"main": "24:00:00", "dump": "12:00:00", "fci": "12:00:00",
                 "parent": "24:00:00", "sbd": "12:00:00"},
        "use_partition": True,
        "partition": {"dump": "defq", "fci": "defq", "parent": "defq",
                      "gpu": "merzk-a100"},
    },
    "env": {
        "cpu": {
            "modules": [
                "module purge",
                "module load slurm/slurm/23.11.10 boost/1.85.0",
            ],
            # No HYDRA_LAUNCHER here: hydra may legitimately launch through
            # Slurm when a CPU batch's cpus_per_batch ranks span more than one
            # node.  Add 'export HYDRA_LAUNCHER=fork' if they all fit on one.
            "paths": list(_CCF_SBD_ENV_LINES),
        },
        "gpu": {
            "modules": [
                "module purge",
                # nvidia/hpc_sdk supplies libcudanvhpc and libcudart.so.12 at
                # run time.  Do NOT load cuda12.3/toolkit here: the GPU build
                # is compiled -gpu=cuda12.9 against the nodes' 525 driver, and
                # a cuda/*/compat path on LD_LIBRARY_PATH makes it fail with
                # "unsupported display driver / cuda driver combination".
                "module load slurm/slurm/23.11.10 nvidia/hpc_sdk/2025/25.9 boost/1.85.0",
            ],
            "paths": _CCF_SBD_ENV_LINES + [
                # Each GPU batch runs its ranks on one node; letting hydra go
                # through srun from inside an allocation fails with
                # "execvp error on file srun".
                "export HYDRA_LAUNCHER=fork",
            ],
        },
    },
    "gpu": {"types": {
        "default": {
            "exe": f"{_CCF_SHARED}/sbd/build_gpu_sep/{_CCF_SBD_APP}",
            "gpus_per_node_type": "",
            # 1 GPU x 8 ranks is the footprint the December 2026 mem:separate
            # build was verified with; the generator turns 8 into the 2/2/2
            # rank split that build requires (a wrong split segfaults it).
            "cpus_per_gpu": 8,
        },
    }},
}

MSU_PRESET = {
    "name": "MSU",
    "sbd": {
        "exe_cpu": "/mnt/home/lizhen6/SBD_Solver/executable/diag",
        "mpi_launcher_cpu": "/mnt/home/lizhen6/mpich/bin/mpirun",
        "mpi_launcher_gpu": "/mnt/home/lizhen6/mpich/bin/mpirun",
    },
    "python_executable": "/mnt/home/k0095864/.conda/envs/ewf/bin/python3.1",
    "scheduler": {
        "use_account": True,
        "account": "merzjrke",
        "use_time": True,
        "time": {"main": "12:00:00", "dump": "12:00:00", "fci": "12:00:00",
                 "parent": "12:00:00", "sbd": "12:00:00"},
        "use_partition": False,
        "partition": {"dump": "", "fci": "", "parent": "", "gpu": ""},
    },
    "env": {
        "cpu": {
            "modules": [
                "module purge",
                "module load powertools GCCcore/13.3.0 LLVM/18.1.8-GCCcore-13.3.0"
                " OpenBLAS/0.3.27-GCC-13.3.0 CUDA/12.9.1",
            ],
            "paths": ['export PATH="/mnt/home/lizhen6/mpich/bin:$PATH"'],
        },
        "gpu": {
            "modules": [
                "module purge",
                "module load powertools GCCcore/13.3.0 LLVM/18.1.8-GCCcore-13.3.0"
                " OpenBLAS/0.3.27-GCC-13.3.0 CUDA/12.9.1",
            ],
            "paths": ['export PATH="/mnt/home/lizhen6/mpich/bin:$PATH"'],
        },
    },
    "gpu": {"types": {
        "a100": {
            "exe": "/mnt/home/lizhen6/sbd/apps/chemistry_tpb_selected_basis_diagonalization/diag",
            "gpus_per_node_type": "a100",
            "cpus_per_gpu": 16,
        },
        "v100": {
            "exe": "/mnt/home/lizhen6/sbd/apps/chemistry_v100_tpb_selected_basis_diagonalization/diag",
            "gpus_per_node_type": "v100",
            "cpus_per_gpu": 8,
        },
    }},
}

PRESETS = {"CCF": CCF_PRESET, "MSU": MSU_PRESET}
