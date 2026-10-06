"""Job-scheduler back ends for the EWF workflow.

The driver (DUMP and solve waves) and the SBD / SQD solvers (their per-cycle
sub-jobs) each write a bash script per job and submit it.  Almost all of such a
script is scheduler-independent: the status-file protocol, the ``cd``, the
environment preamble and the worker command.  What depends on the scheduler is
collected here:

* the resource header at the top of the script (``#SBATCH`` lines),
* the names of the scheduler's job-id and task-count environment variables,
* the submit command and how the job id is read from its output,
* which submission errors are transient and worth a retry.

``config.yaml`` chooses the back end with the top-level key ``job_scheduler``
(not ``scheduler``, which ``hpc_settings.py`` already uses for a site's Slurm
conventions).  It defaults to ``slurm``, so configs written before this key
existed behave as before.  The chosen scheduler also names the config block that
holds the job resources and the scheduler-independent job settings
(``python_executable``, ``poll_interval``, ``preamble``, ...): ``slurm:`` or
``lsf:``.  Resource blocks are not translated between schedulers; each block is
written in its own scheduler's options.

The Slurm back end reproduces the scripts and the ``sbatch`` call that were
previously written inline at each call site.  The LSF back end writes ``#BSUB``
lines and submits with ``bsub < script`` (LSF reads embedded ``#BSUB`` options
only from standard input).
"""

import re
import sys


class Slurm:
    """Slurm: ``#SBATCH`` header, ``sbatch --parsable`` submission."""

    name = "slurm"
    label = "Slurm"
    # Key, inside a sub-job settings block (sbd.slurm / sqd.slurm), of the
    # dict of resource options.
    resources_key = "sbatch"
    directive = "#SBATCH"
    submit_hint = ("unknown flags such as --memory (use --mem), or an "
                   "unavailable partition")
    job_id_var = "SLURM_JOB_ID"
    ntasks_var = "SLURM_NTASKS"
    submit_program = "sbatch"
    # Substrings of sbatch stderr that mark a transient controller failure
    # (overload, timeouts), which the callers retry with backoff.
    transient_markers = (
        "socket timed out", "unable to contact slurm controller", "try again",
        "resource temporarily unavailable", "temporarily unavailable",
        "communication connection failure", "connection refused", "timed out",
    )

    @staticmethod
    def options(d):
        """Yield ``--key=value`` strings from a dict, recursing into ``extra``."""
        for k, v in (d or {}).items():
            if k == "extra" and isinstance(v, dict):
                for kk, vv in v.items():
                    yield f"--{kk.replace('_', '-')}={vv}"
            else:
                yield f"--{k.replace('_', '-')}={v}"

    def header(self, job_name, out, err, resources):
        """Return the script's first lines: shebang and ``#SBATCH`` directives
        for the job name, the scheduler-level stdout/stderr files and every
        entry of ``resources`` (a dict of sbatch options)."""
        return "\n".join(
            ["#!/bin/bash",
             f"#SBATCH --job-name={job_name}",
             f"#SBATCH --output={out}",
             f"#SBATCH --error={err}"]
            + [f"#SBATCH {opt}" for opt in self.options(resources)]
        )

    def submit_command(self, script_path):
        """argv that submits ``script_path``."""
        return [self.submit_program, "--parsable", script_path]

    def submit_input(self, script_path):
        """Standard input for the submit command (none: sbatch reads the file)."""
        return None

    def parse_job_id(self, stdout):
        """Job id from the submit command's stdout (``<id>[;<cluster>]``)."""
        return stdout.strip().split(";")[0]


class Lsf:
    """IBM Spectrum LSF: ``#BSUB`` header, ``bsub < script`` submission.

    Resource blocks hold ``bsub`` options without the leading dash, for
    example ``{"q": "normal", "n": 2, "W": "60", "R": "rusage[mem=4000]",
    "gpu": "num=1:mode=exclusive_process"}``; ``extra`` may hold a list of
    complete option strings that are emitted as they are.
    """

    name = "lsf"
    label = "LSF"
    resources_key = "bsub"
    directive = "#BSUB"
    submit_hint = "unknown options, or an unavailable queue"
    job_id_var = "LSB_JOBID"
    ntasks_var = "LSB_DJOB_NUMPROC"
    submit_program = "bsub"
    # These messages have not been seen on a real LSF cluster.
    transient_markers = (
        "lsf is down", "batch system daemon not responding", "try again later",
        "cannot connect to lsf", "timed out", "temporarily unavailable",
    )

    @staticmethod
    def _value(v):
        v = str(v)
        if v and not re.search(r'[\s"\'$;&|<>]', v):
            return v
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'

    @classmethod
    def options(cls, d):
        """Yield ``-key value`` strings from a dict; ``extra`` items verbatim."""
        for k, v in (d or {}).items():
            if k == "extra":
                for item in (v.values() if isinstance(v, dict) else v or []):
                    yield str(item)
            else:
                yield f"-{k} {cls._value(v)}"

    def header(self, job_name, out, err, resources):
        """Shebang and ``#BSUB`` directives: job name, stdout/stderr files
        (overwritten, as with Slurm) and every entry of ``resources``."""
        return "\n".join(
            ["#!/bin/bash",
             f"#BSUB -J {job_name}",
             f"#BSUB -oo {out}",
             f"#BSUB -eo {err}"]
            + [f"#BSUB {opt}" for opt in self.options(resources)]
        )

    def sub_job_resources(self, user, layout, exclude):
        """bsub options for an SBD / SQD sub-job: the user's ``bsub`` block
        (sbd.lsf.bsub / sqd.lsf.bsub) plus what the code derives from the
        parallel layout, which the user block cannot override:

        * ``-n``: slots = MPI ranks x OpenMP threads per rank;
        * ``span[ptile=...]`` in ``-R``: all slots on one node (GPU runs);
        * ``-gpu "num=<gpus>:mode=shared:j_exclusive=yes[:<user gpu options>]"``:
          shared among the job's own ranks (several ranks feed each GPU) but
          not with other jobs (j_exclusive; a GPU shared with another job ran
          out of memory); a user ``gpu`` entry such as
          ``gmodel=NVIDIAA100_SXM4_80GB`` is appended;
        * ``select[hname!=...]`` in ``-R``: hosts to avoid (the bad-node retry).

        The user's ``R`` string (for example ``rusage[mem=4]``) is kept and the
        derived sections are added to it.
        """
        opts = dict(user or {})
        gpu_user = ":".join(
            p for p in str(opts.pop("gpu", "") or "").split(":")
            if p and not p.startswith(("num=", "mode=", "j_exclusive=")))
        r_parts = [str(opts.pop("R", "") or "").strip()]
        per_rank = int(layout["cpus_per_task"])
        slots = int(layout["ntasks"]) * per_rank
        if "n" in opts and str(opts["n"]) != str(slots):
            print(f"[warn] bsub n={opts['n']!r} overridden -> {slots} (MPI ranks x "
                  f"threads per rank from the parallel layout).", file=sys.stderr)
        opts["n"] = slots
        if layout.get("ntasks_per_node") is not None:
            r_parts.append(f"span[ptile={int(layout['ntasks_per_node']) * per_rank}]")
        hosts = [h for h in (exclude or []) if h]
        if hosts:
            r_parts.append("select[" + " && ".join(f"hname!={h}" for h in hosts) + "]")
        r = " ".join(p for p in r_parts if p)
        if r:
            opts["R"] = r
        gpus = layout.get("gpus_per_node")
        if gpus is not None:
            # Slurm's "<type>:<n>" form carries a GPU type; LSF takes the model
            # from the user's gpu entry (gmodel=...), so only the count is used.
            ngpu = int(str(gpus).split(":")[-1])
            opts["gpu"] = (f"num={ngpu}:mode=shared:j_exclusive=yes"
                           + (f":{gpu_user}" if gpu_user else ""))
        return opts

    def submit_command(self, script_path):
        return [self.submit_program]

    def submit_input(self, script_path):
        with open(script_path) as fh:
            return fh.read()

    def parse_job_id(self, stdout):
        """Job id from ``Job <id> is submitted to queue <q>.``"""
        m = re.search(r"Job <(\d+)>", stdout)
        if not m:
            raise RuntimeError(f"cannot read a job id from bsub output: {stdout!r}")
        return m.group(1)


BACKENDS = {Slurm.name: Slurm(), Lsf.name: Lsf()}


def get(cfg):
    """Back end selected by ``cfg['job_scheduler']`` (default ``slurm``)."""
    name = str((cfg or {}).get("job_scheduler", Slurm.name)).lower()
    try:
        return BACKENDS[name]
    except KeyError:
        raise ValueError(
            f"Unknown job_scheduler {name!r} in config.yaml; expected one of "
            f"{', '.join(sorted(BACKENDS))}.") from None


def settings(cfg):
    """The config block of the chosen scheduler (``cfg['slurm']`` or
    ``cfg['lsf']``): job resources and job settings."""
    return cfg.setdefault(get(cfg).name, {})


# ---------------------------------------------------------------------------
# Node checks inside a sub-job script (scheduler-independent)
# ---------------------------------------------------------------------------
# A sub-job that finds its node unusable writes the node name (first line) and
# the reason (second line) to a marker file and exits; the driver then
# resubmits with that node excluded (``max_node_retries``).

def gpu_guard(node_marker, ngpu, timeout=120):
    """Bash lines that fail the job fast when fewer than ``ngpu`` CUDA devices
    are usable on the node.

    The SBD GPU build picks its device with ``rank % device_count``, so a job
    that sees no device dies with an integer divide-by-zero; a GPU that does
    not answer can also hang its start-up for minutes first (observed on an LSF
    cluster).  The check asks the CUDA driver itself (``cuInit`` +
    ``cuDeviceGetCount``, which honour ``CUDA_VISIBLE_DEVICES``) with a time
    limit, and logs what the node reports.  The marker's reason tells a node
    with too few devices from a CUDA driver error and from a check that timed
    out.  Without ``python3`` on the node it counts ``nvidia-smi -L``, limited
    to the devices that ``CUDA_VISIBLE_DEVICES`` names when it is set.
    """
    import shlex
    m = shlex.quote(node_marker)
    n = int(ngpu)
    t = int(timeout)
    return (
        "# --- GPU check: fail fast on a node whose GPU is not usable ----------\n"
        "echo \"node $(hostname -s) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}\"\n"
        "tmo=\n"
        "if command -v timeout >/dev/null 2>&1; then\n"
        f"    tmo=\"timeout -k 10 {t}\"\n"
        "else\n"
        "    echo \"no timeout command: the GPU check runs without a time limit\"\n"
        "fi\n"
        "$tmo nvidia-smi --query-gpu=name,index,compute_mode,memory.used,"
        "memory.total --format=csv,noheader 2>&1 || echo \"nvidia-smi failed (exit $?)\"\n"
        "ngpu_seen=0\n"
        "gpu_why=\n"
        "if command -v python3 >/dev/null 2>&1; then\n"
        "    # Last line of the output: '<device count> <reason>'.\n"
        "    gpu_out=$($tmo python3 - <<'PYEOF'\n"
        "import ctypes\n"
        "try:\n"
        "    cuda = ctypes.CDLL('libcuda.so.1')\n"
        "except OSError as e:\n"
        "    print('0 libcuda.so.1 not loadable: %s' % e)\n"
        "else:\n"
        "    n = ctypes.c_int(0)\n"
        "    rc = cuda.cuInit(0)\n"
        "    if rc == 0:\n"
        "        rc = cuda.cuDeviceGetCount(ctypes.byref(n))\n"
        "    if rc == 0:\n"
        "        print('%d ok' % n.value)\n"
        "    else:\n"
        "        print('0 CUDA driver error %d' % rc)\n"
        "PYEOF\n"
        ")\n"
        "    gpu_rc=$?\n"
        "    gpu_line=$(printf '%s\\n' \"$gpu_out\" | tail -n 1)\n"
        "    case $gpu_rc in\n"
        "        0) ngpu_seen=${gpu_line%% *}; gpu_why=${gpu_line#* } ;;\n"
        f"        124|137) gpu_why=\"GPU check timed out after {t} s\" ;;\n"
        "        *) gpu_why=\"GPU check failed (exit $gpu_rc)\" ;;\n"
        "    esac\n"
        "else\n"
        "    ngpu_seen=$($tmo nvidia-smi -L 2>/dev/null | grep -c '^GPU ') || true\n"
        "    if [ \"${CUDA_VISIBLE_DEVICES+set}\" = set ]; then\n"
        "        case \"$CUDA_VISIBLE_DEVICES\" in\n"
        "            *NoDevFiles*) ngpu_cvd=0 ;;\n"
        "            *) ngpu_cvd=$(printf '%s\\n' \"$CUDA_VISIBLE_DEVICES\" | tr ',' '\\n' | grep -c .) || true ;;\n"
        "        esac\n"
        "        [ \"${ngpu_cvd:-0}\" -lt \"${ngpu_seen:-0}\" ] && ngpu_seen=${ngpu_cvd:-0}\n"
        "    fi\n"
        "fi\n"
        "case \"$ngpu_seen\" in ''|*[!0-9]*) ngpu_seen=0 ;; esac\n"
        f"echo \"CUDA devices usable: $ngpu_seen (need {n})${{gpu_why:+, $gpu_why}}\"\n"
        f"if [ \"$ngpu_seen\" -lt {n} ]; then\n"
        f"    gpu_reason=\"CUDA saw $ngpu_seen GPU(s), need {n}\"\n"
        "    [ -n \"$gpu_why\" ] && [ \"$gpu_why\" != ok ] && gpu_reason=\"$gpu_reason: $gpu_why\"\n"
        f"    {{ hostname -s; echo \"$gpu_reason\"; }} > {m} 2>/dev/null || true\n"
        "    echo \"ERROR: node $(hostname -s): $gpu_reason.\" >&2\n"
        "    echo \"  The driver will resubmit on another node (excluding this one).\" >&2\n"
        "    exit 3\n"
        "fi\n"
    )


def read_node_marker(path):
    """``(node, reason)`` from a node marker file, or ``("", "")`` without
    one.  Markers written before the reason line existed hold only the node,
    and their reason is the missing MPI launcher."""
    try:
        with open(path) as fh:
            lines = [l.strip() for l in fh.read().splitlines() if l.strip()]
    except OSError:
        return "", ""
    if not lines:
        return "", ""
    return lines[0], (lines[1] if len(lines) > 1 else "MPI launcher not found")


def retry_note(retries, excluded, reason):
    """Text for a give-up error after bad-node retries: how many, the
    excluded nodes, and the last node's reason ('' without retries)."""
    if not retries and not reason:
        return ""
    return (" after %d bad-node retr%s (excluded %s; last node: %s)"
            % (retries, "y" if retries == 1 else "ies",
               ",".join(excluded) or "none", reason or "no marker"))
