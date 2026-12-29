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

The Slurm back end writes the ``sbatch`` call that was previously written
inline at each call site.  The LSF back end writes ``#BSUB``
lines and submits with ``bsub < script`` (LSF reads embedded ``#BSUB`` options
only from standard input).
"""

import calendar
import getpass
import os
import random
import re
import subprocess
import sys
import threading
import time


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

    # The waits ask Slurm for job states only when the settings block sets
    # 'liveness_interval' (default 0: never).  On some sites the rate of
    # squeue / sacct queries destabilised the controller, so the queries are
    # opt-in, spaced at least min_liveness_interval seconds apart (smaller
    # values are raised), jittered, backed off after a failed query, and one
    # squeue call covers every job of the user (see job_states).
    liveness_interval = 0
    min_liveness_interval = 300
    # squeue states of a job that has ended (squeue -t all lists them until
    # the controller purges the job, MinJobAge).
    ended_states = ("BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
                    "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "SPECIAL_EXIT",
                    "TIMEOUT")
    # Ends that point at the node; only these give the bad-node retry a host.
    # An out-of-memory or time-limit end says nothing about the node.
    node_fault_states = ("BOOT_FAIL", "NODE_FAIL")
    # Same as Lsf.signal_traps: Slurm sends SIGTERM at the time limit and on
    # scancel, and a shell ended by it ran its EXIT trap with $? = 0, so such a
    # job wrote DONE (reported on a Slurm cluster; reproduced locally).
    signal_traps = ('for s in HUP INT USR1 USR2 TERM XCPU ALRM VTALRM; '
                    'do trap "exit $((128 + $(kill -l $s)))" $s; done\n')
    # The sub-jobs' node checks (the GPU check before mpirun, the reason line
    # in the node marker) and counting node retries per attempt are LSF-only:
    # they have not been checked on a Slurm cluster.  They are scheduler-
    # independent (gpu_guard asks the CUDA driver, which honours
    # CUDA_VISIBLE_DEVICES; whether Slurm sets it for --gpus-per-node on a
    # given site is not checked here; the excluded hosts are rendered per back
    # end), so setting this to True enables them for Slurm; check then on a
    # Slurm cluster that a node without a usable GPU is excluded and the job
    # resubmitted.  Without the check, an SBD GPU job on a node whose GPU is not
    # usable dies with an integer divide-by-zero at rank % device_count, as
    # seen on an LSF cluster.  Slurm also keeps the original retry messages.
    node_checks = False

    def __init__(self):
        self._absent = set()     # ids missing from the last successful squeue

    @staticmethod
    def main_command(line):
        """The main command in the background, the shell waiting for it (see
        Lsf.main_command): bash runs a trap only after its foreground command
        ends."""
        return f"{line} &\nwait $!\n"

    @staticmethod
    def time_limit(resources):
        """Seconds of the ``time`` option (``extra`` included), or None.

        Slurm's forms: ``M``, ``M:S``, ``H:M:S``, ``D-H``, ``D-H:M``,
        ``D-H:M:S``; ``UNLIMITED`` / ``INFINITE`` give None."""
        r = resources or {}
        v = r.get("time")
        if v is None and isinstance(r.get("extra"), dict):
            v = r["extra"].get("time")
        if v is None or str(v).strip().upper() in ("", "UNLIMITED", "INFINITE"):
            return None
        m = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?", str(v).strip())
        if not m:
            return None
        d, a, b, c = (int(x) if x else None for x in m.groups())
        if d is not None:                       # D-H[:M[:S]]
            return ((d * 24 + a) * 60 + (b or 0)) * 60 + (c or 0)
        if c is not None:                       # H:M:S
            return (a * 60 + b) * 60 + c
        if b is not None:                       # M:S
            return a * 60 + b
        return a * 60                           # M

    def job_states(self, job_ids):
        """``{job id: (state, node, reason)}`` from one ``squeue`` call that
        lists every job of the user (``-t all``: ended jobs too, until the
        controller purges them).  An id squeue does not list in two successive
        successful calls gets state ``GONE`` (one absence may be a job that
        has just been purged, whose status write the caller's grace period
        covers anyway; two make a lag in squeue itself unlikely).  Returns
        None when squeue could not be asked, so the caller backs off."""
        ids = [str(j) for j in job_ids if j]
        if not ids:
            return {}
        try:
            proc = subprocess.run(
                ["squeue", "-h", "-t", "all", "-u", getpass.getuser(),
                 "-o", "%i|%T|%N|%r"],
                capture_output=True, text=True, timeout=60, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0:
            return None
        listed = {}
        for line in proc.stdout.splitlines():
            parts = [x.strip() for x in line.split("|")]
            if len(parts) < 2 or not parts[0].isdigit():
                continue
            node = parts[2] if len(parts) > 2 else ""
            if node in ("", "(null)", "None assigned") or "[" in node or "," in node:
                node = ""               # pending, or more than one node
            reason = parts[3] if len(parts) > 3 and parts[3] not in ("None", "(null)") else ""
            listed[parts[0]] = (parts[1].split()[0], node, reason)
        out = {j: listed[j] for j in ids if j in listed}
        absent = {j for j in ids if j not in listed}
        for j in absent & self._absent:
            out[j] = ("GONE", "", "")
        self._absent = absent
        return out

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

    # A job can end without writing its status file: LSF kills it with SIGKILL
    # (e.g. at the run limit while its host was unreachable, as observed on an
    # LSF cluster), so its EXIT trap never runs.  The waits therefore ask bjobs,
    # at most this often (seconds; the settings block's 'liveness_interval'
    # overrides it).
    liveness_interval = 300
    # Sub-job node checks and per-attempt retry counting (see Slurm.node_checks).
    node_checks = True
    min_liveness_interval = 0
    # bjobs states of a job that has ended (ZOMBI: killed, host unreachable).
    ended_states = ("DONE", "EXIT", "ZOMBI")
    # Any end gives the bad-node retry the job's host.
    node_fault_states = None
    # The job script's EXIT trap writes DONE when $? is 0, and a shell ended by
    # an untrapped signal runs that trap with $? of the last finished command
    # (0): a job LSF killed at its run limit (SIGUSR2, then SIGTERM) wrote DONE
    # on an LSF cluster.  Trapping the signals makes the shell exit with 128 +
    # signal, so the trap writes FAILED <rc>.
    signal_traps = ('for s in HUP INT USR1 USR2 TERM XCPU ALRM VTALRM; '
                    'do trap "exit $((128 + $(kill -l $s)))" $s; done\n')

    @staticmethod
    def main_command(line):
        """The main command runs in the background and the shell waits for it:
        bash runs a trap only after its foreground command ends, so a child
        that outlived LSF's terminate interval (SIGKILL follows SIGTERM) would
        take the shell down before the trap wrote FAILED.  ``wait`` returns at
        once on a trapped signal, and otherwise with the command's status."""
        return f"{line} &\nwait $!\n"

    @staticmethod
    def time_limit(resources):
        """Seconds of the ``W`` option (``[hour:]minute[/host]``), or None."""
        v = (resources or {}).get("W")
        if v is None:
            return None
        m = re.fullmatch(r"(?:(\d+):)?(\d+)", str(v).split("/")[0].strip())
        if not m:
            return None
        return (int(m.group(1) or 0) * 60 + int(m.group(2))) * 60

    def job_states(self, job_ids):
        """``{job id: (state, first execution host, exit reason)}`` from one
        ``bjobs`` call.  A job bjobs no longer knows gets state ``GONE``.  An
        id is left out when bjobs could not be asked (the next check retries)."""
        ids = [str(j) for j in job_ids if j]
        if not ids:
            return {}
        try:
            proc = subprocess.run(
                ["bjobs", "-a", "-noheader", "-o",
                 "jobid stat exec_host exit_reason delimiter='|'"] + ids,
                capture_output=True, text=True, timeout=60, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return {}
        out = {}
        for line in proc.stdout.splitlines():
            parts = [x.strip() for x in line.split("|")]
            if len(parts) < 2 or not parts[0].isdigit():
                continue
            host = parts[2] if len(parts) > 2 else ""
            host = host.split(":")[0].split("*")[-1] if host not in ("", "-") else ""
            reason = parts[3] if len(parts) > 3 and parts[3] != "-" else ""
            out[parts[0]] = (parts[1], host, reason)
        for m in re.finditer(r"Job <(\d+)> is not found", proc.stderr + proc.stdout):
            out.setdefault(m.group(1), ("GONE", "", ""))
        return out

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
# A sub-job that finds its node unusable writes the node name to a marker file
# and exits; with the node checks (LSF, ``node_checks``) a second line gives
# the reason.  The driver then resubmits with that node excluded
# (``max_node_retries``).

def gpu_guard(node_marker, ngpu, timeout=120, max_used_mib=2048):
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

    A device whose memory is already in use counts as not usable: more than
    ``max_used_mib`` MiB in use before the job starts (the check's own CUDA
    context included, about 0.5 GB) means another process holds it.  On one LSF
    cluster a process outside any LSF job held 75 GB of an H100 that LSF gave
    to a job with ``j_exclusive=yes``, and SBD ran out of GPU memory there.  The
    memory is read with ``cuMemGetInfo`` in each device's primary context; the
    ``nvidia-smi`` fallback does not check it.
    """
    import shlex
    m = shlex.quote(node_marker)
    n = int(ngpu)
    t = int(timeout)
    lim = int(max_used_mib)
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
        "    # Last line of the output: '<usable device count> <reason>'; the\n"
        "    # lines before it give each device's memory in use.\n"
        "    gpu_out=$($tmo python3 - <<'PYEOF'\n"
        "import ctypes\n"
        f"limit = {lim}\n"
        "try:\n"
        "    cuda = ctypes.CDLL('libcuda.so.1')\n"
        "except OSError as e:\n"
        "    print('0 libcuda.so.1 not loadable: %s' % e)\n"
        "else:\n"
        "    n = ctypes.c_int(0)\n"
        "    rc = cuda.cuInit(0)\n"
        "    if rc == 0:\n"
        "        rc = cuda.cuDeviceGetCount(ctypes.byref(n))\n"
        "    if rc != 0:\n"
        "        print('0 CUDA driver error %d' % rc)\n"
        "    else:\n"
        "        busy = []\n"
        "        for i in range(n.value):\n"
        "            dev = ctypes.c_int(0)\n"
        "            ctx = ctypes.c_void_p()\n"
        "            free = ctypes.c_size_t(0)\n"
        "            total = ctypes.c_size_t(0)\n"
        "            rc = cuda.cuDeviceGet(ctypes.byref(dev), i)\n"
        "            if rc == 0:\n"
        "                rc = cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev)\n"
        "            if rc == 0:\n"
        "                rc = cuda.cuCtxSetCurrent(ctx)\n"
        "                if rc == 0:\n"
        "                    rc = cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))\n"
        "                cuda.cuDevicePrimaryCtxRelease_v2(dev)\n"
        "            if rc != 0:\n"
        "                busy.append('device %d: CUDA error %d reading its memory' % (i, rc))\n"
        "                continue\n"
        "            used = (total.value - free.value) >> 20\n"
        "            print('device %d: %d of %d MiB in use' % (i, used, total.value >> 20))\n"
        "            if used > limit:\n"
        "                busy.append('device %d: %d of %d MiB already in use (limit %d)'\n"
        "                            % (i, used, total.value >> 20, limit))\n"
        "        if busy:\n"
        "            print('%d %s' % (n.value - len(busy), '; '.join(busy)))\n"
        "        else:\n"
        "            print('%d ok' % n.value)\n"
        "PYEOF\n"
        ")\n"
        "    gpu_rc=$?\n"
        "    printf '%s\\n' \"$gpu_out\" | sed '$d'\n"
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
        f"    gpu_reason=\"$ngpu_seen usable GPU(s), need {n}\"\n"
        "    [ -n \"$gpu_why\" ] && [ \"$gpu_why\" != ok ] && gpu_reason=\"$gpu_reason: $gpu_why\"\n"
        f"    {{ hostname -s; echo \"$gpu_reason\"; }} > {m} 2>/dev/null || true\n"
        "    echo \"ERROR: node $(hostname -s): $gpu_reason.\" >&2\n"
        "    echo \"  The driver will resubmit on another node (excluding this one).\" >&2\n"
        "    exit 3\n"
        "fi\n"
    )


def read_node_marker(path):
    """``(node, reason)`` from a node marker file, or ``("", "")`` without
    one.  A one-line marker (the form without node checks, i.e. Slurm, as the
    original code writes it) holds only the node; its reason is the missing MPI
    launcher."""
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


# ---------------------------------------------------------------------------
# Jobs that end without writing their status
# ---------------------------------------------------------------------------
def running_status(sched, resources):
    """The job script's line that writes ``RUNNING <id> <UTC start>`` and,
    when ``resources`` sets a time limit, ``limit=<seconds>``, from which
    :class:`LivenessCheck` finds a job that outlived its limit without writing
    its status."""
    limit = sched.time_limit(resources)
    tail = f" limit={limit}" if limit else ""
    return (f'echo "RUNNING ${{{sched.job_id_var}:-?}} $(date -u +%FT%TZ){tail}"'
            f' > "$STATUS_FILE"\n')


def status_job_id(status):
    """Job id in a ``SUBMITTED <id>`` / ``RUNNING <id> ...`` status, or ''."""
    parts = (status or "").split()
    if len(parts) > 1 and parts[0] in ("SUBMITTED", "RUNNING") and parts[1].isdigit():
        return parts[1]
    return ""


def status_limit(status):
    """``(start, limit)`` in seconds from a ``RUNNING <id> <start>
    limit=<s>`` status, or None (no limit, not running, not readable)."""
    parts = (status or "").split()
    if len(parts) < 4 or parts[0] != "RUNNING":
        return None
    limit = next((int(p[6:]) for p in parts[3:]
                  if p.startswith("limit=") and p[6:].isdigit()), 0)
    if not limit:
        return None
    try:
        t0 = calendar.timegm(time.strptime(parts[2], "%Y-%m-%dT%H:%M:%SZ"))
    except ValueError:
        return None
    return t0, limit


def status_overdue(status, now=None):
    """Seconds by which a ``RUNNING <id> <start> limit=<s>`` status is past
    its start + limit, or None (see :func:`status_limit`)."""
    sl = status_limit(status)
    if sl is None:
        return None
    return (time.time() if now is None else now) - (sl[0] + sl[1])


# Last scheduler query per back end, across every LivenessCheck of the
# process (the SQD solver waits in several threads at once).
_query_lock = threading.Lock()
_last_query = {}
_warned = set()


def _claim_query(sched):
    """True, and the time recorded, when ``sched`` may be asked now: at least
    ``min_liveness_interval`` seconds after the process last asked it."""
    with _query_lock:
        now = time.monotonic()
        last = _last_query.get(sched.name)
        if last is not None and now - last < sched.min_liveness_interval:
            return False
        _last_query[sched.name] = now
        return True


class LivenessCheck:
    """Find jobs that ended without writing their status file, and mark them
    ``FAILED lost``.

    The waits read only status files, which each job writes itself (an EXIT
    trap writes DONE / FAILED <rc>).  A job killed with SIGKILL never runs its
    trap, and the wait would last until the waiting job's own run limit.  Two
    checks find such a job:

    * Without any scheduler query: a status ``RUNNING <id> <start>
      limit=<s>`` (written when the job's resources set a time limit, see
      :func:`running_status`) past start + limit + margin becomes ``FAILED
      lost <id> OVERDUE``.  The margin is the larger of ``deadline_margin``
      (settings block, default and minimum ``min_deadline_margin`` = 3 h;
      ``null`` turns the check off) and the job's own limit, so a long job
      gets as much slack again as it asked for.  Checked at most once a
      minute.
    * By asking the scheduler, at most every ``liveness_interval`` seconds
      (LSF: default 300; Slurm: default 0, off, and at least
      ``min_liveness_interval`` = 300 when set), plus up to 20 % jitter, and
      after a failed query 2, 4 then 8 times as long.  Slurm's ``squeue`` is
      asked at most once per ``min_liveness_interval`` by the whole process.
      A job that has ended while its status still says SUBMITTED / RUNNING is
      given ``grace`` seconds for a late write, then its status becomes
      ``FAILED lost <state> [<reason>]``; when a node marker is given, the host
      is known and the end points at the node (LSF: any end; Slurm: NODE_FAIL,
      BOOT_FAIL), the marker gets the host and the reason, so the bad-node
      retry resubmits the job elsewhere.
    """

    deadline_every = 60
    # A job still RUNNING this long past its time limit is not merely late:
    # the scheduler would have ended it (and a job ended by a signal writes
    # FAILED).  Generous on purpose: marking a live job lost fails the run.
    min_deadline_margin = 3 * 3600

    def __init__(self, cfg, grace=60):
        self.sched = get(cfg)
        block = (cfg or {}).get(self.sched.name, {}) or {}
        interval = float(block.get("liveness_interval",
                                   self.sched.liveness_interval) or 0)
        floor = self.sched.min_liveness_interval
        if 0 < interval < floor:
            if self.sched.name not in _warned:
                _warned.add(self.sched.name)
                print(f"[warn] {self.sched.name}.liveness_interval={interval:g} "
                      f"raised to {floor} s: more frequent {self.sched.label} "
                      f"queries can overload its controller.", file=sys.stderr)
            interval = float(floor)
        self.interval = interval
        margin = block.get("deadline_margin", self.min_deadline_margin)
        if margin is None or margin is False:
            self.margin = None
        else:
            self.margin = float(margin)
            if self.margin < self.min_deadline_margin:
                if "deadline_margin" not in _warned:
                    _warned.add("deadline_margin")
                    print(f"[warn] deadline_margin={self.margin:g} raised to "
                          f"{self.min_deadline_margin} s.", file=sys.stderr)
                self.margin = float(self.min_deadline_margin)
        self.grace = grace
        self.backoff = 1
        self.last = self.last_deadline = time.monotonic()
        self.wait = self._jitter(self.interval)

    @staticmethod
    def _jitter(seconds):
        return seconds * random.uniform(1.0, 1.2)

    @staticmethod
    def _read(path):
        try:
            with open(path) as fh:
                return fh.read().strip()
        except OSError:
            return ""

    @staticmethod
    def _terminal(status):
        return status.startswith("DONE") or status.startswith("FAILED")

    @staticmethod
    def _say(msg, log):
        if log:
            log.info("  %s", msg)
        else:
            print(f"  {msg}")

    def _overdue(self, jobs, log):
        """Mark RUNNING jobs past start + limit + max(margin, limit)."""
        if self.margin is None or time.monotonic() - self.last_deadline < self.deadline_every:
            return []
        self.last_deadline = time.monotonic()
        marked = []
        for path, jid, _ in jobs:
            st = self._read(path)
            sl = status_limit(st)
            if sl is None:
                continue
            over = time.time() - (sl[0] + sl[1])
            if over <= max(self.margin, sl[1]):
                continue
            jid = str(jid or status_job_id(st))
            with open(path, "w") as fh:
                fh.write(f"FAILED lost {jid} OVERDUE {int(over)} s past its time limit\n")
            self._say(f"job {jid} is {int(over)} s past its time limit without "
                      f"writing its status (killed without running its EXIT "
                      f"trap, or its node failed): {path}", log)
            marked.append(path)
        return marked

    def check(self, jobs, log=None):
        """``jobs``: iterable of ``(status_path, job_id or None, node_marker
        or None)``; a missing id is read from the status file.  Returns the
        status paths marked lost in this call."""
        jobs = list(jobs)
        marked = self._overdue(jobs, log)
        if self.interval <= 0 or time.monotonic() - self.last < self.wait:
            return marked
        self.last = time.monotonic()
        pending = {}
        for path, jid, marker in jobs:
            st = self._read(path)
            if self._terminal(st):
                continue
            jid = str(jid or status_job_id(st))
            if jid:
                pending[path] = (jid, marker)
        if not pending or not _claim_query(self.sched):
            return marked
        states = self.sched.job_states([j for j, _ in pending.values()])
        if states is None:
            self.backoff = min(self.backoff * 2, 8)
            self.wait = self._jitter(self.interval * self.backoff)
            self._say(f"{self.sched.label} job query failed; next in "
                      f"{self.wait:.0f} s", log)
            return marked
        self.backoff = 1
        self.wait = self._jitter(self.interval)
        ended = {p: (j, m) + states[j] for p, (j, m) in pending.items()
                 if j in states and states[j][0] in
                 tuple(self.sched.ended_states) + ("GONE",)}
        if not ended:
            return marked
        time.sleep(self.grace)       # a status write may still be in flight
        faults = self.sched.node_fault_states
        for path, (jid, marker, state, host, reason) in ended.items():
            if self._terminal(self._read(path)):
                continue
            why = f"{self.sched.label} {state}" + (f", {reason}" if reason else "")
            with open(path, "w") as fh:
                fh.write(f"FAILED lost {jid} {state}"
                         + (f" {reason}" if reason else "") + "\n")
            if marker and host and (faults is None or state in faults):
                with open(marker, "w") as fh:
                    fh.write(f"{host}\njob ended without writing its status ({why})\n")
            self._say(f"job {jid} ended without writing its status ({why}"
                      + (f", host {host}" if host else "") + f"): {path}", log)
            marked.append(path)
        return marked
