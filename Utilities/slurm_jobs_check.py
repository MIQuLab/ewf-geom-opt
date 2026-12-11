#!/usr/bin/env python
"""
slurm_jobs_check.py -- post-mortem job diagnostics (Slurm ``seff``, or the LSF
job report) for the EWF geometry optimization workflow.
=========================================================================

The EWF-CI driver spawns scheduler jobs on several nested layers, which makes
memory orchestration hard to reason about by hand.  This tool discovers every
job's on-disk artifacts under the workflow's working directory, collects each
job's state, exit code and peak memory vs. request (``seff`` under Slurm, the
LSF job report under LSF), and reports the failures with an *explained*
reason -- in particular out-of-memory, which is the usual culprit in a
multi-layer run.

Scheduler
---------
The scheduler is, in order of precedence: ``--scheduler slurm|lsf``; the
top-level ``job_scheduler`` key of ``--config`` (default ``slurm``, as in the
driver); the directives of the discovered job scripts (``#BSUB`` -> LSF,
``#SBATCH`` -> Slurm); else Slurm.  The file names of the jobs' artifacts are
the same under both schedulers (``slurm.out`` / ``slurm.err`` for the sub-jobs
too).

Job layers (see EWF-CI_Geom_Opt_HPC.py / external_sci.py)
--------------------------------------------------------
* **DUMP wave**  -- one job per fragment, in
  ``<workdir>/jobs_fragments_production/frag_dump_<NNN>.{sh,out,err,status}``
  (job name ``ewf_dump_<NNN>``).
* **SOLVE wave** -- one job per fragment, in
  ``<workdir>/jobs_ci_calculations/frag_<label>_<NNN>.{sh,out,err,status}``
  (job name ``ewf_<label>_<NNN>``; ``label`` is ``solve`` in multi-solver mode
  or the solver name in single-solver mode).  The chosen solver -- and hence
  which ``slurm.<SOLVER>`` memory block was requested -- is read from the
  script's ``--solver`` argument.
* **SBD sub-jobs** -- for ``SCI_SBD`` fragments, one job per SCI growth cycle,
  in ``<workdir>/sci_sbd_scratch_<FFF>/iter_<CCC>/{sbd_job.sh,sbd_job.status,
  slurm.out,slurm.err}`` (job name ``sbd_iter_<CCC>``).
* **SQD sub-jobs** -- for ``SQD`` fragments, one job per SBD batch and one
  final ext-SQD job:

  - ``<workdir>/sqd_scratch_<FFF>/iter_<CCC>/batch_<BBB>/sbd_job.{sh,status}``
    (job name ``sqd_i<CCC>_b<BBB>_batch_<BBB>``) -- ``n_batches`` per SQD
    recovery iteration, all submitted in parallel.
  - ``<workdir>/sqd_scratch_<FFF>/ext_sqd_iter/sbd_job.{sh,status}``
    (job name ``sqd_extsqd_ext_sqd_iter``) -- one final ext-SQD job that
    augments the recovered subspace with PyCI single excitations and runs
    SBD with ``--rdm 1`` to obtain the per-fragment 1- and 2-RDMs.

  Both SQD sub-job kinds use the same ``sqd.slurm.sbatch.mem`` knob
  (``sqd.lsf.bsub.R`` under LSF).

Under geometry optimisation every wave/sub-job lives inside ``step_<NNN>/``.

Resolving the Slurm JobID (Slurm)
---------------------------------
The per-job ``.status`` file holds the JobID only while the job is queued
(``SUBMITTED <jid>``) or running (``RUNNING <jid> ...``); on completion the
driver's EXIT trap overwrites it with ``DONE`` / ``FAILED <rc>``, losing the
id.  For completed jobs the id is therefore recovered from ``sacct`` by job
name, disambiguated by submit time vs. the artifact's mtime (job names are not
unique for SBD sub-jobs across fragments/steps).  ``seff <jobid>`` then yields
the per-job memory/state report.

The LSF job report (LSF)
------------------------
LSF appends its job report to the job's ``.out`` file when the job ends
(``Subject: Job <id>: <name> ... Done|Exited``).  The report gives the job id,
the hosts, the start and end times, ``Successfully completed.`` or ``Exited
with exit code N.``, a ``TERM_*`` termination reason (``TERM_MEMLIMIT``,
``TERM_RUNLIMIT``, ``TERM_OWNER``, ...) and a resource usage summary (``Max
Memory``, ``Total Requested Memory``, ``Run time``), so most failures are
explained without any scheduler query.  The echoed job script inside the
report is skipped.  ``bjobs -a`` (then ``bhist -l``) is asked only for a job
whose ``.out`` holds no report of its current attempt and whose id is still in
the status file (``SUBMITTED <id>`` / ``RUNNING <id> ...``): queued, running,
or ended without writing its status.  Records whose job name differs from the
script's are ignored (LSF job ids are reused).

``TERM_RUNLIMIT`` is not always a too-short limit: ``-W`` is wall-clock time,
and the time the execution host is unreachable (LSF state ``UNKWN``) counts
against it.  For such a job ``bhist -l`` is asked for its UNKWN time; a run
time below 90% of the script's ``-W``, or UNKWN time of at least 10% of it, is
reported as ``HOST_LOST`` instead of ``TIMEOUT``.  A job whose status file
still says ``SUBMITTED`` / ``RUNNING`` although LSF says it ended is flagged
as having ended without writing its status, and one whose status file says
``DONE`` although LSF says it exited as written by a job script whose EXIT
trap ran after a signal (scripts without signal traps write DONE then).

``rusage[mem=]`` is in ``LSF_UNIT_FOR_LIMITS``; whether it counts per slot or
per job depends on the cluster's ``RESOURCE_RESERVE_PER_TASK``, so the report's
``Total Requested Memory`` is used as the request.

Node checks (LSF)
-----------------
An SBD / SQD sub-job that finds its node unusable (no MPI launcher, or fewer
usable CUDA devices than requested; see ``scheduler.gpu_guard``) writes the
node (line 1) and the reason (line 2) to ``mpirun_missing.node`` next to its
status file and fails; the driver then resubmits it with that node excluded
(``select[hname!=...]`` in the script).  A failed job with such a marker is
reported as ``BAD_NODE`` with the node, the reason and the hosts its script
excluded.

Usage
-----
    python slurm_jobs_check.py --workdir jobs_EWF
    python slurm_jobs_check.py --config config.yaml      # derive workdir
    python slurm_jobs_check.py --workdir jobs_EWF --all   # also list OK jobs
    python slurm_jobs_check.py --workdir jobs_EWF --json report.json
    python slurm_jobs_check.py --workdir jobs_EWF --scheduler lsf

Only the Python standard library is required (plus ``seff``/``sacct`` on PATH
under Slurm; ``bjobs``/``bhist`` under LSF, only for jobs without a report).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime

# --- layer / config-knob mapping ------------------------------------------
# Which config.yaml memory knob sizes each layer -- used in the OOM advice so
# the report points straight at the value to raise.
_MEM_KNOB = {
    "dump":           "slurm.dump.mem",
    "solve:FCI":      "slurm.FCI.mem",
    "solve:SCI":      "slurm.SCI.mem",
    "solve:SCI_SBD":  "slurm.SCI_SBD.mem  (outer orchestrator job)",
    "solve:SQD":      "slurm.SQD.mem  (outer orchestrator job)",
    "sbd":            "sbd.slurm.sbatch.mem  (per-cycle SBD diagonalisation)",
    "sqd:batch":      "sqd.slurm.sbatch.mem  (per-batch SBD diagonalisation)",
    "sqd:extsqd":     "sqd.slurm.sbatch.mem  (final ext-SQD SBD diagonalisation)",
}

# The same under LSF: the config block of each layer (``R`` holds the
# ``rusage[mem=]`` request, ``W`` the run limit).
_LSF_BLOCK = {
    "dump":   ("lsf.dump", ""),
    "solve":  ("lsf.{solver}", "  (outer orchestrator job)"),
    "sbd":    ("sbd.lsf.bsub", "  (per-cycle SBD diagonalisation)"),
    "sqd:batch":  ("sqd.lsf.bsub", "  (per-batch SBD diagonalisation)"),
    "sqd:extsqd": ("sqd.lsf.bsub", "  (final ext-SQD SBD diagonalisation)"),
    "sqd":    ("sqd.lsf.bsub", ""),
}
_SCHEDULERS = ("slurm", "lsf")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class Job:
    layer: str                      # 'dump' | 'solve' | 'sbd' | 'sqd'
    step: str = ""                  # 'step_000' or '' (single-point)
    frag: str = ""                  # fragment index (zero-padded) or ''
    cycle: str = ""                 # SBD growth cycle / SQD iter+batch / 'ext_sqd' / ''
    solver: str = ""                # FCI / SCI / SCI_SBD / SQD / batch / extsqd
    name: str = ""                  # Slurm --job-name                  # Slurm --job-name
    status_path: str = ""
    sh_path: str = ""
    out_path: str = ""
    err_path: str = ""
    status_state: str = ""          # SUBMITTED / RUNNING / DONE / FAILED
    status_rc: str = ""             # rc string for FAILED
    inline_jobid: str = ""          # jobid still present in the .status file
    anchor_epoch: float = 0.0       # mtime of the .status file (time anchor)
    # filled in later:
    jobid: str = ""
    jobid_source: str = ""
    seff_text: str = ""
    seff_state: str = ""
    exit_code: int = None
    mem_used_b: float = None
    mem_req_b: float = None
    mem_eff_pct: float = None
    verdict: str = ""               # OK / OOM / TIMEOUT / FAILED / NODE_FAIL / ...
    reason: str = ""
    # LSF only (dropped from the Slurm JSON report):
    lsf_state: str = ""             # DONE / EXIT (report), or a bjobs STAT
    lsf_source: str = ""            # 'report' (.out file) / 'bjobs' / 'bhist'
    term_reason: str = ""           # 'TERM_MEMLIMIT: job killed after ...'
    signal: str = ""                # 'Killed' from 'Exited with signal termination'
    hosts: str = ""                 # execution host(s)
    start_time: str = ""
    end_time: str = ""
    run_time_s: float = None
    unkwn_s: float = None           # bhist: time the host was unreachable
    w_limit_s: float = None         # -W of the job script, in seconds
    excluded_hosts: str = ""        # select[hname!=...] in the job script
    bad_node: str = ""              # mpirun_missing.node, line 1
    bad_node_reason: str = ""       # mpirun_missing.node, line 2

    def key(self):
        return f"{self.layer}:{self.solver}" if self.solver else self.layer

    def label(self):
        bits = []
        if self.step:
            bits.append(self.step)
        bits.append(self.layer)
        if self.frag != "":
            bits.append(f"frag {self.frag}")
        if self.cycle != "":
            bits.append(f"cycle {self.cycle}")
        if self.solver:
            bits.append(self.solver)
        return " / ".join(bits)


_LSF_FIELDS = ("lsf_state", "lsf_source", "term_reason", "signal", "hosts",
               "start_time", "end_time", "run_time_s", "unkwn_s", "w_limit_s",
               "excluded_hosts",
               "bad_node", "bad_node_reason")


@dataclass
class SacctRow:
    jobid: str
    name: str
    state: str
    submit_epoch: float = None
    exitcode: str = ""


# ---------------------------------------------------------------------------
# Memory string helpers
# ---------------------------------------------------------------------------
_MEM_RE = re.compile(r"([\d.]+)\s*([KMGTP]?)i?B", re.I)
_UNIT = {"": 1, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, "P": 1e15}


def parse_mem(s):
    """'9.80 GB' / '100000 MB' / '10G' -> bytes (float), or None."""
    if not s:
        return None
    m = _MEM_RE.search(s.strip())
    if not m:
        # bare unit-less like sacct '10Gn' handled by the regex; fall through
        return None
    return float(m.group(1)) * _UNIT.get(m.group(2).upper(), 1)


def fmt_mem(b):
    if b is None:
        return "?"
    for unit, div in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if b >= div:
            return f"{b / div:.1f} {unit}"
    return f"{b:.0f} B"


# ---------------------------------------------------------------------------
# Discovery: walk the workdir for job artifacts
# ---------------------------------------------------------------------------
def _read_text(path):
    try:
        with open(path) as fh:
            return fh.read()
    except OSError:
        return ""


def _job_name_from_sh(sh_path):
    text = _read_text(sh_path)
    m = (re.search(r"#SBATCH\s+--job-name=(\S+)", text)
         or re.search(r"^#BSUB\s+-J\s+(\S+)", text, re.M))
    return m.group(1) if m else ""


def _solver_from_sh(sh_path):
    """The solve-wave script records the resolved solver as ``--solver X``
    (multi-solver mode).  Returns the solver name or ''."""
    m = re.search(r"--solver\s+(\S+)", _read_text(sh_path))
    return m.group(1) if m else ""


def _parse_status(text):
    """Return (state, rc_or_jobid). state in SUBMITTED/RUNNING/DONE/FAILED."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    parts = line.split()
    if not parts:
        return "", ""
    return parts[0], (parts[1] if len(parts) > 1 else "")


def _step_of(path, workdir):
    m = re.search(r"(^|/)(step_\d+)(/|$)", path[len(workdir):])
    return m.group(2) if m else ""


def discover_jobs(workdir):
    jobs = []
    for root, _dirs, files in os.walk(workdir):
        for fn in files:
            if not (fn.endswith(".status")):
                continue
            spath = os.path.join(root, fn)
            step = _step_of(spath, os.path.abspath(workdir))
            text = _read_text(spath)
            state, extra = _parse_status(text)
            try:
                anchor = os.path.getmtime(spath)
            except OSError:
                anchor = 0.0

            inline = extra if state in ("SUBMITTED", "RUNNING") and extra.isdigit() else ""
            rc = extra if state == "FAILED" else ""

            # --- DUMP wave -------------------------------------------------
            m = re.match(r"frag_dump_(\d+)\.status$", fn)
            if "jobs_fragments_production" in root and m:
                sh = spath[:-7] + ".sh"
                jobs.append(Job(
                    layer="dump", step=step, frag=m.group(1),
                    name=_job_name_from_sh(sh), status_path=spath, sh_path=sh,
                    out_path=spath[:-7] + ".out", err_path=spath[:-7] + ".err",
                    status_state=state, status_rc=rc, inline_jobid=inline,
                    anchor_epoch=anchor))
                continue

            # --- SOLVE wave ------------------------------------------------
            m = re.match(r"frag_([A-Za-z_]+?)_(\d+)\.status$", fn)
            if "jobs_ci_calculations" in root and m:
                sh = spath[:-7] + ".sh"
                solver = _solver_from_sh(sh) or m.group(1).upper()
                jobs.append(Job(
                    layer="solve", step=step, frag=m.group(2), solver=solver,
                    name=_job_name_from_sh(sh), status_path=spath, sh_path=sh,
                    out_path=spath[:-7] + ".out", err_path=spath[:-7] + ".err",
                    status_state=state, status_rc=rc, inline_jobid=inline,
                    anchor_epoch=anchor))
                continue

            # --- SBD sub-job ----------------------------------------------
            if fn == "sbd_job.status":
                # Disambiguate SCI_SBD vs SQD by the scratch-dir parent.
                if "sqd_scratch_" in root:
                    fm = re.search(r"sqd_scratch_(\d+)", root)
                    sh = os.path.join(root, "sbd_job.sh")
                    if "ext_sqd_iter" in root:
                        # Final ext-SQD job: one per fragment.
                        jobs.append(Job(
                            layer="sqd", step=step,
                            frag=fm.group(1) if fm else "",
                            cycle="ext_sqd",
                            solver="extsqd",
                            name=_job_name_from_sh(sh), status_path=spath,
                            sh_path=sh,
                            out_path=os.path.join(root, "slurm.out"),
                            err_path=os.path.join(root, "slurm.err"),
                            status_state=state, status_rc=rc,
                            inline_jobid=inline, anchor_epoch=anchor))
                    else:
                        # Per-batch SBD job inside an SQD iteration.
                        cm = re.search(r"iter_(\d+)", root)
                        bm = re.search(r"batch_(\d+)", root)
                        cycle = ""
                        if cm and bm:
                            cycle = f"iter_{cm.group(1)}/batch_{bm.group(1)}"
                        elif cm:
                            cycle = f"iter_{cm.group(1)}"
                        jobs.append(Job(
                            layer="sqd", step=step,
                            frag=fm.group(1) if fm else "",
                            cycle=cycle,
                            solver="batch",
                            name=_job_name_from_sh(sh), status_path=spath,
                            sh_path=sh,
                            out_path=os.path.join(root, "slurm.out"),
                            err_path=os.path.join(root, "slurm.err"),
                            status_state=state, status_rc=rc,
                            inline_jobid=inline, anchor_epoch=anchor))
                    continue
                # Legacy / SCI_SBD path.
                fm = re.search(r"sci_sbd_scratch_(\d+)", root)
                cm = re.search(r"iter_(\d+)", root)
                sh = os.path.join(root, "sbd_job.sh")
                jobs.append(Job(
                    layer="sbd", step=step,
                    frag=fm.group(1) if fm else "",
                    cycle=cm.group(1) if cm else "",
                    solver="SCI_SBD",
                    name=_job_name_from_sh(sh), status_path=spath, sh_path=sh,
                    out_path=os.path.join(root, "slurm.out"),
                    err_path=os.path.join(root, "slurm.err"),
                    status_state=state, status_rc=rc, inline_jobid=inline,
                    anchor_epoch=anchor))
                continue
    # stable ordering for the report
    jobs.sort(key=lambda j: (j.step, j.layer, j.frag, j.cycle))
    return jobs


# ---------------------------------------------------------------------------
# sacct: resolve JobIDs by name (+ submit-time disambiguation)
# ---------------------------------------------------------------------------
def _parse_submit(s):
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S").timestamp()
    except (ValueError, TypeError):
        return None


def sacct_rows(names, user, since):
    """Bulk ``sacct -X`` query for the given job names; one row per allocation."""
    if not names or not shutil.which("sacct"):
        return {}
    cmd = ["sacct", "-X", "-n", "-P",
           "--format=JobIDRaw,JobName,State,Submit,ExitCode",
           "--name=" + ",".join(sorted(names))]
    if user:
        cmd += ["-u", user]
    if since:
        cmd += ["-S", since]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=120).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"[warn] sacct query failed: {exc}", file=sys.stderr)
        return {}
    by_name = defaultdict(list)
    for ln in out.splitlines():
        f = ln.split("|")
        if len(f) < 5:
            continue
        jobid, name, state, submit, exitcode = f[:5]
        by_name[name].append(SacctRow(
            jobid=jobid, name=name, state=state.split()[0] if state else "",
            submit_epoch=_parse_submit(submit), exitcode=exitcode))
    return by_name


def resolve_jobid(job, by_name):
    if job.inline_jobid:
        return job.inline_jobid, "status-file"
    cands = by_name.get(job.name, [])
    if not cands:
        return "", ""
    if len(cands) == 1:
        return cands[0].jobid, "sacct(name)"
    # disambiguate by submit time closest to the artifact mtime
    anchor = job.anchor_epoch or 0.0
    best = min(cands, key=lambda r: abs((r.submit_epoch or anchor) - anchor))
    src = "sacct(name+time)"
    # flag if the second-best is suspiciously close (ambiguous)
    return best.jobid, src


# ---------------------------------------------------------------------------
# seff per job
# ---------------------------------------------------------------------------
def run_seff(jobid):
    if not shutil.which("seff"):
        return ""
    try:
        p = subprocess.run(["seff", str(jobid)], capture_output=True,
                           text=True, timeout=60)
        return p.stdout
    except (subprocess.SubprocessError, OSError):
        return ""


def parse_seff(text):
    state, exitc, used, req, eff = "", None, None, None, None
    m = re.search(r"State:\s*([A-Z_]+)(?:.*?exit code\s*(\d+))?", text)
    if m:
        state = m.group(1)
        if m.group(2) is not None:
            exitc = int(m.group(2))
    m = re.search(r"Memory Utilized:\s*([\d.]+\s*[KMGTP]?i?B)", text, re.I)
    if m:
        used = parse_mem(m.group(1))
    m = re.search(r"Memory Efficiency:\s*([\d.]+)%\s*of\s*([\d.]+\s*[KMGTP]?i?B)",
                  text, re.I)
    if m:
        eff = float(m.group(1))
        req = parse_mem(m.group(2))
    return state, exitc, used, req, eff


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def classify(job):
    """Set job.verdict / job.reason from seff (preferred) + on-disk status."""
    st = job.seff_state
    ec = job.exit_code
    eff = job.mem_eff_pct

    # Jobs still in flight (id came from the status file, seff says nothing).
    if not st and job.status_state in ("SUBMITTED", "RUNNING"):
        job.verdict = job.status_state
        job.reason = ("job still queued" if job.status_state == "SUBMITTED"
                      else "job still running")
        return
    if st in ("RUNNING", "PENDING", "REQUEUED"):
        job.verdict = st
        job.reason = "job still in progress"
        return

    # No seff data (seff/sacct unavailable, or JobID unresolved): fall back to
    # the on-disk status.  DONE means the worker's EXIT trap saw rc=0.
    if not st and job.status_state == "DONE":
        job.verdict = "OK"
        job.reason = "completed (on-disk status; seff/sacct unavailable)"
        return

    if st == "OUT_OF_MEMORY":
        job.verdict = "OOM"
        job.reason = _oom_reason(job)
        return
    if st == "TIMEOUT":
        job.verdict = "TIMEOUT"
        job.reason = "exceeded the Slurm wall-time limit (raise `time` for this layer)"
        return
    if st == "COMPLETED" and (ec in (0, None)):
        job.verdict = "OK"
        job.reason = ""
        return
    if st in ("NODE_FAIL", "BOOT_FAIL"):
        job.verdict = st
        job.reason = "infrastructure/node failure (not a workflow bug; resubmit)"
        return
    if st == "CANCELLED":
        job.verdict = "CANCELLED"
        job.reason = "job was cancelled (scancel, or killed by the controller)"
        return

    # FAILED / nonzero exit, or only the on-disk status is available.
    rc = ec
    if rc is None and job.status_rc.isdigit():
        rc = int(job.status_rc)
    # exit 137 = 128+SIGKILL(9): almost always cgroup OOM-kill (sometimes timeout)
    if rc == 137 or (eff is not None and eff >= 95.0):
        job.verdict = "OOM"
        job.reason = _oom_reason(job, likely=(st != "OUT_OF_MEMORY"))
        return
    if rc == 124:  # common timeout exit
        job.verdict = "TIMEOUT"
        job.reason = "process killed at the time limit (exit 124)"
        return
    if st in ("FAILED", "") and rc not in (0, None):
        job.verdict = "FAILED"
        job.reason = (f"worker exited with non-zero code {rc}; inspect the "
                      f".err log for the Python traceback")
        return
    # Could not determine -> surface what we have.
    job.verdict = st or job.status_state or "UNKNOWN"
    job.reason = "could not classify; inspect logs"


def _oom_reason(job, likely=False):
    knob = (_MEM_KNOB.get(job.key())
            or _MEM_KNOB.get(job.layer, "the relevant slurm.* mem"))
    used = fmt_mem(job.mem_used_b)
    req = fmt_mem(job.mem_req_b)
    eff = f" ({job.mem_eff_pct:.0f}% of request)" if job.mem_eff_pct else ""
    lead = "likely ran out of memory" if likely else "ran out of memory"
    detail = ""
    if job.mem_used_b is not None or job.mem_req_b is not None:
        detail = f": used {used} of {req} requested{eff}"
    extra = ""
    if job.layer == "sbd":
        extra = ("  NOTE: this is an inner SBD diagonalisation job -- its memory "
                 "is sized by sbd.slurm.sbatch.mem, NOT the outer SCI_SBD block.")
    elif job.layer == "sqd":
        kind = ("per-batch SBD" if job.solver == "batch"
                else "final ext-SQD SBD" if job.solver == "extsqd"
                else "SQD sub-job")
        extra = (f"  NOTE: this is a {kind} job inside an SQD fragment -- its "
                 f"memory is sized by sqd.slurm.sbatch.mem, NOT the outer SQD "
                 f"orchestrator (slurm.SQD.mem).")
    return f"{lead}{detail}.  -> raise {knob} in config.yaml.{extra}"


# ---------------------------------------------------------------------------
# LSF: the job report in the .out file, bjobs / bhist when there is none
# ---------------------------------------------------------------------------
_LSF_DATE = "%a %b %d %H:%M:%S %Y"
# LSF states of a job that has not ended.
_LSF_QUEUED = ("PEND", "PSUSP", "WAIT", "PROV")
_LSF_ACTIVE = ("RUN", "USUSP", "SSUSP", "UNKWN", "ZOMBI")


def _lsf_hosts(s):
    """'<8*hostA>, <4*hostB>' or 'hostA:hostA:hostB' -> 'hostA,hostB'."""
    names = re.findall(r"<(?:\d+\*)?([^<>]+)>", s) or re.split(r"[\s:]+", s)
    out = []
    for h in names:
        h = re.sub(r"^\d+\*", "", h.strip())
        if h and h not in out:
            out.append(h)
    return ",".join(out)


def parse_lsf_report(text):
    """Fields of the last LSF job report in an ``.out`` file, or None.

    The echoed job script ('Your job looked like:' up to the next line of
    dashes) is dropped first, so nothing in the script is read as a result.
    """
    starts = [m.start() for m in re.finditer(r"^Sender: LSF System", text, re.M)]
    if not starts:
        return None
    rep = text[starts[-1]:]
    rep = re.sub(r"Your job looked like:\s*^-{20,}$.*?^-{20,}$", "", rep,
                 count=1, flags=re.S | re.M)
    r = {"jobid": "", "name": "", "state": "", "exit_code": None, "signal": "",
         "term": "", "hosts": "", "start": "", "end": "", "run_s": None,
         "mem_used_b": None, "mem_req_b": None, "unkwn_s": None}
    m = re.search(r"^Subject: Job (\d+): <([^>]*)> in cluster <[^>]*> (\w+)",
                  rep, re.M)
    if m:
        r["jobid"], r["name"] = m.group(1), m.group(2)
        r["state"] = {"Done": "DONE", "Exited": "EXIT"}.get(m.group(3),
                                                            m.group(3).upper())
    m = re.search(r"executed on host\(s\) (.*?), in queue", rep)
    if m:
        r["hosts"] = _lsf_hosts(m.group(1))
    m = re.search(r"^Started at (.+)$", rep, re.M)
    if m:
        r["start"] = m.group(1).strip()
    m = re.search(r"^Terminated at (.+)$", rep, re.M)
    if m:
        r["end"] = m.group(1).strip()
    if re.search(r"^Successfully completed\.", rep, re.M):
        r["exit_code"] = 0
    m = re.search(r"^Exited with exit code (\d+)", rep, re.M)
    if m:
        r["exit_code"] = int(m.group(1))
    m = re.search(r"^Exited with signal termination: (.+?)\.?\s*$", rep, re.M)
    if m:
        r["signal"] = m.group(1)
    m = re.search(r"^(TERM_\w+:.*?)\s*$", rep, re.M)
    if m:
        r["term"] = m.group(1)
    m = re.search(r"^\s*Max Memory :\s*(.+)$", rep, re.M)
    if m:
        r["mem_used_b"] = parse_mem(m.group(1))
    m = re.search(r"^\s*Total Requested Memory :\s*(.+)$", rep, re.M)
    if m:
        r["mem_req_b"] = parse_mem(m.group(1))
    m = re.search(r"^\s*Run time :\s*([\d.]+)\s*sec", rep, re.M)
    if m:
        r["run_s"] = float(m.group(1))
    return r


_BJOBS_FIELDS = ("jobid job_name stat exit_code exit_reason max_mem run_time "
                 "exec_host start_time finish_time")


def lsf_bjobs(jobid):
    """``bjobs -a -o ... -json <id>`` -> report-like dict, or None."""
    if not shutil.which("bjobs"):
        return None
    try:
        out = subprocess.run(["bjobs", "-a", "-o", _BJOBS_FIELDS, "-json",
                              str(jobid)], capture_output=True, text=True,
                             timeout=60).stdout
        recs = json.loads(out).get("RECORDS") or []
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        print(f"[warn] bjobs query failed for job {jobid}: {exc}",
              file=sys.stderr)
        return None
    if not recs or recs[0].get("ERROR") or not recs[0].get("STAT"):
        return None
    rec = recs[0]
    ec = rec.get("EXIT_CODE", "")
    run = re.match(r"([\d.]+)", rec.get("RUN_TIME", "") or "")
    stat = rec.get("STAT", "")
    return {"jobid": rec.get("JOBID", ""), "name": rec.get("JOB_NAME", ""),
            "state": stat,
            "exit_code": int(ec) if ec.isdigit() else (0 if stat == "DONE" else None),
            "signal": "", "term": rec.get("EXIT_REASON", "") or "",
            "hosts": _lsf_hosts(rec.get("EXEC_HOST", "") or ""),
            "start": rec.get("START_TIME", "") or "",
            "end": (rec.get("FINISH_TIME", "") or "").rstrip(" LEXA"),
            "run_s": float(run.group(1)) if run else None,
            "mem_used_b": parse_mem(rec.get("MAX_MEM", "")), "mem_req_b": None,
            "unkwn_s": None}


def lsf_bhist(jobid, user, name=None):
    """``bhist -l -u <user> <id>`` -> report-like dict, or None (for a job
    that bjobs no longer knows).

    LSF reuses job ids, and ``bhist -l`` lists every job it knows with the id
    (other users' too, despite ``-u``; seen on one LSF cluster), one record per
    job between dashed lines.  The record whose job name is ``name`` is used;
    without a name, the record of ``user``; without either, the record only
    when it is the only one with the id.  Another job's record is never used."""
    if not shutil.which("bhist"):
        return None
    cmd = ["bhist", "-l"] + (["-u", user] if user else []) + [str(jobid)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=120).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"[warn] bhist query failed for job {jobid}: {exc}",
              file=sys.stderr)
        return None
    # LSF wraps long lines at a fixed width with an indented continuation.
    records = [re.sub(r"\n {20,}", "", rec)
               for rec in re.split(r"\n-{10,}\n", out)]
    # (A wrap at the space before "User" removes that space: allow none.)
    heads = [(rec, re.search(r"Job <(\d+)>,\s*Job Name <([^>]*)>,\s*User <([^>]*)>", rec))
             for rec in records]
    heads = [(rec, m) for rec, m in heads if m and m.group(1) == str(jobid)]
    if name:
        pick = [rec for rec, m in heads if m.group(2) == name]
    elif user:
        pick = [rec for rec, m in heads if m.group(3) == user]
    else:
        pick = [rec for rec, _ in heads] if len(heads) == 1 else []
    if not pick:
        return None
    text = pick[-1]
    m = re.search(r"Job <(\d+)>, Job Name <([^>]*)>", text)
    r = {"jobid": m.group(1), "name": m.group(2), "state": "",
         "exit_code": None, "signal": "", "term": "", "hosts": "",
         "start": "", "end": "", "run_s": None, "mem_used_b": None,
         "mem_req_b": None, "unkwn_s": None}
    m = re.search(r"Exited with exit code (\d+)", text)
    if m:
        r["state"], r["exit_code"] = "EXIT", int(m.group(1))
    elif re.search(r"Done successfully", text):
        r["state"], r["exit_code"] = "DONE", 0
    elif re.search(r": Exited", text):
        r["state"] = "EXIT"
    elif re.search(r": (Starting|Running)", text):
        r["state"] = "RUN"
    elif re.search(r": Submitted", text):
        r["state"] = "PEND"
    m = re.search(r"(TERM_\w+:[^;.]*)", text)
    if m:
        r["term"] = m.group(1).strip()
    m = re.search(r"Dispatched \d+ Task\(s\) on Host\(s\) ((?:<[^>]*>\s*)+)", text)
    if m:
        r["hosts"] = _lsf_hosts(m.group(1))
    m = re.search(r"MAX MEM:\s*([\d.]+\s*[KMGTP]?bytes)", text, re.I)
    if m:
        r["mem_used_b"] = parse_mem(m.group(1))
    # Time per state:  PEND PSUSP RUN USUSP SSUSP UNKWN TOTAL  / one value row.
    m = re.search(r"^\s*(PEND\s+PSUSP\s+RUN\b.*?)\s*\n\s*([\d\s]+?)\s*$",
                  text, re.M)
    if m:
        times = dict(zip(m.group(1).split(), m.group(2).split()))
        if times.get("RUN", "").isdigit():
            r["run_s"] = float(times["RUN"])
        if times.get("UNKWN", "").isdigit():
            r["unkwn_s"] = float(times["UNKWN"])
    return r


def _excluded_hosts(sh_path):
    """Hosts the job script excludes (``select[hname!=...]`` in ``-R``)."""
    hosts = []
    for line in _read_text(sh_path).splitlines():
        if line.startswith("#BSUB"):
            for h in re.findall(r"hname\s*!=\s*([\w.\-]+)", line):
                if h not in hosts:
                    hosts.append(h)
    return ",".join(hosts)


def _w_limit_s(sh_path):
    """``#BSUB -W [hours:]minutes[/host]`` of the job script, in seconds."""
    m = re.search(r"^#BSUB\s+-W\s+[\"']?(?:(\d+):)?(\d+)", _read_text(sh_path),
                  re.M)
    if not m:
        return None
    return 3600.0 * int(m.group(1) or 0) + 60.0 * int(m.group(2))


def lsf_collect(job, user):
    """Fill the LSF fields of ``job``: the report of its current attempt in
    the ``.out`` file, else bjobs / bhist when the status file still holds
    the job id.  Returns the number of scheduler queries made (0 or 1)."""
    job.excluded_hosts = _excluded_hosts(job.sh_path)
    job.w_limit_s = _w_limit_s(job.sh_path)
    marker = os.path.join(os.path.dirname(job.status_path), "mpirun_missing.node")
    if job.layer in ("sbd", "sqd"):
        lines = [l.strip() for l in _read_text(marker).splitlines() if l.strip()]
        if lines:
            job.bad_node = lines[0]
            job.bad_node_reason = lines[1] if len(lines) > 1 else "MPI launcher not found"

    rep = parse_lsf_report(_read_text(job.out_path))
    # A job writes DONE / FAILED before LSF appends its report, so while the
    # status file says SUBMITTED / RUNNING a report belongs to an earlier
    # attempt (a bad-node resubmission) -- unless it names the status file's
    # job id (a job that ended without writing its status).
    if (rep and job.status_state in ("SUBMITTED", "RUNNING")
            and rep["jobid"] != job.inline_jobid):
        rep = None
    queries = 0
    if rep:
        job.lsf_source = "report"
    elif job.inline_jobid:
        queries = 1
        rep = lsf_bjobs(job.inline_jobid)
        job.lsf_source = "bjobs"
        if rep is None:
            rep = lsf_bhist(job.inline_jobid, user, job.name)
            job.lsf_source = "bhist"
        if rep and job.name and rep["name"] and rep["name"] != job.name:
            rep = None              # a reused id: another job
        if rep is None:
            job.lsf_source = ""
    if not rep:
        job.jobid = job.inline_jobid
        job.jobid_source = "status-file" if job.inline_jobid else ""
        return queries
    job.jobid = rep["jobid"] or job.inline_jobid
    job.jobid_source = job.lsf_source
    job.lsf_state = rep["state"]
    job.exit_code = rep["exit_code"]
    job.signal = rep["signal"]
    job.term_reason = rep["term"]
    job.hosts = rep["hosts"]
    job.start_time, job.end_time = rep["start"], rep["end"]
    job.run_time_s = rep["run_s"]
    job.mem_used_b, job.mem_req_b = rep["mem_used_b"], rep["mem_req_b"]
    if job.mem_used_b is not None and job.mem_req_b:
        job.mem_eff_pct = 100.0 * job.mem_used_b / job.mem_req_b
    job.unkwn_s = rep.get("unkwn_s")
    # A run limit is wall-clock time, and time with the host unreachable
    # (LSF state UNKWN) counts against it: ask bhist how long that was.
    if job.term_reason.startswith("TERM_RUNLIMIT") and job.unkwn_s is None:
        queries += 1
        h = lsf_bhist(job.jobid, user, job.name)
        if h and (not job.name or not h["name"] or h["name"] == job.name):
            job.unkwn_s = h.get("unkwn_s")
            if job.run_time_s is None:
                job.run_time_s = h.get("run_s")
    return queries


def _lsf_knob(job, option):
    """'<block>.<option>' of the job's layer, e.g. 'sbd.lsf.bsub.R'."""
    block, note = (_LSF_BLOCK.get(job.key()) or _LSF_BLOCK.get(job.layer)
                   or ("the job's lsf block", ""))
    solver = job.solver if job.solver and job.solver != "SOLVE" else "<SOLVER>"
    return f"{block.format(solver=solver)}.{option}", note


def _lsf_oom_reason(job, likely=False):
    knob, note = _lsf_knob(job, "R")
    lead = "likely ran out of memory" if likely else "ran out of memory"
    if job.term_reason:
        lead += f" ({job.term_reason})"
    detail = ""
    if job.mem_used_b is not None or job.mem_req_b is not None:
        eff = f" ({job.mem_eff_pct:.0f}% of request)" if job.mem_eff_pct else ""
        detail = (f": max {fmt_mem(job.mem_used_b)} of "
                  f"{fmt_mem(job.mem_req_b)} requested{eff}")
    limit = ""
    if job.term_reason.startswith("TERM_MEMLIMIT"):
        limit = "  The limit itself is -M (M in the same block) when the block sets one."
    return (f"{lead}{detail}.  -> raise rusage[mem=] in {knob}{note} in "
            f"config.yaml (compare 'Total Requested Memory' in the .out "
            f"report).{limit}")


_LSF_CANCEL = ("TERM_OWNER", "TERM_ADMIN", "TERM_FORCE_OWNER",
               "TERM_FORCE_ADMIN", "TERM_REQUEUE_OWNER", "TERM_REQUEUE_ADMIN",
               "TERM_PREEMPT")
_LSF_HOSTFAIL = ("TERM_HOST", "TERM_LOAD", "TERM_ZOMBIE", "TERM_UNKNOWN",
                 "TERM_ORPHAN_SYSTEM")


def _host_lost(job):
    """A TERM_RUNLIMIT caused by an unreachable host rather than a long run.

    The run limit (-W) is wall-clock time, and LSF counts the time the
    execution host is unreachable (state UNKWN) against it.  The host is
    taken as the cause when the job's run time is below 90% of its -W, or
    when bhist shows UNKWN time of at least 10% of -W (any UNKWN time when
    the script's -W is not known)."""
    w, run, unk = job.w_limit_s, job.run_time_s, job.unkwn_s
    if w and run is not None and run < 0.9 * w:
        return True
    if unk:
        return unk >= 0.1 * w if w else True
    return False


def classify_lsf(job):
    """Set job.verdict / job.reason from the LSF report (or bjobs / bhist),
    the node-check marker and the on-disk status; note a job that ended
    while its status file still says SUBMITTED / RUNNING, or that exited
    while its status file says DONE."""
    _classify_lsf(job)
    if (job.status_state in ("SUBMITTED", "RUNNING")
            and job.lsf_state in ("DONE", "EXIT")):
        job.reason += (f"  [status file still says {job.status_state}, but "
                       f"LSF says the job ended: it ended without writing "
                       f"its status]")
    elif job.status_state == "DONE" and job.lsf_state == "EXIT":
        job.reason += ("  [status file says DONE, but LSF says the job exited: "
                       "a job script without signal traps writes DONE when a "
                       "signal ends it, e.g. at the run limit]")


def _classify_lsf(job):
    st = job.lsf_state
    ec = job.exit_code
    term = job.term_reason.split(":")[0] if job.term_reason else ""
    where = f" on {job.hosts}" if job.hosts else ""

    # Not ended: queued or running (per LSF, or per the status file alone).
    if st in _LSF_QUEUED or st in _LSF_ACTIVE or (
            not st and job.status_state in ("SUBMITTED", "RUNNING")):
        if st:
            job.verdict = "SUBMITTED" if st in _LSF_QUEUED else "RUNNING"
            job.reason = f"LSF state {st}{where}"
        else:
            job.verdict = job.status_state
            job.reason = ("job still queued" if job.status_state == "SUBMITTED"
                          else "job still running") + " (no LSF report yet)"
            if job.inline_jobid and job.status_state == "RUNNING":
                job.reason += ("; LSF has no record of it -- if it is not "
                               "running, it ended without writing its status")
        return

    if not st and job.status_state == "DONE":
        job.verdict = "OK"
        job.reason = "completed (on-disk status; no LSF report in the .out file)"
        return

    failed = (st == "EXIT" or job.status_state == "FAILED"
              or (ec not in (0, None)))
    if failed and job.bad_node:
        job.verdict = "BAD_NODE"
        excl = (f"; the script excluded {job.excluded_hosts}"
                if job.excluded_hosts else "")
        job.reason = (f"node {job.bad_node} unusable: {job.bad_node_reason} "
                      f"(node check before mpirun, exit {ec if ec is not None else job.status_rc})"
                      f"{excl}.  The driver resubmits elsewhere until "
                      f"max_node_retries (sbd.lsf / sqd.lsf) is used up; a "
                      f"job still in this state after the run gave up.")
        return
    if term == "TERM_MEMLIMIT":
        job.verdict = "OOM"
        job.reason = _lsf_oom_reason(job)
        return
    if term == "TERM_RUNLIMIT" and _host_lost(job):
        knob, _ = _lsf_knob(job, "W")
        times = [f"run {_fmt_secs(job.run_time_s)}"]
        if job.unkwn_s is not None:
            times.append(f"host unreachable (UNKWN) {_fmt_secs(job.unkwn_s)}")
        if job.w_limit_s:
            times.append(f"-W {_fmt_secs(job.w_limit_s)}")
        job.verdict = "HOST_LOST"
        job.reason = (f"execution host{' ' + job.hosts if job.hosts else ''} "
                      f"became unreachable, and the time it was unreachable "
                      f"counted against the run limit, so LSF ended the job "
                      f"({job.term_reason.rstrip('.')}; {', '.join(times)}).  Not a too-"
                      f"short limit: do not raise {knob}.  The driver "
                      f"resubmits such a job on another node.")
        return
    if term in ("TERM_RUNLIMIT", "TERM_CPULIMIT"):
        knob, _ = _lsf_knob(job, "W")
        job.verdict = "TIMEOUT"
        job.reason = (f"exceeded the LSF run limit ({job.term_reason})"
                      f"{where} -> raise {knob} in config.yaml")
        return
    if term in _LSF_CANCEL:
        job.verdict = "CANCELLED"
        job.reason = f"job was killed ({job.term_reason})"
        return
    if term in _LSF_HOSTFAIL:
        job.verdict = "NODE_FAIL"
        job.reason = (f"host failure ({job.term_reason}){where} "
                      f"(not a workflow bug; resubmit)")
        return
    if st == "DONE" and ec in (0, None):
        if job.status_state == "FAILED":
            job.verdict = "FAILED"
            job.reason = (f"status file says FAILED {job.status_rc} but the "
                          f"LSF report says Done; the report may be from an "
                          f"earlier attempt -- inspect the .err log")
            return
        job.verdict = "OK"
        job.reason = ""
        return

    rc = ec
    if rc is None and job.status_rc.isdigit():
        rc = int(job.status_rc)
    eff = job.mem_eff_pct
    # 137 = 128+SIGKILL: usually the kernel/cgroup OOM killer.
    if (rc == 137 or job.signal.lower().startswith("kill")
            or (eff is not None and eff >= 95.0)):
        job.verdict = "OOM"
        job.reason = _lsf_oom_reason(job, likely=True)
        return
    if rc == 124:
        job.verdict = "TIMEOUT"
        job.reason = "process killed at the time limit (exit 124)"
        return
    if term:
        job.verdict = "FAILED"
        job.reason = (f"{job.term_reason}{where}; exit code "
                      f"{rc if rc is not None else '?'}")
        return
    if rc not in (0, None) or job.signal:
        job.verdict = "FAILED"
        what = (f"signal {job.signal}" if job.signal and rc is None
                else f"non-zero code {rc}")
        job.reason = (f"worker exited with {what}{where}; inspect the .err "
                      f"log for the Python traceback")
        return
    job.verdict = "UNKNOWN"
    job.reason = (f"could not classify (LSF {st or '-'}, status "
                  f"{job.status_state or '-'}); inspect logs")


def _fmt_secs(s):
    if s is None:
        return "?"
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
_BAD = ("OOM", "TIMEOUT", "FAILED", "NODE_FAIL", "BOOT_FAIL", "CANCELLED",
        "UNKNOWN", "BAD_NODE", "HOST_LOST")


def print_report(jobs, workdir, show_all, scheduler="slurm", lsf_queries=0):
    lsf = scheduler == "lsf"
    n = len(jobs)
    by_layer = defaultdict(list)
    for j in jobs:
        by_layer[j.key()].append(j)

    print("=" * 78)
    print(f"  EWF workflow {'LSF' if lsf else 'Slurm'} job diagnostics")
    print("=" * 78)
    print(f"  workdir : {os.path.abspath(workdir)}")
    counts = {k: len(v) for k, v in sorted(by_layer.items())}
    print(f"  jobs    : {n}  " +
          "  ".join(f"{k}={c}" for k, c in counts.items()))
    if lsf:
        n_rep = sum(1 for j in jobs if j.lsf_source == "report")
        print(f"  source  : LSF job report in the .out file for {n_rep} job(s); "
              f"bjobs/bhist asked for {lsf_queries}")
        if lsf_queries and not shutil.which("bjobs"):
            print("  [warn] `bjobs` not found on PATH -- jobs without a "
                  "report fall back to the on-disk status.")
    else:
        if not shutil.which("seff"):
            print("  [warn] `seff` not found on PATH -- falling back to on-disk "
                  "status only.")
        if not shutil.which("sacct"):
            print("  [warn] `sacct` not found on PATH -- completed-job JobIDs "
                  "cannot be resolved.")
    print()

    failures = [j for j in jobs if j.verdict in _BAD]
    inflight = [j for j in jobs if j.verdict in ("SUBMITTED", "RUNNING")]

    # ---- failures ----
    if failures:
        print(f"FAILURES ({len(failures)}):")
        for j in failures:
            jid = f"job {j.jobid}" if j.jobid else "job <id unresolved>"
            print(f"  [{j.verdict}] {j.label()}   {jid}")
            print(f"        {j.reason}")
            if lsf and (j.hosts or j.run_time_s is not None or j.end_time):
                print(f"        host {j.hosts or '?'}  run time "
                      f"{_fmt_secs(j.run_time_s)}  ended {j.end_time or '?'}")
            errlog = j.err_path if os.path.exists(j.err_path) else j.status_path
            print(f"        log: {errlog}")
        print()
    else:
        print("FAILURES: none ✓\n")

    if inflight:
        print(f"IN FLIGHT ({len(inflight)}): " +
              ", ".join(f"{j.label()} [{j.verdict}]" for j in inflight) + "\n")

    # ---- memory orchestration summary ----
    print("MEMORY ORCHESTRATION  (peak usage vs request, per layer):")
    print(f"  {'layer':<16}{'jobs':>5}{'peak used':>12}{'requested':>12}"
          f"{'peak eff':>10}  verdict")
    for key in sorted(by_layer):
        layer_jobs = by_layer[key]
        used = [j.mem_used_b for j in layer_jobs if j.mem_used_b is not None]
        reqs = [j.mem_req_b for j in layer_jobs if j.mem_req_b is not None]
        effs = [j.mem_eff_pct for j in layer_jobs if j.mem_eff_pct is not None]
        peak_used = max(used) if used else None
        req = max(reqs) if reqs else None
        peak_eff = max(effs) if effs else None
        verdict = "ok"
        if any(j.verdict == "OOM" for j in layer_jobs):
            verdict = "*** OOM ***"
        elif peak_eff is not None and peak_eff >= 90:
            verdict = "TIGHT (near limit)"
        elif peak_eff is not None and peak_eff < 15:
            verdict = "over-provisioned"
        effs_s = f"{peak_eff:.0f}%" if peak_eff is not None else "?"
        print(f"  {key:<16}{len(layer_jobs):>5}{fmt_mem(peak_used):>12}"
              f"{fmt_mem(req):>12}{effs_s:>10}  {verdict}")
    print()

    # ---- optional full listing ----
    if show_all:
        print("ALL JOBS:")
        for j in jobs:
            jid = j.jobid or "-"
            mem = (f"{fmt_mem(j.mem_used_b)}/{fmt_mem(j.mem_req_b)}"
                   if j.mem_used_b is not None else "-")
            line = f"  [{j.verdict:<9}] {j.label():<42} job {jid:<10} mem {mem}"
            if lsf:
                line += (f"  {_fmt_secs(j.run_time_s)}  {j.hosts or '-'}"
                         + (f"  excl {j.excluded_hosts}" if j.excluded_hosts
                            else ""))
            print(line)
        print()

    ok = sum(1 for j in jobs if j.verdict == "OK")
    print("-" * 78)
    print(f"  SUMMARY: {n} jobs | {ok} OK | {len(failures)} failed"
          + (f" ({sum(1 for j in failures if j.verdict == 'OOM')} OOM)"
             if any(j.verdict == "OOM" for j in failures) else "")
          + (f" | {len(inflight)} in flight" if inflight else ""))
    print("-" * 78)
    return failures


# ---------------------------------------------------------------------------
# Workdir resolution
# ---------------------------------------------------------------------------
def workdir_from_config(config_path):
    """Mirror the driver's workdir derivation (appends the ``_EWF`` marker)."""
    workdir = "jobs"
    try:
        import yaml
        with open(config_path) as fh:
            cfg = yaml.safe_load(fh) or {}
        workdir = (cfg.get("calculation", {}) or {}).get("workdir", "jobs")
    except Exception:
        m = re.search(r"^\s*workdir:\s*(\S+)", _read_text(config_path), re.M)
        if m:
            workdir = m.group(1).strip("'\"")
    if "ewf" not in str(workdir).lower():
        workdir = f"{workdir}_EWF"
    # The driver runs next to its config: a relative workdir that is not
    # under the current directory is looked up next to the config.
    beside = os.path.join(os.path.dirname(os.path.abspath(config_path)), workdir)
    if (not os.path.isabs(workdir) and not os.path.isdir(workdir)
            and os.path.isdir(beside)):
        workdir = beside
    return workdir


def scheduler_from_config(config_path):
    """Top-level ``job_scheduler`` of config.yaml (default ``slurm``, as in
    ``Source/scheduler.py``)."""
    name = "slurm"
    try:
        import yaml
        with open(config_path) as fh:
            cfg = yaml.safe_load(fh) or {}
        name = cfg.get("job_scheduler", "slurm")
    except Exception:
        m = re.search(r"^job_scheduler:\s*['\"]?(\w+)", _read_text(config_path),
                      re.M)
        if m:
            name = m.group(1)
    return str(name).lower()


def scheduler_from_scripts(jobs):
    """'lsf' / 'slurm' from the directives of the first job script found."""
    for j in jobs:
        text = _read_text(j.sh_path)
        if re.search(r"^#BSUB\s", text, re.M):
            return "lsf"
        if re.search(r"^#SBATCH\s", text, re.M):
            return "slurm"
    return ""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(
        description="Failure/memory diagnostics for the EWF "
                    "geometry-optimization workflow: seff under Slurm, the "
                    "LSF job report under LSF.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--workdir", help="Workflow working directory "
                   "(e.g. jobs_EWF, or a single step_NNN folder).")
    g.add_argument("--config", help="config.yaml to derive the workdir from.")
    p.add_argument("--scheduler", choices=_SCHEDULERS, default=None,
                   help="Job scheduler (default: job_scheduler in --config, "
                        "else the job scripts' directives, else slurm).")
    p.add_argument("--user", default=os.environ.get("USER"),
                   help="User for sacct (Slurm) / bhist (LSF) "
                        "(default: $USER).")
    p.add_argument("--since", default=None,
                   help="sacct start time (-S), e.g. 2024-06-01 or now-7days. "
                        "Default: let sacct decide.")
    p.add_argument("--all", action="store_true",
                   help="List every job, not just failures + the summary.")
    p.add_argument("--json", metavar="PATH",
                   help="Also write the full machine-readable report to PATH.")
    args = p.parse_args(argv)

    workdir = args.workdir or workdir_from_config(args.config)
    if not os.path.isdir(workdir):
        raise SystemExit(f"workdir not found: {workdir!r}  "
                         f"(pass --workdir explicitly if the marker differs)")

    jobs = discover_jobs(workdir)
    if not jobs:
        print(f"No job artifacts (*.status) found under {workdir!r}.")
        print("Has the workflow run yet?  Expected jobs_fragments_production/, "
              "jobs_ci_calculations/, sci_sbd_scratch_*/ and/or sqd_scratch_*/ "
              "subfolders.")
        return 0

    sched = args.scheduler
    if not sched and args.config:
        sched = scheduler_from_config(args.config)
    if not sched:
        sched = scheduler_from_scripts(jobs) or "slurm"
    if sched not in _SCHEDULERS:
        raise SystemExit(f"unknown job_scheduler {sched!r}; expected one of "
                         f"{', '.join(_SCHEDULERS)}")

    lsf_queries = 0
    if sched == "lsf":
        # The LSF report in each .out file; bjobs/bhist only without one.
        for j in jobs:
            lsf_queries += lsf_collect(j, args.user)
            classify_lsf(j)
    else:
        # Resolve JobIDs (status-file for in-flight, sacct for completed) and seff.
        names = {j.name for j in jobs if j.name}
        by_name = sacct_rows(names, args.user, args.since)
        for j in jobs:
            j.jobid, j.jobid_source = resolve_jobid(j, by_name)
            if j.jobid:
                j.seff_text = run_seff(j.jobid)
                if j.seff_text:
                    (j.seff_state, j.exit_code, j.mem_used_b,
                     j.mem_req_b, j.mem_eff_pct) = parse_seff(j.seff_text)
            classify(j)

    failures = print_report(jobs, workdir, args.all, sched, lsf_queries)

    if args.json:
        rows = [asdict(j) for j in jobs]
        if sched != "lsf":
            for r in rows:
                for k in _LSF_FIELDS:
                    r.pop(k, None)
        payload = {
            "workdir": os.path.abspath(workdir),
            "n_jobs": len(jobs),
            "n_failed": len(failures),
            "jobs": rows,
        }
        if sched == "lsf":
            payload = {"scheduler": sched, **payload}
        with open(args.json, "w") as fh:
            json.dump(payload, fh, indent=2, default=str)
        print(f"[json] wrote {args.json}")

    # Non-zero exit if anything failed -- handy in CI / wrapper scripts.
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
