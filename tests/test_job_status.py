"""Jobs that end without a truthful status file, under Slurm and LSF.

* A job script killed by SIGTERM (time limit, scancel) writes ``FAILED 143``,
  not ``DONE`` (the shell's EXIT trap saw $? = 0 without the signal traps).
* A ``RUNNING`` status past its time limit + max(``deadline_margin`` (at
  least 3 h), the limit) becomes
  ``FAILED lost ... OVERDUE`` without any scheduler query.
* Slurm queries are opt-in, at least ``min_liveness_interval`` apart (also
  across several waits of one process), backed off after a failure, and an id
  is ``GONE`` only after two successive successful squeue calls miss it; only
  NODE_FAIL / BOOT_FAIL give the bad-node retry a host.
* ``mpi_bind_to`` is honoured under Slurm when set.
* The legacy SQD loop clears an iteration directory left by an earlier run.
"""

import calendar
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from ewf_geom_opt import scheduler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "Source"))

SLURM = scheduler.BACKENDS["slurm"]
LSF = scheduler.BACKENDS["lsf"]


def _iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _write(path, text):
    with open(path, "w") as fh:
        fh.write(text + "\n")


def _read(path):
    with open(path) as fh:
        return fh.read().strip()


class _Clock:
    """time.monotonic stand-in that the test advances."""

    def __init__(self):
        self.t = 1.0e6

    def __call__(self):
        return self.t


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.clock = _Clock()
        for target, new in (("time.monotonic", self.clock),
                            ("time.sleep", lambda s: None),
                            ("random.uniform", lambda a, b: a)):
            p = mock.patch(f"ewf_geom_opt.scheduler.{target}", new)
            p.start()
            self.addCleanup(p.stop)
        scheduler._last_query.clear()
        SLURM._absent = set()

    def status(self, text, name="s"):
        path = os.path.join(self.tmp, name)
        _write(path, text)
        return path


@unittest.skipIf(shutil.which("bash") is None, "bash unavailable")
class TestSignalTraps(unittest.TestCase):
    """The job script's status lines, run by bash and terminated as the
    scheduler does it (SIGTERM to the job's processes)."""

    def _run(self, sched, sig):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        status = os.path.join(tmp, "s")
        script = os.path.join(tmp, "job.sh")
        with open(script, "w") as fh:
            fh.write(
                "set -u\n"
                f"STATUS_FILE={status}\n"
                "on_exit() {\n"
                "    rc=$?\n"
                "    if [ \"$rc\" -eq 0 ]; then echo DONE > \"$STATUS_FILE\";\n"
                "    else echo \"FAILED $rc\" > \"$STATUS_FILE\"; fi\n"
                "}\n"
                "trap on_exit EXIT\n"
                + sched.signal_traps
                + scheduler.running_status(sched, {})
                + sched.main_command("sleep 30"))
        proc = subprocess.Popen(["bash", script], start_new_session=True)
        try:
            for _ in range(100):
                if os.path.exists(status) and _read(status).startswith("RUNNING"):
                    break
                time.sleep(0.05)
            time.sleep(0.2)
            os.killpg(proc.pid, sig)
            proc.wait(timeout=20)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
        return _read(status)

    def test_slurm_sigterm_is_failed(self):
        self.assertEqual(self._run(SLURM, signal.SIGTERM), "FAILED 143")

    def test_lsf_sigusr2_is_failed(self):
        self.assertEqual(self._run(LSF, signal.SIGUSR2),
                         f"FAILED {128 + signal.SIGUSR2}")

    def test_same_lines_for_both(self):
        self.assertEqual(SLURM.signal_traps, LSF.signal_traps)
        self.assertEqual(SLURM.main_command("run"), "run &\nwait $!\n")
        self.assertEqual(LSF.main_command("run"), "run &\nwait $!\n")


class TestTimeLimit(unittest.TestCase):
    def test_slurm_forms(self):
        for v, s in [(30, 1800), ("30", 1800), ("5:30", 330),
                     ("1:00:00", 3600), ("2-0", 172800), ("1-2:3", 93780),
                     ("1-02:03:04", 93784), ("UNLIMITED", None),
                     ("infinite", None), ("junk", None)]:
            self.assertEqual(SLURM.time_limit({"time": v}), s, v)
        self.assertEqual(SLURM.time_limit({"extra": {"time": "10"}}), 600)
        self.assertIsNone(SLURM.time_limit({}))
        self.assertIsNone(SLURM.time_limit(None))

    def test_lsf_forms(self):
        for v, s in [(60, 3600), ("90", 5400), ("2:30", 9000),
                     ("1:00/hostA", 3600), ("x", None)]:
            self.assertEqual(LSF.time_limit({"W": v}), s, v)
        self.assertIsNone(LSF.time_limit({"q": "normal"}))

    def test_running_status_line(self):
        self.assertEqual(
            scheduler.running_status(SLURM, {"time": "01:00:00"}),
            'echo "RUNNING ${SLURM_JOB_ID:-?} $(date -u +%FT%TZ) limit=3600"'
            ' > "$STATUS_FILE"\n')
        # without a limit the line is the one written before
        self.assertEqual(
            scheduler.running_status(LSF, {}),
            'echo "RUNNING ${LSB_JOBID:-?} $(date -u +%FT%TZ)" > "$STATUS_FILE"\n')

    def test_job_id_still_read(self):
        self.assertEqual(scheduler.status_job_id(
            "RUNNING 42 2026-01-01T00:00:00Z limit=60"), "42")


class TestOverdue(_Base):
    """The query-free check: RUNNING past start + limit + margin."""

    def _check(self, cfg, status):
        live = scheduler.LivenessCheck(cfg)
        self.clock.t += live.deadline_every
        with mock.patch.object(SLURM, "job_states",
                               side_effect=AssertionError("queried")):
            return live.check([(status, None, None)])

    H = 3600

    def test_overdue_is_failed_lost(self):
        # 1 h limit: margin is the 3 h default
        p = self.status(f"RUNNING 77 {_iso(time.time() - self.H - 3 * self.H - 60)} limit=3600")
        self.assertEqual(self._check({}, p), [p])
        self.assertTrue(_read(p).startswith("FAILED lost 77 OVERDUE "))

    def test_within_margin_is_kept(self):
        text = f"RUNNING 77 {_iso(time.time() - self.H - 3 * self.H + 60)} limit=3600"
        p = self.status(text)
        self.assertEqual(self._check({}, p), [])
        self.assertEqual(_read(p), text)

    def test_long_job_gets_its_own_limit_as_margin(self):
        # 16 h CPU job, 20 h past its start: 4 h past the limit, well inside
        # the 16 h margin; marked only past 32 h
        text = f"RUNNING 8 {_iso(time.time() - 20 * self.H)} limit={16 * self.H}"
        p = self.status(text)
        self.assertEqual(self._check({}, p), [])
        self.assertEqual(_read(p), text)
        p = self.status(f"RUNNING 8 {_iso(time.time() - 32 * self.H - 60)} limit={16 * self.H}")
        self.assertEqual(self._check({}, p), [p])

    def test_margin_setting_floor_and_off(self):
        text = f"RUNNING 77 {_iso(time.time() - self.H - 4 * self.H)} limit=3600"
        p = self.status(text)
        self.assertEqual(self._check({"slurm": {"deadline_margin": 5 * self.H}}, p), [])
        self.assertEqual(self._check({"slurm": {"deadline_margin": None}}, p), [])
        with mock.patch("sys.stderr"):
            live = scheduler.LivenessCheck({"slurm": {"deadline_margin": 60}})
        self.assertEqual(live.margin, 3 * self.H)
        self.assertEqual(_read(p), text)
        self.assertEqual(self._check({"slurm": {"deadline_margin": 60}}, p), [p])

    def test_no_limit_no_deadline(self):
        for text in ("RUNNING 77 2000-01-01T00:00:00Z", "SUBMITTED 77",
                     "RUNNING 77 garbage limit=60"):
            p = self.status(text)
            self.assertEqual(self._check({}, p), [])
            self.assertEqual(_read(p), text)

    def test_at_most_once_a_minute(self):
        p = self.status(f"RUNNING 7 {_iso(time.time() - 10**5)} limit=60")
        live = scheduler.LivenessCheck({})
        self.assertEqual(live.check([(p, None, None)]), [])
        self.assertEqual(_read(p).split()[0], "RUNNING")
        self.clock.t += 60
        self.assertEqual(live.check([(p, None, None)]), [p])

    def test_overdue_timestamp(self):
        t0 = calendar.timegm((2026, 1, 1, 0, 0, 0, 0, 0, 0))
        self.assertEqual(scheduler.status_overdue(
            "RUNNING 1 2026-01-01T00:00:00Z limit=100", now=t0 + 150), 50)


def _squeue(stdout="", rc=0):
    return subprocess.CompletedProcess([], rc, stdout=stdout, stderr="")


class TestSlurmQueries(_Base):

    def test_off_by_default(self):
        p = self.status("RUNNING 5 2026-01-01T00:00:00Z")
        live = scheduler.LivenessCheck({})
        with mock.patch("subprocess.run", side_effect=AssertionError("queried")):
            for _ in range(10):
                self.clock.t += 10**4
                live.check([(p, None, None)])

    def test_floor(self):
        with mock.patch("sys.stderr"):
            live = scheduler.LivenessCheck({"slurm": {"liveness_interval": 10}})
        self.assertEqual(live.interval, 300)
        live = scheduler.LivenessCheck({"slurm": {"liveness_interval": 900}})
        self.assertEqual(live.interval, 900)
        # LSF keeps its own setting
        live = scheduler.LivenessCheck({"job_scheduler": "lsf",
                                        "lsf": {"liveness_interval": 10}})
        self.assertEqual(live.interval, 10)

    def test_one_query_per_floor_across_waits(self):
        cfg = {"slurm": {"liveness_interval": 300}}
        p = self.status("RUNNING 5 2026-01-01T00:00:00Z")
        waits = [scheduler.LivenessCheck(cfg) for _ in range(4)]
        with mock.patch("subprocess.run",
                        return_value=_squeue("5|RUNNING|n1|None\n")) as run:
            for _ in range(3):
                self.clock.t += 300
                for w in waits:
                    w.check([(p, None, None)])
        self.assertEqual(run.call_count, 3)
        argv = run.call_args[0][0]
        self.assertEqual(argv[:4], ["squeue", "-h", "-t", "all"])

    def test_failure_backs_off(self):
        cfg = {"slurm": {"liveness_interval": 300}}
        p = self.status("RUNNING 5 2026-01-01T00:00:00Z")
        live = scheduler.LivenessCheck(cfg)
        with mock.patch("subprocess.run", return_value=_squeue(rc=1)), \
                mock.patch("builtins.print"):
            self.clock.t += 300
            live.check([(p, None, None)])
        self.assertEqual(live.wait, 600)
        with mock.patch("subprocess.run",
                        side_effect=subprocess.TimeoutExpired("squeue", 60)), \
                mock.patch("builtins.print"):
            self.clock.t += 600
            live.check([(p, None, None)])
        self.assertEqual(live.wait, 1200)
        with mock.patch("subprocess.run", return_value=_squeue("5|RUNNING|n1|None\n")):
            self.clock.t += 1200
            live.check([(p, None, None)])
        self.assertEqual(live.wait, 300)

    def test_ended_state_and_node_marker(self):
        cfg = {"slurm": {"liveness_interval": 300}}
        jobs, out = [], []
        for jid, state in ((11, "OUT_OF_MEMORY"), (12, "NODE_FAIL"),
                           (13, "RUNNING"), (14, "TIMEOUT")):
            p = self.status(f"RUNNING {jid} 2026-01-01T00:00:00Z", f"s{jid}")
            jobs.append((p, None, os.path.join(self.tmp, f"m{jid}")))
            out.append(f"{jid}|{state}|node{jid}|NonZeroExitCode")
        live = scheduler.LivenessCheck(cfg)
        self.clock.t += 300
        with mock.patch("subprocess.run", return_value=_squeue("\n".join(out))), \
                mock.patch("builtins.print"):
            marked = live.check(jobs)
        self.assertEqual(sorted(os.path.basename(m) for m in marked),
                         ["s11", "s12", "s14"])
        self.assertEqual(_read(jobs[0][0]),
                         "FAILED lost 11 OUT_OF_MEMORY NonZeroExitCode")
        self.assertTrue(_read(jobs[2][0]).startswith("RUNNING"))
        # only the node failure names the node
        self.assertFalse(os.path.exists(jobs[0][2]))
        self.assertFalse(os.path.exists(jobs[3][2]))
        self.assertEqual(scheduler.read_node_marker(jobs[1][2])[0], "node12")

    def test_gone_after_two_misses(self):
        cfg = {"slurm": {"liveness_interval": 300}}
        p = self.status("RUNNING 21 2026-01-01T00:00:00Z")
        live = scheduler.LivenessCheck(cfg)
        with mock.patch("subprocess.run", return_value=_squeue("99|RUNNING|n|None\n")), \
                mock.patch("builtins.print"):
            self.clock.t += 300
            self.assertEqual(live.check([(p, None, None)]), [])
            self.clock.t += 300
            self.assertEqual(live.check([(p, None, None)]), [p])
        self.assertEqual(_read(p), "FAILED lost 21 GONE")

    def test_failed_query_is_not_gone(self):
        cfg = {"slurm": {"liveness_interval": 300}}
        p = self.status("RUNNING 21 2026-01-01T00:00:00Z")
        live = scheduler.LivenessCheck(cfg)
        with mock.patch("subprocess.run", return_value=_squeue(rc=1)), \
                mock.patch("builtins.print"):
            for _ in range(4):
                self.clock.t += 2400
                self.assertEqual(live.check([(p, None, None)]), [])
        self.assertTrue(_read(p).startswith("RUNNING"))

    def test_late_status_write_wins(self):
        cfg = {"slurm": {"liveness_interval": 300}}
        p = self.status("RUNNING 31 2026-01-01T00:00:00Z")
        live = scheduler.LivenessCheck(cfg)

        def done_during_grace(s):
            _write(p, "DONE")

        with mock.patch("subprocess.run", return_value=_squeue("31|COMPLETED|n|None\n")), \
                mock.patch("ewf_geom_opt.scheduler.time.sleep", done_during_grace):
            self.clock.t += 300
            self.assertEqual(live.check([(p, None, None)]), [])
        self.assertEqual(_read(p), "DONE")


class TestMpiBind(unittest.TestCase):
    def setUp(self):
        try:
            from ewf_geom_opt import external_sci, sqd_solver
        except Exception as e:  # pragma: no cover
            self.skipTest(f"solver modules unavailable: {e}")
        self.funcs = (external_sci._mpi_bind_arg, sqd_solver._mpi_bind_arg)

    def test_slurm_unset_adds_nothing(self):
        for f in self.funcs:
            self.assertEqual(f({}, 0), "")

    def test_slurm_set_is_honoured(self):
        for f in self.funcs:
            self.assertEqual(f({"mpi_bind_to": "none"}, 0), "--bind-to none ")
            self.assertEqual(f({"mpi_bind_to": "core"}, 0), "--bind-to core ")
            self.assertEqual(f({"mpi_bind_to": None}, 0), "")
            # MPICH unchanged
            self.assertEqual(f({"mpi_bind_to": "none", "mpi_flavor": "mpich"}, 0), "")

    def test_lsf_unchanged(self):
        for f in self.funcs:
            self.assertEqual(f({"job_scheduler": "lsf"}, 0), "--bind-to none ")
            self.assertEqual(f({"job_scheduler": "lsf"}, 1), "")


try:
    import numpy  # noqa: F401
    import pyscf  # noqa: F401
    import qiskit_addon_sqd  # noqa: F401
    import sbd_wrapper
    import sqd_solver
    HAVE_LOOP_DEPS = True
except Exception:  # pragma: no cover
    HAVE_LOOP_DEPS = False


@unittest.skipUnless(HAVE_LOOP_DEPS, "pyscf / qiskit-addon-sqd unavailable")
class TestStaleIterationDir(unittest.TestCase):
    """restart: false reruns every batch, also where an earlier run left an
    iteration directory with DONE batches."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.seen = []

        def fake_submit(cfg, batch_workdirs, ci_strings, norb, with_rdm,
                        verbose=None, job_label="batch", **kw):
            for w, (sa, sb) in zip(batch_workdirs, ci_strings):
                self.seen.append(os.path.exists(os.path.join(w, "stale")))
                os.makedirs(w, exist_ok=True)
                sbd_wrapper.write_into_dets(w, sbd_wrapper.gen_dets(sa, norb), "Alpha")
                sbd_wrapper.write_into_dets(w, sbd_wrapper.gen_dets(sb, norb), "Beta")
                a = sorted(set(int(x) for x in sa))
                b = sorted(set(int(x) for x in sb))
                amps = numpy.zeros(len(a) * len(b))
                amps[0] = 1.0
                with open(os.path.join(w, "matrixformwf.txt"), "w") as fh:
                    for i, x in enumerate(a):
                        for j, y in enumerate(b):
                            fh.write("%s %s %.6e\n" % (
                                format(x, f"0{norb}b"), format(y, f"0{norb}b"),
                                amps[i * len(b) + j]))
                with open(os.path.join(w, "sbd_solver_logfile.log"), "w") as fh:
                    fh.write(" Sample-based diagonalization: Energy = -1.0\n")
                _write(os.path.join(w, "sbd_job.status"), "DONE")

        p = mock.patch.object(sqd_solver, "_submit_batches_in_parallel", fake_submit)
        p.start()
        self.addCleanup(p.stop)
        self.counts = os.path.join(self.tmp, "count_dict.txt")
        with open(self.counts, "w") as fh:
            json.dump({"00110011": 40, "01010101": 30, "10011001": 20}, fh)

    def test_old_batches_are_cleared(self):
        for it in (1, 2):
            w = os.path.join(self.tmp, f"iter_{it:03d}", "batch_000")
            os.makedirs(w)
            _write(os.path.join(w, "stale"), "x")
            _write(os.path.join(w, "sbd_job.status"), "DONE")
        try:
            sqd_solver._run_sqd_iterations(
                {"iterations": 2, "n_batches": 1, "samples_per_batch": 3,
                 "seed": 3, "energy_tol": -1, "sbd_shuffle": 0},
                self.tmp, 4, (2, 2), os.path.join(self.tmp, "fci_dump.txt"),
                self.counts)
        except Exception:
            # the stub's dump is minimal; only the submissions matter here
            pass
        self.assertTrue(self.seen)
        self.assertFalse(any(self.seen))
        self.assertFalse(os.path.exists(
            os.path.join(self.tmp, "iter_001", "batch_000", "stale")))


if __name__ == "__main__":
    unittest.main()
