"""The orphan hazard in `_submit_batches_in_parallel`, pinned as a test.

Child SBD jobs are separate `sbatch` jobs, so they **survive the parent**.
When a killed parent is resumed, `_submit_batches_in_parallel` skips any batch
whose `sbd_job.status` reads `DONE` but resubmits every other batch into its
existing directory -- with no check for a still-live job from the previous
parent. Two SBD processes then share one working directory, both writing
`AlphaDets.txt`, `matrixformwf.txt`, the log and the status file.

Expected cost is duplicated work and a parse race rather than a wrong energy,
because a replay reconstructs the same fingerprinted subspace, so both writers
are solving the same problem. The CCF restart drill could not exercise it: all
three orphans finished before the replay reached call 2, so the race was won
in the safe direction rather than fixed.

**This file does not fix anything.** The fix belongs to Danil's call, because
the same function serves the legacy SQD engine, which produced the published
results. What it does is make the hazard reproducible without a cluster, pin
the parts that are already right, and leave a tripwire that goes off when the
fix lands -- see `TestTheHazardItself`.

The liveness hook a fix would use already exists: the generated Slurm script
writes `RUNNING <SLURM_JOB_ID> <timestamp>` into the status file, so a
resumed parent can read the previous job's id out of the directory it is
about to reuse and ask Slurm whether it is still queued or running.
"""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "Source"))

try:
    import numpy
    import sbd_wrapper
    import sqd_solver
    HAVE_SOLVER = True
except Exception:  # pragma: no cover
    HAVE_SOLVER = False


# A status file as the generated script leaves it while the job is live, and
# as a killed parent therefore leaves it behind: state, job id, timestamp.
ORPHAN_STATUS = "RUNNING 7156210 2026-12-02T04:13:45Z"


@unittest.skipUnless(HAVE_SOLVER, "sqd_solver / numpy unavailable")
class _BatchSubmissionHarness(unittest.TestCase):
    """Drives the real `_submit_batches_in_parallel` with Slurm stubbed out."""

    NORB = 4
    N_BATCHES = 3

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.fcidump = os.path.join(self.tmp, "fci_dump.txt")
        with open(self.fcidump, "w") as fh:
            fh.write("&FCI\n&END\n")

        self.workdirs = [os.path.join(self.tmp, "batch_%d" % i)
                         for i in range(self.N_BATCHES)]
        self.ci_strings = [(numpy.array([3, 5]), numpy.array([3, 5]))
                           for _ in range(self.N_BATCHES)]

        #: every (workdir, job id) this run submitted
        self.submitted = []
        self._next_jid = 1000

        def stub_build(cfg, fcidump_path, adet, bdet, with_rdm=False, **kw):
            return "true"

        def stub_script(workdir, cmd, log_path, status_path, cfg,
                        job_label="batch", extra_exclude=()):
            sh = os.path.join(workdir, "sbd_job.sh")
            with open(sh, "w") as fh:
                fh.write("#!/bin/sh\n")
            return sh

        def stub_submit(sh_path, cfg=None):
            self._next_jid += 1
            self.submitted.append((os.path.dirname(sh_path), self._next_jid))
            return str(self._next_jid)

        def stub_wait(status_paths, poll_interval=15):
            # Whatever was submitted finishes successfully.  The status files
            # are rewritten to DONE here, as the real jobs would.
            out = []
            for p in status_paths:
                with open(p, "w") as fh:
                    fh.write("DONE\n")
                out.append((p, "DONE"))
            return out

        for name, repl in (("_build_sbd_command", stub_build),
                           ("_write_sqd_slurm_script", stub_script),
                           ("_submit_slurm_job", stub_submit),
                           ("_wait_for_slurm_jobs", stub_wait)):
            original = getattr(sqd_solver, name)
            setattr(sqd_solver, name, repl)
            self.addCleanup(setattr, sqd_solver, name, original)

    def _cfg(self):
        return {"slurm": {"poll_interval": 0, "max_node_retries": 5},
                "__fcidump_path": self.fcidump}

    def _plant(self, index, status, with_wavefunction=True):
        """Give batch ``index`` a directory as a previous parent left it."""
        d = self.workdirs[index]
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "sbd_job.status"), "w") as fh:
            fh.write(status + "\n")
        if with_wavefunction:
            with open(os.path.join(d, "matrixformwf.txt"), "w") as fh:
                fh.write("0.9 # 0: 0011 0: 0011\n")
        return d

    def _run(self):
        return sqd_solver._submit_batches_in_parallel(
            self._cfg(), self.workdirs, self.ci_strings, self.NORB,
            with_rdm=False)

    def _submissions_for(self, index):
        d = self.workdirs[index]
        return [jid for wd, jid in self.submitted if wd == d]


class TestTheSubmissionDiagnosticsReachTheLog(_BatchSubmissionHarness):
    """The job ids were being logged to nobody.

    `_submit_batches_in_parallel` reports each batch's Slurm job id through
    `verbose.info`, and the driver passes no logger -- so the one piece of
    information you need to chase a stuck wave (`squeue -j <id>`) never
    reached the log. `solve_with_sqd` now substitutes a printing logger.
    """

    def _run_logged(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sqd_solver._submit_batches_in_parallel(
                self._cfg(), self.workdirs, self.ci_strings, self.NORB,
                with_rdm=False, verbose=sqd_solver._PRINT_LOGGER)
        return buf.getvalue()

    def test_every_batchs_job_id_is_reported(self):
        out = self._run_logged()
        self.assertEqual(len(self.submitted), self.N_BATCHES)
        for _, jid in self.submitted:
            self.assertIn(str(jid), out,
                          "Slurm job id %s never reached the log" % jid)

    def test_the_batch_index_and_directory_are_reported_too(self):
        out = self._run_logged()
        for i in range(self.N_BATCHES):
            self.assertIn(self.workdirs[i], out)
        self.assertIn("batch", out)

    def test_nothing_is_printed_without_a_logger(self):
        # The old behaviour, kept deliberately for direct callers: these are
        # per-batch lines, so a caller driving the loop itself decides.
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self._run()
        self.assertEqual(buf.getvalue(), "")


class TestThePartsAlreadyCorrect(_BatchSubmissionHarness):
    """What restart already gets right, so a fix does not regress it."""

    def test_a_fresh_wave_submits_every_batch_once(self):
        self._run()
        for i in range(self.N_BATCHES):
            self.assertEqual(len(self._submissions_for(i)), 1,
                             "batch %d" % i)

    def test_a_done_batch_is_skipped(self):
        # This is the half that the subspace fingerprint makes safe: reuse of
        # a finished batch is verified rather than assumed.
        self._plant(0, "DONE")
        self._run()
        self.assertEqual(self._submissions_for(0), [],
                         "a DONE batch must not be resubmitted")
        self.assertEqual(len(self._submissions_for(1)), 1)

    def test_a_done_batch_keeps_its_wavefunction(self):
        d = self._plant(0, "DONE")
        self._run()
        self.assertTrue(os.path.exists(os.path.join(d, "matrixformwf.txt")))

    def test_a_failed_batch_is_retried(self):
        self._plant(0, "FAILED", with_wavefunction=False)
        self._run()
        self.assertEqual(len(self._submissions_for(0)), 1,
                         "a FAILED batch should be resubmitted")


class TestTheHazardItself(_BatchSubmissionHarness):
    """The orphan race, reproduced locally.

    `test_a_live_orphan_is_not_resubmitted_over` carries
    ``@unittest.expectedFailure``: it asserts the behaviour we *want*, which
    today's code does not have, so the suite stays green while the hazard is
    open. When the fix lands, unittest reports an **unexpected success**,
    which fails the run -- that is the point. Remove the decorator then.
    """

    def test_today_a_live_orphans_directory_is_submitted_into(self):
        # Characterization of CURRENT behaviour, not of desired behaviour:
        # the resumed parent submits a second job into the same directory the
        # orphan is writing to, and rewrites the det files there first.  This
        # test is expected to fail when the fix lands, alongside the tripwire
        # below -- both point here, which is where the decision is recorded.
        d = self._plant(0, ORPHAN_STATUS)
        self._run()
        self.assertEqual([wd for wd, _ in self.submitted].count(d), 1)
        self.assertTrue(os.path.exists(os.path.join(d, "AlphaDets.txt")),
                        "the resumed parent rewrote its det files into the "
                        "orphan's directory")

    def test_the_status_file_records_the_job_id_a_fix_could_probe(self):
        # Guards the premise of any fix: the information needed to detect a
        # live orphan is already on disk, so the fix is a liveness probe and
        # not a change to what gets written.
        d = self._plant(0, ORPHAN_STATUS)
        recorded = sqd_solver._read_status(
            os.path.join(d, "sbd_job.status"))
        self.assertTrue(recorded.startswith("RUNNING"))
        parts = recorded.split()
        self.assertGreaterEqual(len(parts), 2)
        self.assertTrue(parts[1].isdigit(),
                        "the status file should carry the Slurm job id")

    def test_a_running_status_is_not_mistaken_for_done(self):
        # Sanity on the other side, and stable across any fix: a live job's
        # status must never read as a finished batch, or the parent would
        # skip it and parse an unfinished dump.  Asserted on the status
        # string alone, deliberately -- what the submission loop then *does*
        # about it is the open question this file is about.
        d = self._plant(0, ORPHAN_STATUS)
        recorded = sqd_solver._read_status(os.path.join(d, "sbd_job.status"))
        self.assertFalse(recorded.startswith("DONE"))

    @unittest.expectedFailure
    def test_a_live_orphan_is_not_resubmitted_over(self):
        # THE HAZARD.  Batch 0's directory records a job that is still live.
        # A second SBD job submitted into it would share every output file
        # with the first.  The desired behaviour is to wait for that job, or
        # to refuse with a clear error -- not to submit over it.
        #
        # Expected to fail until the fix lands.  See this class's docstring.
        self._plant(0, ORPHAN_STATUS)
        self._run()
        self.assertEqual(
            self._submissions_for(0), [],
            "a second SBD job was submitted into a directory whose recorded "
            "job is still live; the two share AlphaDets.txt, "
            "matrixformwf.txt, the log and the status file")


if __name__ == "__main__":
    unittest.main()
