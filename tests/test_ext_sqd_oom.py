"""Tests for the ext-SQD out-of-memory retry (`sqd.ext_sqd_oom_gpus_per_batch`).

`_submit_one_sbd_job` is replaced by a stub that "runs" the job: it writes the
SBD log and fails while the job has fewer GPUs than the subspace needs.  No SBD,
scheduler or GPU is involved.
"""

import os
import tempfile
import unittest
from unittest import mock

try:
    from ewf_geom_opt import sqd_solver
except ImportError:  # pragma: no cover
    sqd_solver = None


class _FakeSBD:
    """Records each submission; fails with `fail_text` in the log while the
    job has fewer than `need` GPUs."""

    def __init__(self, need, fail_text="terminate called after throwing an "
                                       "instance of 'thrust::system::detail::"
                                       "bad_alloc'\n  what():  std::bad_alloc: "
                                       "cudaErrorMemoryAllocation: out of memory\n"):
        self.need = need
        self.fail_text = fail_text
        self.calls = []

    def __call__(self, cfg, workdir, strsa, strsb, norb, with_rdm,
                 verbose=None, job_label="batch"):
        self.calls.append((int(cfg["gpus_per_batch"]), int(cfg["cpus_per_gpu"]),
                           job_label))
        log = os.path.join(workdir, "sbd_solver_logfile.log")
        with open(log, "w") as fh:
            if int(cfg["gpus_per_batch"]) < self.need:
                fh.write(self.fail_text)
            else:
                fh.write("ok\n")
        if int(cfg["gpus_per_batch"]) < self.need:
            raise RuntimeError("SQD extsqd job failed (FAILED 1)")
        return log


@unittest.skipIf(sqd_solver is None, "ewf_geom_opt.sqd_solver not importable")
class TestExtSqdOomRetry(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def run_job(self, cfg, fake):
        with mock.patch.object(sqd_solver, "_submit_one_sbd_job", fake):
            return sqd_solver._submit_ext_sqd_job(cfg, self.dir, None, None, 4,
                                                  with_rdm=True)

    def base(self, **kw):
        cfg = {"proc_type": 1, "gpus_per_batch": 1, "cpus_per_gpu": 4}
        cfg.update(kw)
        return cfg

    def test_unset_submits_once_and_raises_as_before(self):
        fake = _FakeSBD(need=2)
        with self.assertRaises(RuntimeError):
            self.run_job(self.base(), fake)
        self.assertEqual(fake.calls, [(1, 4, "extsqd")])

    def test_unset_leaves_an_earlier_log_in_place(self):
        log = os.path.join(self.dir, "sbd_solver_logfile.log")
        with open(log, "w") as fh:
            fh.write("earlier\n")
        fake = _FakeSBD(need=1)
        self.run_job(self.base(), fake)
        self.assertFalse(os.path.exists(log + ".earlier"))

    def test_one_retry_with_the_given_gpus(self):
        fake = _FakeSBD(need=2)
        self.run_job(self.base(ext_sqd_oom_gpus_per_batch=2), fake)
        # the rank count (1 x 4) is kept: 2 GPUs x 2 ranks
        self.assertEqual(fake.calls, [(1, 4, "extsqd"), (2, 2, "extsqd")])
        self.assertTrue(os.path.exists(
            os.path.join(self.dir, "sbd_solver_logfile.1gpu.log")))

    def test_doubles_up_to_the_maximum(self):
        fake = _FakeSBD(need=4)
        self.run_job(self.base(ext_sqd_oom_gpus_per_batch=2,
                               ext_sqd_oom_max_gpus=4), fake)
        self.assertEqual([c[0] for c in fake.calls], [1, 2, 4])
        for n in (1, 2):
            self.assertTrue(os.path.exists(
                os.path.join(self.dir, "sbd_solver_logfile.%dgpu.log" % n)))

    def test_stops_at_the_maximum(self):
        fake = _FakeSBD(need=8)
        with self.assertRaises(RuntimeError):
            self.run_job(self.base(ext_sqd_oom_gpus_per_batch=2,
                                   ext_sqd_oom_max_gpus=4), fake)
        self.assertEqual([c[0] for c in fake.calls], [1, 2, 4])

    def test_default_maximum_is_one_retry(self):
        fake = _FakeSBD(need=4)
        with self.assertRaises(RuntimeError):
            self.run_job(self.base(ext_sqd_oom_gpus_per_batch=2), fake)
        self.assertEqual([c[0] for c in fake.calls], [1, 2])

    def test_other_failures_are_not_retried(self):
        fake = _FakeSBD(need=2, fail_text="MPI_ABORT was invoked\n")
        with self.assertRaises(RuntimeError):
            self.run_job(self.base(ext_sqd_oom_gpus_per_batch=2), fake)
        self.assertEqual(len(fake.calls), 1)

    def test_each_marker_is_recognised(self):
        for text in ("out of memory", "cudaErrorMemoryAllocation",
                     "CUDA: Error in cuMemcpy"):
            fake = _FakeSBD(need=2, fail_text=text + "\n")
            self.run_job(self.base(ext_sqd_oom_gpus_per_batch=2), fake)
            self.assertEqual([c[0] for c in fake.calls], [1, 2], text)

    def test_cpu_build_is_not_retried(self):
        fake = _FakeSBD(need=2)
        with self.assertRaises(RuntimeError):
            self.run_job(self.base(proc_type=0, cpus_per_batch=8,
                                   ext_sqd_oom_gpus_per_batch=2), fake)
        self.assertEqual(len(fake.calls), 1)

    def test_ranks_per_gpu_can_be_set(self):
        fake = _FakeSBD(need=2)
        self.run_job(self.base(ext_sqd_oom_gpus_per_batch=2,
                               ext_sqd_oom_cpus_per_gpu=8), fake)
        self.assertEqual(fake.calls[1][:2], (2, 8))

    def test_first_retry_is_exactly_n_from_more_than_one_gpu(self):
        fake = _FakeSBD(need=3)
        self.run_job(self.base(gpus_per_batch=2, ext_sqd_oom_gpus_per_batch=3),
                     fake)
        # 2 x 4 = 8 ranks; on 3 GPUs 8 // 3 = 2 per GPU
        self.assertEqual(fake.calls, [(2, 4, "extsqd"), (3, 2, "extsqd")])

    def test_doubling_starts_from_n(self):
        fake = _FakeSBD(need=6)
        self.run_job(self.base(gpus_per_batch=2, ext_sqd_oom_gpus_per_batch=3,
                               ext_sqd_oom_max_gpus=6), fake)
        self.assertEqual([c[0] for c in fake.calls], [2, 3, 6])

    def test_n_not_above_gpus_per_batch_means_no_retry(self):
        for n in (2, 1):
            fake = _FakeSBD(need=8)
            with self.assertRaises(RuntimeError):
                self.run_job(self.base(gpus_per_batch=2,
                                       ext_sqd_oom_gpus_per_batch=n,
                                       ext_sqd_oom_max_gpus=8), fake)
            self.assertEqual(len(fake.calls), 1, n)

    def test_maximum_below_n_means_no_retry(self):
        fake = _FakeSBD(need=8)
        with self.assertRaises(RuntimeError):
            self.run_job(self.base(ext_sqd_oom_gpus_per_batch=4,
                                   ext_sqd_oom_max_gpus=2), fake)
        self.assertEqual(len(fake.calls), 1)

    def test_ranks_per_gpu_never_below_one(self):
        fake = _FakeSBD(need=8)
        self.run_job(self.base(cpus_per_gpu=2, ext_sqd_oom_gpus_per_batch=4,
                               ext_sqd_oom_max_gpus=8), fake)
        self.assertEqual(fake.calls[1:], [(4, 1, "extsqd"), (8, 1, "extsqd")])

    def test_last_attempts_log_keeps_its_name(self):
        fake = _FakeSBD(need=8)
        with self.assertRaises(RuntimeError):
            self.run_job(self.base(ext_sqd_oom_gpus_per_batch=2), fake)
        self.assertTrue(os.path.exists(
            os.path.join(self.dir, "sbd_solver_logfile.1gpu.log")))
        self.assertTrue(os.path.exists(
            os.path.join(self.dir, "sbd_solver_logfile.log")))
        self.assertFalse(os.path.exists(
            os.path.join(self.dir, "sbd_solver_logfile.2gpu.log")))

    def test_an_earlier_log_is_not_read_as_this_attempts_failure(self):
        log = os.path.join(self.dir, "sbd_solver_logfile.log")
        with open(log, "w") as fh:
            fh.write("out of memory\n")

        def fails_before_sbd(cfg, workdir, *a, **k):
            # a job that fails before SBD starts writes no log
            raise RuntimeError("SQD extsqd job failed (FAILED 1)")

        calls = []

        def stub(*a, **k):
            calls.append(1)
            return fails_before_sbd(*a, **k)

        with self.assertRaises(RuntimeError):
            self.run_job(self.base(ext_sqd_oom_gpus_per_batch=2), stub)
        self.assertEqual(len(calls), 1)
        self.assertTrue(os.path.exists(log + ".earlier"))


@unittest.skipIf(sqd_solver is None, "ewf_geom_opt.sqd_solver not importable")
class TestThePlainSqdJobIsLabelledAsItself(unittest.TestCase):
    """`sqd.ext_sqd: false` sends the *plain*-SQD final job through the same
    retry, and it must not be labelled "ext-SQD".

    This is the seam between two independently developed changes -- the
    `ext_sqd` knob and the out-of-memory retry -- so neither side's own tests
    could cover it.  The job label reaches the scheduler as the job name, and
    the tag is what the run log calls the job; an operator reading either one
    has no other way to tell which of the two subspaces was solved.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def run_plain(self, cfg, fake):
        with mock.patch.object(sqd_solver, "_submit_one_sbd_job", fake):
            return sqd_solver._submit_ext_sqd_job(
                cfg, self.dir, None, None, 4, with_rdm=True,
                job_label="plainsqd", tag="plain SQD")

    @staticmethod
    def base(**kw):
        cfg = {"proc_type": 1, "gpus_per_batch": 1, "cpus_per_gpu": 4}
        cfg.update(kw)
        return cfg

    def test_the_label_survives_the_no_retry_path(self):
        fake = _FakeSBD(need=1)
        self.run_plain(self.base(), fake)
        self.assertEqual(fake.calls, [(1, 4, "plainsqd")])

    def test_the_label_survives_a_cpu_build(self):
        fake = _FakeSBD(need=1)
        self.run_plain(self.base(proc_type=0, ext_sqd_oom_gpus_per_batch=2),
                       fake)
        self.assertEqual(fake.calls, [(1, 4, "plainsqd")])

    def test_the_label_survives_every_retry(self):
        fake = _FakeSBD(need=4)
        self.run_plain(
            self.base(ext_sqd_oom_gpus_per_batch=2, ext_sqd_oom_max_gpus=4),
            fake)
        self.assertEqual([c[0] for c in fake.calls], [1, 2, 4])
        self.assertEqual({c[2] for c in fake.calls}, {"plainsqd"})

    def test_the_retry_message_does_not_claim_ext_sqd(self):
        import contextlib
        import io
        fake = _FakeSBD(need=4)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.run_plain(
                self.base(ext_sqd_oom_gpus_per_batch=2,
                          ext_sqd_oom_max_gpus=4), fake)
        out = buf.getvalue()
        self.assertIn("[plain SQD] out of GPU memory", out)
        self.assertNotIn("ext-SQD", out)

    def test_a_misconfigured_retry_also_reports_the_right_job(self):
        """The two refusal notes are printed before any job is submitted."""
        import contextlib
        import io
        for kw in ({"ext_sqd_oom_gpus_per_batch": 1},
                   {"ext_sqd_oom_gpus_per_batch": 4, "ext_sqd_oom_max_gpus": 2}):
            with self.subTest(**kw):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.run_plain(self.base(**kw), _FakeSBD(need=1))
                self.assertIn("[plain SQD]", buf.getvalue())
                self.assertNotIn("ext-SQD", buf.getvalue())

    def test_ext_sqd_remains_the_default(self):
        """The defaults must still describe the augmented job, since that is
        every caller that does not pass the new arguments."""
        fake = _FakeSBD(need=1)
        with mock.patch.object(sqd_solver, "_submit_one_sbd_job", fake):
            sqd_solver._submit_ext_sqd_job(self.base(), self.dir, None, None,
                                           4, with_rdm=True)
        self.assertEqual(fake.calls, [(1, 4, "extsqd")])


if __name__ == "__main__":
    unittest.main()
