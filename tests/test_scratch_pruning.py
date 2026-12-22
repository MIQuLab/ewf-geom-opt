"""Scratch pruning: the shared primitives and the SCI_SBD / FCI_SBD policy.

The defect these tests exist for is not "pruning deletes the wrong file" but
"the knob is read by nobody".  `sqd.prune_scratch` silently did nothing under
`engine: upstream` for exactly that reason, and `sbd.prune_scratch` did not
exist at all on the SCI_SBD path.  So the wiring tests here -- that
`sbd_eigensolver` and `make_rdm12_sbd` actually invoke a pruner, and that they
do it only after the files have been read -- matter at least as much as the
policy tests.
"""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "Source"))

try:
    import scratch_pruning
except ImportError:  # pragma: no cover
    scratch_pruning = None

try:
    import numpy
    import external_sci
    HAVE_EXTERNAL_SCI = True
except Exception:  # pragma: no cover
    # Broad on purpose: external_sci imports pyscf, and a mismatched
    # scipy/numpy pairing raises AttributeError from inside scipy.sparse
    # rather than ImportError.  See tests/test_sqd_engine.py for the same
    # guard and the reason.
    HAVE_EXTERNAL_SCI = False


def touch(path, text="x"):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(path, "w") as fh:
        fh.write(text)


@unittest.skipIf(scratch_pruning is None, "scratch_pruning missing")
class TestResolvePruneLevel(unittest.TestCase):

    def test_the_three_levels_pass_through(self):
        for level in ("none", "safe", "aggressive"):
            self.assertEqual(
                scratch_pruning.resolve_prune_level({"prune_scratch": level}),
                level)

    def test_absent_means_none(self):
        self.assertEqual(scratch_pruning.resolve_prune_level({}), "none")

    def test_an_absent_config_block_means_none(self):
        # A solver whose config block is missing entirely must not raise at
        # the end of a solve that already produced its answer.
        for cfg in (None, {}, False):
            self.assertEqual(scratch_pruning.resolve_prune_level(cfg), "none")

    def test_case_and_whitespace_are_normalised(self):
        self.assertEqual(
            scratch_pruning.resolve_prune_level({"prune_scratch": " SAFE "}),
            "safe")

    def test_a_typo_degrades_to_none_not_to_aggressive(self):
        # The direction matters: a misspelling must never delete more than
        # was asked for.
        for bad in ("agressive", "all", "true", "yes", "1", ""):
            self.assertEqual(
                scratch_pruning.resolve_prune_level({"prune_scratch": bad}),
                "none", "%r should degrade to none" % bad)

    def test_the_key_is_configurable(self):
        self.assertEqual(
            scratch_pruning.resolve_prune_level({"other": "safe"},
                                                key="other"), "safe")


@unittest.skipIf(scratch_pruning is None, "scratch_pruning missing")
class TestTierOnePrimitive(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_it_removes_every_tier_one_file(self):
        for fn in scratch_pruning.PRUNE_SAFE_FILES:
            touch(os.path.join(self.tmp, fn))
        removed = scratch_pruning.prune_tier1(self.tmp)
        self.assertEqual(removed, len(scratch_pruning.PRUNE_SAFE_FILES))
        self.assertEqual(os.listdir(self.tmp), [])

    def test_it_never_touches_the_keep_always_set(self):
        for fn in scratch_pruning.KEEP_ALWAYS + ("matrixformwf.txt",
                                                 "fci_dump.txt"):
            touch(os.path.join(self.tmp, fn))
        scratch_pruning.prune_tier1(self.tmp)
        self.assertEqual(sorted(os.listdir(self.tmp)),
                         sorted(scratch_pruning.KEEP_ALWAYS
                                + ("matrixformwf.txt", "fci_dump.txt")))

    def test_a_missing_directory_is_not_an_error(self):
        self.assertEqual(
            scratch_pruning.prune_tier1(os.path.join(self.tmp, "nope")), 0)

    def test_try_remove_never_raises(self):
        self.assertEqual(
            scratch_pruning.try_remove(os.path.join(self.tmp, "absent")), 0)
        # A directory is not removable with os.remove; must be reported as 0
        # rather than propagating, since pruning runs after the answer exists.
        os.mkdir(os.path.join(self.tmp, "d"))
        self.assertEqual(
            scratch_pruning.try_remove(os.path.join(self.tmp, "d")), 0)

    def test_the_two_sets_do_not_overlap(self):
        self.assertEqual(
            set(scratch_pruning.PRUNE_SAFE_FILES)
            & set(scratch_pruning.KEEP_ALWAYS), set())


@unittest.skipUnless(HAVE_EXTERNAL_SCI, "external_sci / pyscf unavailable")
class TestSciCyclePruning(unittest.TestCase):
    """`prune_sci_cycle`, the per-SCI-cycle policy."""

    N_CYCLES = 4

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        # The two root files that must survive every level.
        touch(os.path.join(self.tmp, "fci_dump.txt"))
        touch(os.path.join(self.tmp, "sci_converged_wf000000"))
        for i in range(1, self.N_CYCLES + 1):
            self._make_cycle(i)

    def _make_cycle(self, i):
        """Lay down cycle ``i``'s directory as a finished SBD job leaves it."""
        d = os.path.join(self.tmp, "iter_%03d" % i)
        if not os.path.isdir(d):
            os.makedirs(d)
        for fn in (scratch_pruning.PRUNE_SAFE_FILES
                   + scratch_pruning.KEEP_ALWAYS
                   + ("matrixformwf.txt",)):
            touch(os.path.join(d, fn))

    def _wavefunctions(self):
        return sorted(i for i in range(1, self.N_CYCLES + 1)
                      if os.path.exists(os.path.join(
                          self.tmp, "iter_%03d" % i, "matrixformwf.txt")))

    def _run_all_cycles(self, level):
        for i in range(1, self.N_CYCLES + 1):
            external_sci.prune_sci_cycle(self.tmp, i, level)

    def test_none_removes_nothing(self):
        self._run_all_cycles("none")
        self.assertEqual(self._wavefunctions(), [1, 2, 3, 4])
        for i in range(1, self.N_CYCLES + 1):
            for fn in scratch_pruning.PRUNE_SAFE_FILES:
                self.assertTrue(os.path.exists(os.path.join(
                    self.tmp, "iter_%03d" % i, fn)), fn)

    def test_safe_takes_tier_one_and_keeps_every_wavefunction(self):
        self._run_all_cycles("safe")
        self.assertEqual(self._wavefunctions(), [1, 2, 3, 4],
                         "safe must not touch the wavefunctions")
        for i in range(1, self.N_CYCLES + 1):
            for fn in scratch_pruning.PRUNE_SAFE_FILES:
                self.assertFalse(os.path.exists(os.path.join(
                    self.tmp, "iter_%03d" % i, fn)), fn)

    def test_aggressive_keeps_only_the_latest_wavefunction(self):
        self._run_all_cycles("aggressive")
        self.assertEqual(self._wavefunctions(), [4],
                         "the converged (latest) cycle's wavefunction should "
                         "survive and the earlier ones should not")

    def test_aggressive_keeps_the_latest_at_every_point_in_the_loop(self):
        # The invariant is "exactly one wavefunction on disk, the newest",
        # which has to hold while the loop is still running too -- that is
        # what bounds peak disk usage by one cycle instead of all of them.
        # Cycles therefore appear one at a time here, as they really do.
        shutil.rmtree(self.tmp)
        os.makedirs(self.tmp)
        for i in range(1, self.N_CYCLES + 1):
            self._make_cycle(i)
            external_sci.prune_sci_cycle(self.tmp, i, "aggressive")
            self.assertEqual(self._wavefunctions(), [i],
                             "after cycle %d" % i)

    def test_the_logs_survive_aggressive(self):
        self._run_all_cycles("aggressive")
        for i in range(1, self.N_CYCLES + 1):
            for fn in scratch_pruning.KEEP_ALWAYS:
                self.assertTrue(os.path.exists(os.path.join(
                    self.tmp, "iter_%03d" % i, fn)),
                    "iter_%03d/%s was pruned" % (i, fn))

    def test_the_scratch_root_is_never_touched(self):
        # The FCIDUMP is re-read by every later cycle AND by the final RDM
        # job; sci_converged_wf000000 is what that job warm-starts from.
        # Losing either breaks a solve that pruning is supposed to be
        # invisible to.
        #
        # The decoys matter as much as the two real files: the pruners are
        # safe at the root partly *because* nothing there happens to carry a
        # Tier-1 name, which is a property of today's layout rather than an
        # enforced rule.  Planting those names here turns "the pruners only
        # ever descend into a cycle directory" into something a test can
        # fail on, instead of an accident that holds.
        for fn in scratch_pruning.PRUNE_SAFE_FILES + ("matrixformwf.txt",):
            touch(os.path.join(self.tmp, fn))
        self._run_all_cycles("aggressive")
        for fn in (("fci_dump.txt", "sci_converged_wf000000",
                    "matrixformwf.txt") + scratch_pruning.PRUNE_SAFE_FILES):
            self.assertTrue(os.path.exists(os.path.join(self.tmp, fn)),
                            "the scratch root's %s must survive pruning" % fn)

    def test_a_missing_cycle_directory_is_not_an_error(self):
        empty = os.path.join(self.tmp, "empty")
        os.makedirs(empty)
        self.assertEqual(
            external_sci.prune_sci_cycle(empty, 1, "aggressive"), 0)


@unittest.skipUnless(HAVE_EXTERNAL_SCI, "external_sci / pyscf unavailable")
class TestRdmDirPruning(unittest.TestCase):
    """`prune_sbd_rdm_dir`, used by the RDM job and by FCI_SBD."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.d = os.path.join(self.tmp, "rdm")
        os.makedirs(self.d)
        for fn in (scratch_pruning.PRUNE_SAFE_FILES
                   + scratch_pruning.KEEP_ALWAYS
                   + ("matrixformwf.txt", "1pRDM.txt", "2pRDM.txt",
                      "fci_dump.txt")):
            touch(os.path.join(self.d, fn))

    def _present(self, fn):
        return os.path.exists(os.path.join(self.d, fn))

    def test_none_removes_nothing(self):
        external_sci.prune_sbd_rdm_dir(self.d, "none")
        for fn in ("1pRDM.txt", "2pRDM.txt", "matrixformwf.txt",
                   "AlphaDets.txt"):
            self.assertTrue(self._present(fn), fn)

    def test_safe_keeps_the_rdms_and_the_wavefunction(self):
        external_sci.prune_sbd_rdm_dir(self.d, "safe")
        self.assertFalse(self._present("AlphaDets.txt"))
        for fn in ("1pRDM.txt", "2pRDM.txt", "matrixformwf.txt"):
            self.assertTrue(self._present(fn),
                            "safe must not delete %s" % fn)

    def test_aggressive_takes_the_parsed_rdms_and_the_dump(self):
        external_sci.prune_sbd_rdm_dir(self.d, "aggressive")
        for fn in ("1pRDM.txt", "2pRDM.txt", "matrixformwf.txt"):
            self.assertFalse(self._present(fn), "%s should be gone" % fn)

    def test_prune_wf_false_keeps_the_wavefunction(self):
        # FCI_SBD with need_civec: that dump is the returned CI vector's only
        # on-disk form, in a space too large to regenerate cheaply.
        external_sci.prune_sbd_rdm_dir(self.d, "aggressive", prune_wf=False)
        self.assertTrue(self._present("matrixformwf.txt"))
        self.assertFalse(self._present("2pRDM.txt"))

    def test_the_logs_and_the_fcidump_survive(self):
        external_sci.prune_sbd_rdm_dir(self.d, "aggressive")
        for fn in scratch_pruning.KEEP_ALWAYS + ("fci_dump.txt",):
            self.assertTrue(self._present(fn), "%s was pruned" % fn)


@unittest.skipUnless(HAVE_EXTERNAL_SCI, "external_sci / pyscf unavailable")
class TestPruningIsWiredIn(unittest.TestCase):
    """That the knob is actually *read* by the solve paths.

    The original defect on both the upstream-SQD and the SCI_SBD paths was a
    correct pruner that nothing ever called.  These tests drive the real
    functions with SBD and Slurm stubbed out, so they fail if the call is
    removed.
    """

    NORB = 4

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.read_order = []

        import sbd_wrapper

        def fake_submit(workdir, cmd, cfg, verbose=None, label="SBD"):
            # Stand in for the Slurm round trip: leave behind exactly what a
            # finished SBD job leaves behind.
            for fn in (scratch_pruning.PRUNE_SAFE_FILES
                       + scratch_pruning.KEEP_ALWAYS
                       + ("matrixformwf.txt", "1pRDM.txt", "2pRDM.txt")):
                touch(os.path.join(workdir, fn))
            return os.path.join(workdir, "sbd_solver_logfile.log")

        def fake_dense(workdir, strsa, strsb):
            # Record whether the wavefunction was still there when it was
            # read.  A pruner called too early would show up here rather
            # than as a missing file at the end.
            self.read_order.append(
                os.path.exists(os.path.join(workdir, "matrixformwf.txt")))
            return numpy.zeros((len(strsa), len(strsb)))

        self.built = []

        real_build = external_sci._build_sbd_command

        def spy_build(*a, **kw):
            self.built.append(kw)
            return "true"

        for mod, name, repl in (
                (external_sci, "_submit_sbd_and_wait", fake_submit),
                (external_sci, "_matrixform_to_dense", fake_dense),
                (external_sci, "_build_sbd_command", spy_build),
                (sbd_wrapper, "extract_energy", lambda p: -1.5),
                (sbd_wrapper, "get_rdm1_and_rdm2",
                 lambda w: (numpy.zeros((self.NORB, self.NORB)),
                            numpy.zeros((self.NORB,) * 4))),
        ):
            original = getattr(mod, name)
            setattr(mod, name, repl)
            self.addCleanup(setattr, mod, name, original)
        self.real_build = real_build

    def _cfg(self, level):
        return {"prune_scratch": level, "proc_type": 0, "slurm": {}}

    def _myci(self, level):
        class _MyCI:
            pass
        m = _MyCI()
        m._sbd_ci_strs = (numpy.array([3, 5]), numpy.array([3, 5]))
        m._sbd_norb = self.NORB
        m._sbd_ecore = 0.0
        m._sbd_iter = 0
        m.sbd_config = self._cfg(level)
        m.sbd_workdir = self.tmp
        m._sbd_fcidump = os.path.join(self.tmp, "fci_dump.txt")
        touch(m._sbd_fcidump)
        return m

    def _x0(self):
        return [numpy.zeros(4)]

    def test_the_cycle_solver_prunes_at_safe(self):
        m = self._myci("safe")
        external_sci.sbd_eigensolver(None, self._x0(), None, myci=m)
        self.assertFalse(
            os.path.exists(os.path.join(self.tmp, "iter_001",
                                        "AlphaDets.txt")),
            "sbd_eigensolver did not prune: sbd.prune_scratch is being "
            "ignored on the SCI_SBD path")

    def test_the_cycle_solver_does_not_prune_at_none(self):
        m = self._myci("none")
        external_sci.sbd_eigensolver(None, self._x0(), None, myci=m)
        self.assertTrue(os.path.exists(os.path.join(
            self.tmp, "iter_001", "AlphaDets.txt")))

    def test_the_wavefunction_is_read_before_it_is_pruned(self):
        m = self._myci("aggressive")
        for _ in range(3):
            external_sci.sbd_eigensolver(None, self._x0(), None, myci=m)
        self.assertEqual(self.read_order, [True, True, True],
                         "a cycle's wavefunction was pruned before "
                         "_matrixform_to_dense read it")
        # And across three cycles, only the newest dump remains.
        remaining = [i for i in (1, 2, 3)
                     if os.path.exists(os.path.join(
                         self.tmp, "iter_%03d" % i, "matrixformwf.txt"))]
        self.assertEqual(remaining, [3])

    def test_the_rdm_job_prunes_once_its_rdms_are_parsed(self):
        solver = external_sci.ExternalEigSelectedCI()
        solver.sbd_config = self._cfg("aggressive")
        solver.sbd_workdir = self.tmp
        solver._sbd_fcidump = os.path.join(self.tmp, "fci_dump.txt")
        touch(solver._sbd_fcidump)

        class _CiVec:
            _strs = (numpy.array([3, 5]), numpy.array([3, 5]))

        solver.make_rdm12_sbd(_CiVec(), self.NORB, (2, 2))
        rdm = os.path.join(self.tmp, "rdm")
        self.assertFalse(os.path.exists(os.path.join(rdm, "2pRDM.txt")),
                         "make_rdm12_sbd did not prune after parsing")
        self.assertTrue(os.path.exists(os.path.join(
            rdm, "sbd_solver_logfile.log")))

    def test_the_rdm_job_does_not_ask_sbd_for_a_wavefunction_dump(self):
        # It is never read, and on an acetone-sized cluster it is 7.1 MB per
        # fragment per geometry step.
        solver = external_sci.ExternalEigSelectedCI()
        solver.sbd_config = self._cfg("none")
        solver.sbd_workdir = self.tmp
        solver._sbd_fcidump = os.path.join(self.tmp, "fci_dump.txt")
        touch(solver._sbd_fcidump)

        class _CiVec:
            _strs = (numpy.array([3, 5]), numpy.array([3, 5]))

        solver.make_rdm12_sbd(_CiVec(), self.NORB, (2, 2))
        self.assertEqual(len(self.built), 1)
        self.assertIs(self.built[0].get("dump_wf"), False,
                      "the RDM job should pass dump_wf=False")

    def test_the_real_command_builder_honours_dump_wf(self):
        # Guards the assertion above: it is only meaningful if dump_wf=False
        # actually drops the flag from the SBD command line.
        cfg = {
            "proc_type": 0, "sbd_exe_path_cpu": "/bin/true",
            "sbd_block": 20, "sbd_dav_iteration": 100,
            "sbd_tolerance": 1e-8, "sbd_init": 0, "sbd_shuffle": 0,
            "sbd_carryover_ratio": 0.5, "sbd_adet_comm_size": 1,
            "sbd_bdet_comm_size": 1, "sbd_task_comm_size": 1,
            "sbd_omp_threads": 1, "cpus_per_batch": 8,
        }
        f = os.path.join(self.tmp, "f.txt")
        touch(f)
        with_dump = self.real_build(cfg, f, f, f, rdm=1, dump_wf=True)
        without = self.real_build(cfg, f, f, f, rdm=1, dump_wf=False)
        self.assertIn("--dump_matrix_form_wf", with_dump)
        self.assertNotIn("--dump_matrix_form_wf", without)


if __name__ == "__main__":
    unittest.main()
