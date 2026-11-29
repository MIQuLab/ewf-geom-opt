"""Tests for the SQD engine switch and the upstream `sci_solver` adapter.

These cover the parts of the upstream migration that can be exercised without
SBD, Slurm, a GPU or a cluster -- which is most of the risk:

* `sqd_engine_settings` -- the config contract, including the guard that stops
  `batching: trim` being silently ignored by the legacy engine;
* `_write_best_batch_files` -- the on-disk handover to ext-SQD, which is the
  seam that lets ext-SQD stay engine-agnostic;
* `_make_sci_solver` -- the adapter fulfilling upstream's contract, with the
  SBD submission and parsing stubbed out.

What is *not* covered here is a real diagonalization: that needs SBD.  See
tests/fixtures/README.md.
"""

import json
import os
import shutil
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    from ewf_geom_opt import sqd_solver
except ImportError:  # pragma: no cover
    sqd_solver = None

try:
    from qiskit_addon_sqd.fermion import SCIResult, SCIState  # noqa: F401
    HAVE_UPSTREAM = True
except ImportError:
    HAVE_UPSTREAM = False


@unittest.skipIf(sqd_solver is None, "ewf_geom_opt.sqd_solver not importable")
class TestEngineSettings(unittest.TestCase):
    """The config contract for engine / batching / trim."""

    def test_defaults_are_the_published_path(self):
        """An untouched config must still mean the legacy engine.

        This is the guarantee that adding the upstream engine changed nothing
        for existing runs, including the archived campaigns.
        """
        s = sqd_solver.sqd_engine_settings({})
        self.assertEqual(s["engine"], "legacy")
        self.assertEqual(s["batching"], "standard")
        self.assertEqual(s["trim"], {})

    def test_upstream_with_trim_is_accepted(self):
        s = sqd_solver.sqd_engine_settings(
            {"engine": "upstream", "batching": "trim"})
        self.assertEqual((s["engine"], s["batching"]), ("upstream", "trim"))

    def test_upstream_with_standard_is_accepted(self):
        s = sqd_solver.sqd_engine_settings({"engine": "upstream"})
        self.assertEqual((s["engine"], s["batching"]), ("upstream", "standard"))

    def test_legacy_refuses_trim(self):
        """The guard that matters.

        The legacy engine implements only the standard schedule.  Accepting
        `batching: trim` there would report plain SQD numbers under a TrimSQD
        label -- the kind of mistake that survives into a paper.
        """
        with self.assertRaises(ValueError) as cm:
            sqd_solver.sqd_engine_settings({"batching": "trim"})
        self.assertIn("engine", str(cm.exception).lower())

    def test_case_and_whitespace_tolerated(self):
        s = sqd_solver.sqd_engine_settings(
            {"engine": " Upstream ", "batching": "TRIM"})
        self.assertEqual((s["engine"], s["batching"]), ("upstream", "trim"))

    def test_unknown_engine_and_batching_rejected(self):
        for cfg in ({"engine": "fast"}, {"batching": "aggressive"}):
            with self.subTest(cfg=cfg):
                with self.assertRaises(ValueError):
                    sqd_solver.sqd_engine_settings(cfg)

    def test_unknown_trim_key_rejected(self):
        # A typo in a nested block is otherwise invisible: it would be dropped
        # and the policy would run with its defaults.
        with self.assertRaises(ValueError) as cm:
            sqd_solver.sqd_engine_settings({
                "engine": "upstream", "batching": "trim",
                "trim": {"trim_ration": 0.2}})
        self.assertIn("trim_ration", str(cm.exception))

    def test_trim_keys_match_upstream_policy(self):
        """The accepted trim keys must be TrimPolicy's real parameters."""
        if not HAVE_UPSTREAM:
            self.skipTest("qiskit-addon-sqd not installed")
        import inspect
        from qiskit_addon_sqd.trim import TrimPolicy
        accepted = set(inspect.signature(TrimPolicy).parameters)
        for key in ("trim_ratio", "carryover_threshold", "carryover_ratio",
                    "max_strings_per_trim", "max_carryover"):
            with self.subTest(key=key):
                self.assertIn(key, accepted)


@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
class TestBestBatchHandover(unittest.TestCase):
    """`_write_best_batch_files` writes what `_run_ext_sqd` reads."""

    class FakeState:
        """Duck-typed SCIState: the writer only reads these three fields."""

        def __init__(self, amplitudes, ci_strs_a, ci_strs_b):
            self.amplitudes = amplitudes
            self.ci_strs_a = ci_strs_a
            self.ci_strs_b = ci_strs_b

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_arrays_are_parallel_and_correctly_paired(self):
        strs_a = np.array([5, 9], dtype=np.int64)
        strs_b = np.array([1, 2, 3], dtype=np.int64)
        amps = np.array([[0.1, 0.2, 0.3],
                         [0.4, 0.5, 0.6]])
        sqd_solver._write_best_batch_files(
            self.tmp, self.FakeState(amps, strs_a, strs_b))

        a = np.loadtxt(os.path.join(
            self.tmp, "address_alpha_for_lowest_energy_batch.txt"))
        b = np.loadtxt(os.path.join(
            self.tmp, "address_beta_for_lowest_energy_batch.txt"))
        v = np.loadtxt(os.path.join(
            self.tmp, "sci_vector_for_lowest_energy_batch.txt"))

        self.assertEqual(len(a), 6)
        self.assertEqual((len(a), len(b)), (len(v), len(v)))
        # Every (alpha, beta, amplitude) triple must agree with the
        # amplitudes[i][j] <-> (ci_strs_a[i], ci_strs_b[j]) declaration.
        for k in range(len(v)):
            i = int(np.where(strs_a == a[k])[0][0])
            j = int(np.where(strs_b == b[k])[0][0])
            self.assertAlmostEqual(v[k], amps[i][j], places=12)

    def test_every_pair_appears_exactly_once(self):
        strs_a = np.array([7, 8, 9], dtype=np.int64)
        strs_b = np.array([4, 5], dtype=np.int64)
        amps = np.arange(6, dtype=float).reshape(3, 2)
        sqd_solver._write_best_batch_files(
            self.tmp, self.FakeState(amps, strs_a, strs_b))
        a = np.loadtxt(os.path.join(
            self.tmp, "address_alpha_for_lowest_energy_batch.txt"))
        b = np.loadtxt(os.path.join(
            self.tmp, "address_beta_for_lowest_energy_batch.txt"))
        pairs = sorted(zip(a.astype(int), b.astype(int)))
        expected = sorted((int(x), int(y)) for x in strs_a for y in strs_b)
        self.assertEqual(pairs, expected)

    def test_mismatched_shapes_are_caught(self):
        # Guards the writer against a future SCIState whose amplitude shape
        # stops matching its string arrays.
        with self.assertRaises(Exception):
            sqd_solver._write_best_batch_files(
                self.tmp,
                self.FakeState(np.zeros((2, 2)),
                               np.array([1, 2], dtype=np.int64),
                               np.array([1, 2, 3], dtype=np.int64)))


@unittest.skipUnless(HAVE_UPSTREAM, "qiskit-addon-sqd not installed")
@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
class TestSciSolverAdapter(unittest.TestCase):
    """The adapter satisfies upstream's `sci_solver` contract.

    SBD is stubbed: what is under test is the translation between our batch
    dicts and upstream's SCIResult/SCIState, which is where a silent error
    would corrupt every energy downstream.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.norb, self.nelec = 4, (2, 2)
        self.submitted = []

        self.strs_a = np.array([3, 5], dtype=np.int64)
        self.strs_b = np.array([3, 6], dtype=np.int64)
        self.amps = np.array([[0.9, 0.1], [0.2, 0.3]])
        self.occ = (np.array([1.0, 0.9, 0.1, 0.0]),
                    np.array([1.0, 0.8, 0.2, 0.0]))

        def fake_submit(cfg, batch_workdirs, ci_strings, norb, with_rdm,
                        verbose=None, job_label="batch"):
            self.submitted.append({
                "dirs": list(batch_workdirs),
                "ci_strings": ci_strings,
                "norb": norb,
                "with_rdm": with_rdm,
            })

        def fake_parse(workdir, norb, nelec, with_rdm):
            return {
                "energy": -1.25,
                "sci_coeff_flat": self.amps.reshape(-1).copy(),
                "ci_strs_a_unique": self.strs_a,
                "ci_strs_b_unique": self.strs_b,
                "ci_strs_a_nonunique": np.repeat(self.strs_a, 2),
                "ci_strs_b_nonunique": np.tile(self.strs_b, 2),
                "occupancies": self.occ,
            }

        for name, fn in (("_submit_batches_in_parallel", fake_submit),
                         ("_parse_sbd_batch_outputs", fake_parse)):
            original = getattr(sqd_solver, name)
            setattr(sqd_solver, name, fn)
            self.addCleanup(setattr, sqd_solver, name, original)

        self.solver = sqd_solver._make_sci_solver(
            {"__fcidump_path": "/nonexistent/fcidump"}, self.tmp)

    def _hcore(self):
        return np.zeros((self.norb, self.norb))

    def _eri(self):
        n = self.norb
        return np.zeros((n, n, n, n))

    def test_returns_one_sciresult_per_subspace(self):
        ci_strings = [(self.strs_a, self.strs_b)] * 3
        results = self.solver(ci_strings, self._hcore(), self._eri(),
                              self.norb, self.nelec)
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertIsInstance(r, SCIResult)
            self.assertAlmostEqual(r.energy, -1.25)

    def test_sci_state_is_well_formed(self):
        results = self.solver([(self.strs_a, self.strs_b)], self._hcore(),
                              self._eri(), self.norb, self.nelec)
        state = results[0].sci_state
        # SCIState validates its own dimensions in __post_init__, so merely
        # constructing it proves amplitudes/strings agree.
        self.assertEqual(state.amplitudes.shape,
                         (len(self.strs_a), len(self.strs_b)))
        self.assertEqual(state.norb, self.norb)
        self.assertEqual(state.nelec, self.nelec)
        np.testing.assert_array_equal(state.ci_strs_a, self.strs_a)
        np.testing.assert_array_equal(state.ci_strs_b, self.strs_b)
        np.testing.assert_allclose(state.amplitudes, self.amps)

    def test_occupancies_are_passed_through(self):
        results = self.solver([(self.strs_a, self.strs_b)], self._hcore(),
                              self._eri(), self.norb, self.nelec)
        occ_a, occ_b = results[0].orbital_occupancies
        np.testing.assert_allclose(occ_a, self.occ[0])
        np.testing.assert_allclose(occ_b, self.occ[1])

    def test_rdms_are_not_requested_during_the_loop(self):
        """SBD runs --rdm 0 in the loop; only ext-SQD needs RDMs."""
        self.solver([(self.strs_a, self.strs_b)], self._hcore(), self._eri(),
                    self.norb, self.nelec)
        self.assertFalse(self.submitted[0]["with_rdm"])

    def test_each_call_gets_its_own_directory(self):
        """A policy may ask for several rounds, so calls must not collide.

        TrimPolicy asks for two rounds per iteration and upstream does not
        say which round it is in, so the adapter numbers its own calls.
        """
        for _ in range(3):
            self.solver([(self.strs_a, self.strs_b)] * 2, self._hcore(),
                        self._eri(), self.norb, self.nelec)
        all_dirs = [d for call in self.submitted for d in call["dirs"]]
        self.assertEqual(len(all_dirs), 6)
        self.assertEqual(len(set(all_dirs)), 6, "batch directories collided")
        for d in all_dirs:
            self.assertTrue(os.path.isdir(d))

    def test_norb_mismatch_is_rejected(self):
        """The FCIDUMP must describe the Hamiltonian upstream is passing.

        SBD reads the integrals from the FCIDUMP, not from the tensors, so a
        disagreement would otherwise yield confident energies for the wrong
        Hamiltonian.
        """
        with self.assertRaises(ValueError):
            self.solver([(self.strs_a, self.strs_b)],
                        np.zeros((self.norb + 1, self.norb + 1)),
                        self._eri(), self.norb, self.nelec)


@unittest.skipUnless(HAVE_UPSTREAM, "qiskit-addon-sqd not installed")
@unittest.skipIf(sqd_solver is None, "solver missing")
class TestUpstreamEngineGuards(unittest.TestCase):

    def test_restart_is_refused_with_a_clear_message(self):
        """Better to refuse than to silently redo finished work."""
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        with self.assertRaises(NotImplementedError) as cm:
            sqd_solver._run_sqd_iterations_upstream(
                sqd_cfg={"engine": "upstream"}, sqd_workdir=tmp, norb=4,
                nelec=(2, 2), fcidump_path=os.path.join(tmp, "fcidump"),
                count_dict_path=os.path.join(tmp, "count_dict.txt"),
                restart=True)
        msg = str(cm.exception)
        self.assertIn("restart", msg.lower())
        self.assertIn("legacy", msg)


if __name__ == "__main__":
    unittest.main()
