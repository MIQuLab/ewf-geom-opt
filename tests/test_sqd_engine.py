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

import glob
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
@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
class TestUpstreamKwargs(unittest.TestCase):
    """What `_run_sqd_iterations_upstream` actually passes to upstream.

    This runs the whole function with `diagonalize_fermionic_hamiltonian`
    stubbed, so it exercises the real FCIDUMP read, the real counts parse and
    the real kwargs assembly without SBD or a cluster.  The kwargs are where
    an engine mismatch hides: a missing `include_configurations` makes the two
    engines build different subspaces from iteration 1, and passing
    `carryover_threshold` alongside a `policy` is a ValueError upstream.
    """

    norb, nelec = 4, (2, 2)

    def setUp(self):
        try:
            from pyscf.tools import fcidump
        except ImportError:
            self.skipTest("PySCF not installed")

        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

        n = self.norb
        rng = np.random.default_rng(0)
        h1 = rng.normal(size=(n, n))
        h1 = h1 + h1.T
        h2 = np.zeros((n, n, n, n))
        for i in range(n):
            h2[i, i, i, i] = 0.5
        self.fcidump_path = os.path.join(self.tmp, "fci_dump.txt")
        fcidump.from_integrals(self.fcidump_path, h1, h2, n,
                               sum(self.nelec), ms=0)

        # A handful of bitstrings with the right Hamming weights; the layout is
        # beta in the left half, alpha in the right, as the solver assumes.
        counts = {"00110011": 500, "01010101": 300, "10011001": 200}
        self.count_path = os.path.join(self.tmp, "count_dict.txt")
        with open(self.count_path, "w") as fh:
            json.dump(counts, fh)

        self.captured = {}

        from qiskit_addon_sqd import fermion as upstream_fermion
        from qiskit_addon_sqd.fermion import SCIResult, SCIState

        strs = np.array([3, 5, 6], dtype=np.int64)
        amps = np.eye(3) * 0.5

        def fake_diagonalize(one_body, two_body, bit_array, **kwargs):
            self.captured.clear()
            self.captured.update(kwargs)
            self.captured["_one_body_shape"] = one_body.shape
            self.captured["_two_body_shape"] = two_body.shape
            self.captured["_bit_array"] = bit_array
            return SCIResult(
                energy=-1.5,
                sci_state=SCIState(amplitudes=amps, ci_strs_a=strs,
                                   ci_strs_b=strs, norb=self.norb,
                                   nelec=self.nelec),
                orbital_occupancies=(np.ones(self.norb), np.ones(self.norb)),
            )

        original = upstream_fermion.diagonalize_fermionic_hamiltonian
        upstream_fermion.diagonalize_fermionic_hamiltonian = fake_diagonalize
        self.addCleanup(
            setattr, upstream_fermion,
            "diagonalize_fermionic_hamiltonian", original)

    def _run(self, **cfg):
        base = {"engine": "upstream", "seed": 1234,
                "__fcidump_path": self.fcidump_path}
        base.update(cfg)
        return sqd_solver._run_sqd_iterations_upstream(
            sqd_cfg=base, sqd_workdir=self.tmp, norb=self.norb,
            nelec=self.nelec, fcidump_path=self.fcidump_path,
            count_dict_path=self.count_path)

    def test_sampling_weights_survive_as_a_bitarray(self):
        """The measured probabilities must reach upstream, not be flattened.

        Regression test for a silent bug: `bit_array` accepts an ndarray and
        reads it as *raw shots*, deriving probabilities from row multiplicity.
        Passing `counts_to_arrays(counts)[0]`, whose duplicates are already
        collapsed, therefore gave every configuration equal weight -- the loop
        sampled uniformly over the postselected configurations instead of by
        the measured distribution.  It still converged to a plausible energy,
        which is exactly why this needs a test rather than a code comment.
        """
        self._run()
        ba = self.captured["_bit_array"]
        # Raw shots, not distinct configurations.
        self.assertEqual(int(ba.num_shots), 1000)
        self.assertEqual(int(ba.num_bits), 2 * self.norb)

        from qiskit_addon_sqd.counts import bit_array_to_arrays
        _, probs = bit_array_to_arrays(ba)
        probs = np.asarray(probs)
        # The counts in setUp are 500 / 300 / 200, so the probabilities must
        # be three distinct values, not one.
        self.assertEqual(len(np.unique(probs)), 3,
                         "the sampling weights were flattened")
        self.assertAlmostEqual(float(probs.max()), 0.5, places=6)
        self.assertAlmostEqual(float(probs.min()), 0.2, places=6)

    def test_shot_total_mismatch_is_caught(self):
        """The guard fires when the shot total is not the measurement count.

        That mismatch is the signature of handing upstream collapsed rows
        instead of raw shots, so the guard has to be the thing that stops it
        rather than a comment asking the next person not to.
        """
        import qiskit.primitives.containers.bit_array as ba_mod

        class WrongBitArray:
            num_shots = 3          # distinct configurations, not shots
            num_bits = 2 * self.norb

            @classmethod
            def from_counts(cls, counts, num_bits=None):
                return cls()

        original = ba_mod.BitArray
        ba_mod.BitArray = WrongBitArray
        self.addCleanup(setattr, ba_mod, "BitArray", original)

        with self.assertRaises(AssertionError) as cm:
            self._run()
        self.assertIn("sampling weights", str(cm.exception))

    def test_integrals_are_read_from_the_fcidump(self):
        self._run()
        self.assertEqual(self.captured["_one_body_shape"],
                         (self.norb, self.norb))
        self.assertEqual(self.captured["_two_body_shape"],
                         (self.norb,) * 4)

    def test_hf_string_is_forwarded_as_include_configurations(self):
        """The legacy engine pins HF into every subspace; so must this one.

        Upstream's `include_configurations` has the same "goes into every
        subspace" semantics as the legacy include_a/include_b.  Without it the
        two engines diverge at iteration 1 for a reason that has nothing to do
        with the loop.
        """
        self._run(add_hf_string=True)
        inc = self.captured["include_configurations"]
        self.assertIsInstance(inc, tuple)
        hf = sqd_solver._hf_address(self.norb, self.nelec[0])
        self.assertEqual(inc, ([hf], [hf]))

    def test_hf_string_can_be_switched_off(self):
        self._run(add_hf_string=False)
        self.assertIsNone(self.captured["include_configurations"])

    def test_seed_is_forwarded(self):
        """Without this the comparison against the legacy engine is void."""
        self._run(seed=4321)
        self.assertEqual(self.captured["seed"], 4321)

    def test_standard_batching_passes_carryover_threshold_and_no_policy(self):
        self._run(batching="standard", carryover_threshold=2.5e-4)
        self.assertEqual(self.captured["carryover_threshold"], 2.5e-4)
        self.assertNotIn("policy", self.captured)

    def test_trim_batching_passes_a_policy_and_not_the_threshold(self):
        """Upstream raises ValueError if both are given."""
        self._run(batching="trim", carryover_threshold=2.5e-4)
        self.assertNotIn("carryover_threshold", self.captured)
        from qiskit_addon_sqd.trim import TrimPolicy
        self.assertIsInstance(self.captured["policy"], TrimPolicy)
        # The cluster's threshold is forwarded into the policy instead.
        self.assertAlmostEqual(
            self.captured["policy"].carryover_threshold, 2.5e-4)

    def test_trim_block_overrides_the_forwarded_threshold(self):
        self._run(batching="trim", carryover_threshold=2.5e-4,
                  trim={"carryover_threshold": 9.0e-4, "trim_ratio": 0.2})
        self.assertAlmostEqual(
            self.captured["policy"].carryover_threshold, 9.0e-4)

    def test_best_batch_files_are_written_for_ext_sqd(self):
        """The on-disk handover must exist, or ext-SQD has no input."""
        result = self._run()
        for name in ("address_alpha_for_lowest_energy_batch.txt",
                     "address_beta_for_lowest_energy_batch.txt",
                     "sci_vector_for_lowest_energy_batch.txt"):
            with self.subTest(file=name):
                self.assertTrue(os.path.isfile(os.path.join(self.tmp, name)))
        self.assertAlmostEqual(result["best"]["energy"], -1.5)

    def test_returns_the_legacy_contract(self):
        result = self._run()
        self.assertIn("best", result)
        self.assertIn("history", result)
        for key in ("energy", "sci_coeff_flat", "ci_strs_a_unique",
                    "ci_strs_b_unique", "ci_strs_a_nonunique",
                    "ci_strs_b_nonunique", "occupancies"):
            with self.subTest(key=key):
                self.assertIn(key, result["best"])


@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
class TestRestartFingerprint(unittest.TestCase):
    """Restart for the upstream engine is *replay*, so it must be guarded.

    `_submit_batches_in_parallel` skips any batch whose status file reads DONE
    **without checking what determinants that batch held**.  So a replay that
    asks for different subspaces than the interrupted run would silently be
    served the old energies.  The fingerprint is what makes that impossible,
    and these tests cover the three outcomes: reuse, refuse, and wipe.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.ci = [(np.array([3, 5], dtype=np.int64),
                    np.array([3, 6], dtype=np.int64)),
                   (np.array([5, 6], dtype=np.int64),
                    np.array([3, 5], dtype=np.int64))]
        self.submitted = []

        def fake_submit(cfg, batch_workdirs, ci_strings, norb, with_rdm,
                        verbose=None, job_label="batch"):
            self.submitted.append(list(batch_workdirs))
            for w in batch_workdirs:
                with open(os.path.join(w, "sbd_job.status"), "w") as fh:
                    fh.write("DONE\n")

        def fake_parse(workdir, norb, nelec, with_rdm):
            a = np.array([3, 5], dtype=np.int64)
            b = np.array([3, 6], dtype=np.int64)
            return {"energy": -1.0,
                    "sci_coeff_flat": np.array([1.0, 0.0, 0.0, 0.0]),
                    "ci_strs_a_unique": a, "ci_strs_b_unique": b,
                    "occupancies": (np.ones(4), np.ones(4))}

        for name, fn in (("_submit_batches_in_parallel", fake_submit),
                         ("_parse_sbd_batch_outputs", fake_parse)):
            original = getattr(sqd_solver, name)
            setattr(sqd_solver, name, fn)
            self.addCleanup(setattr, sqd_solver, name, original)

    def _solver(self, restart, seed=7):
        return sqd_solver._make_sci_solver(
            {"__fcidump_path": "/nonexistent"}, self.tmp,
            restart=restart, seed=seed)

    def _run_once(self, solver):
        if not HAVE_UPSTREAM:
            self.skipTest("qiskit-addon-sqd not installed")
        return solver(self.ci, np.zeros((4, 4)), np.zeros((4,) * 4), 4, (2, 2))

    def test_fingerprint_is_stable_and_order_sensitive(self):
        fp = sqd_solver._subspace_fingerprint
        self.assertEqual(fp(self.ci), fp(self.ci))
        swapped = [(b, a) for a, b in self.ci]
        self.assertNotEqual(fp(self.ci), fp(swapped),
                            "alpha/beta swap must change the fingerprint")
        grown = [(np.append(a, 99), b) for a, b in self.ci]
        self.assertNotEqual(fp(self.ci), fp(grown))

    def test_fingerprint_is_written_on_a_fresh_run(self):
        self._run_once(self._solver(restart=False))
        path = os.path.join(self.tmp, "upstream_call_0001",
                            "subspace_fingerprint.json")
        self.assertTrue(os.path.isfile(path))
        with open(path) as fh:
            doc = json.load(fh)
        self.assertEqual(doc["sha256"],
                         sqd_solver._subspace_fingerprint(self.ci))
        self.assertEqual(doc["seed"], 7)
        self.assertEqual(doc["n_batches"], 2)

    def test_restart_reuses_a_matching_call(self):
        self._run_once(self._solver(restart=False))
        first = len(self.submitted)
        # Replay: same subspaces, batches already DONE -> nothing resubmitted
        # by our stub beyond the one call, and no error.
        self._run_once(self._solver(restart=True))
        self.assertEqual(len(self.submitted), first + 1,
                         "the solver should still delegate to the submitter, "
                         "which is what skips the DONE batches")

    def test_restart_refuses_a_diverged_replay(self):
        """The guard that stops a wrong energy being reported."""
        self._run_once(self._solver(restart=False))
        diverged = [(np.array([3, 5, 9], dtype=np.int64),
                     np.array([3, 6], dtype=np.int64)),
                    (np.array([5, 6], dtype=np.int64),
                     np.array([3, 5], dtype=np.int64))]
        solver = self._solver(restart=True)
        with self.assertRaises(RuntimeError) as cm:
            solver(diverged, np.zeros((4, 4)), np.zeros((4,) * 4), 4, (2, 2))
        msg = str(cm.exception)
        self.assertIn("diverged", msg)
        self.assertIn("no-restart", msg)

    def test_restart_refuses_a_call_without_a_fingerprint(self):
        """An older or hand-made directory cannot be verified, so is refused."""
        call = os.path.join(self.tmp, "upstream_call_0001", "batch_0")
        os.makedirs(call)
        with open(os.path.join(call, "sbd_job.status"), "w") as fh:
            fh.write("DONE\n")
        solver = self._solver(restart=True)
        with self.assertRaises(RuntimeError) as cm:
            self._run_once(solver)
        self.assertIn("subspace_fingerprint.json", str(cm.exception))

    def test_a_fresh_run_wipes_a_previous_attempt(self):
        """restart=False must not inherit DONE batches from an old attempt."""
        stale = os.path.join(self.tmp, "upstream_call_0001", "batch_0")
        os.makedirs(stale)
        marker = os.path.join(stale, "leftover.txt")
        with open(marker, "w") as fh:
            fh.write("from a previous run\n")
        self._run_once(self._solver(restart=False))
        self.assertFalse(os.path.exists(marker),
                         "the stale attempt should have been removed")


@unittest.skipUnless(HAVE_UPSTREAM, "qiskit-addon-sqd not installed")
@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
class TestReplayIsDeterministic(unittest.TestCase):
    """The premise restart rests on: a seeded replay asks for the same work.

    Everything else about restart assumes this.  Here the **real** upstream
    loop runs -- real postselection, real subsampling, real configuration
    recovery -- with only the SBD submission and parsing stubbed, so what is
    under test is whether replaying the loop with the same seed reconstructs
    the same subspaces call for call.

    If upstream ever changes how it consumes the RNG, this fails, and restart
    for this engine has to be revisited.
    """

    # 8 orbitals, 4 electrons per spin: C(8,4) = 70 strings per spin sector.
    # Deliberately not smaller -- with a handful of orbitals every seed draws
    # the same strings and the seed-sensitivity test below passes vacuously.
    norb, nelec = 8, (4, 4)

    def setUp(self):
        try:
            from pyscf.tools import fcidump
        except ImportError:
            self.skipTest("PySCF not installed")
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

        n = self.norb
        rng = np.random.default_rng(3)
        h1 = rng.normal(size=(n, n))
        h1 = h1 + h1.T
        h2 = np.zeros((n, n, n, n))
        for i in range(n):
            h2[i, i, i, i] = 0.5
        self.fcidump_path = os.path.join(self.tmp, "fci_dump.txt")
        fcidump.from_integrals(self.fcidump_path, h1, h2, n, sum(self.nelec),
                               ms=0)

        # A pool of valid bitstrings with uneven counts, large enough that
        # two seeds draw different subsets of it.
        import itertools
        half = ["".join(b) for b in itertools.permutations("11110000")]
        half = sorted(set(h for h in half if h.count("1") == self.nelec[0]))
        counts = {}
        for i, (beta, alpha) in enumerate(
                itertools.islice(itertools.product(half, half), 0, 400, 3)):
            counts[beta + alpha] = int(10 + (i * 37) % 90)
        self.count_path = os.path.join(self.tmp, "count_dict.txt")
        with open(self.count_path, "w") as fh:
            json.dump(counts, fh)
        self.assertGreater(len(counts), 100)

        def fake_submit(cfg, batch_workdirs, ci_strings, norb, with_rdm,
                        verbose=None, job_label="batch"):
            for w in batch_workdirs:
                with open(os.path.join(w, "sbd_job.status"), "w") as fh:
                    fh.write("DONE\n")

        def fake_parse(workdir, norb, nelec, with_rdm):
            # Deterministic, so the occupancies feeding the next iteration's
            # configuration recovery are identical on a replay.
            a = np.array([15, 23, 27, 29], dtype=np.int64)
            return {"energy": -1.0,
                    "sci_coeff_flat": np.eye(4).reshape(-1),
                    "ci_strs_a_unique": a, "ci_strs_b_unique": a,
                    "occupancies": (np.full(self.norb, 0.5),
                                    np.full(self.norb, 0.5))}

        for name, fn in (("_submit_batches_in_parallel", fake_submit),
                         ("_parse_sbd_batch_outputs", fake_parse)):
            original = getattr(sqd_solver, name)
            setattr(sqd_solver, name, fn)
            self.addCleanup(setattr, sqd_solver, name, original)

    def _run(self, workdir, restart, seed=20261130):
        os.makedirs(workdir, exist_ok=True)
        return sqd_solver._run_sqd_iterations_upstream(
            sqd_cfg={"engine": "upstream", "seed": seed, "iterations": 2,
                     "n_batches": 2, "samples_per_batch": 20,
                     "symmetrize_spin": True,
                     "__fcidump_path": self.fcidump_path},
            sqd_workdir=workdir, norb=self.norb, nelec=self.nelec,
            fcidump_path=self.fcidump_path,
            count_dict_path=self.count_path, restart=restart)

    def _fingerprints(self, workdir):
        out = {}
        for d in sorted(glob.glob(os.path.join(workdir, "upstream_call_*"))):
            doc = sqd_solver._read_fingerprint(
                os.path.join(d, "subspace_fingerprint.json"))
            out[os.path.basename(d)] = doc["sha256"] if doc else None
        return out

    def test_same_seed_gives_the_same_subspaces(self):
        a = os.path.join(self.tmp, "run_a")
        b = os.path.join(self.tmp, "run_b")
        self._run(a, restart=False)
        self._run(b, restart=False)
        fa, fb = self._fingerprints(a), self._fingerprints(b)
        self.assertTrue(fa, "no calls were recorded")
        self.assertEqual(fa, fb,
                         "two runs with the same seed asked for different "
                         "subspaces, so a replay cannot be relied on")

    def test_a_different_seed_gives_different_subspaces(self):
        """Guards the test above from passing vacuously."""
        a = os.path.join(self.tmp, "seed_a")
        b = os.path.join(self.tmp, "seed_b")
        self._run(a, restart=False, seed=1)
        self._run(b, restart=False, seed=2)
        self.assertNotEqual(self._fingerprints(a), self._fingerprints(b))

    def test_restart_replays_without_complaint(self):
        w = os.path.join(self.tmp, "resumed")
        self._run(w, restart=False)
        before = self._fingerprints(w)
        # The replay must accept every call directory it finds.
        self._run(w, restart=True)
        self.assertEqual(before, self._fingerprints(w))

    def test_restart_detects_a_changed_seed(self):
        """The realistic way a replay diverges: someone edits sqd.seed."""
        w = os.path.join(self.tmp, "changed_seed")
        self._run(w, restart=False, seed=1234)
        with self.assertRaises(RuntimeError) as cm:
            self._run(w, restart=True, seed=4321)
        self.assertIn("diverged", str(cm.exception))


@unittest.skipUnless(HAVE_UPSTREAM, "qiskit-addon-sqd not installed")
@unittest.skipIf(sqd_solver is None, "solver missing")
class TestUpstreamEngineGuards(unittest.TestCase):

    def test_restart_without_a_seed_is_refused(self):
        """Restart is replay, and replay needs a fixed seed to be sound.

        Without one the replay draws different determinants while the
        finished batches on disk hold the old ones -- and the batch submitter
        skips DONE batches without inspecting them, so the run would report a
        confident, wrong energy.  Refusing is the only safe answer.
        """
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        with self.assertRaises(ValueError) as cm:
            sqd_solver._run_sqd_iterations_upstream(
                sqd_cfg={"engine": "upstream"}, sqd_workdir=tmp, norb=4,
                nelec=(2, 2), fcidump_path=os.path.join(tmp, "fcidump"),
                count_dict_path=os.path.join(tmp, "count_dict.txt"),
                restart=True)
        msg = str(cm.exception)
        self.assertIn("sqd.seed", msg)
        self.assertIn("legacy", msg)

    def test_restart_with_a_seed_gets_past_the_seed_check(self):
        """With a seed set, restart proceeds (and fails later, on real I/O).

        The point is only that the seed guard no longer blocks it; the next
        thing it needs is a FCIDUMP that exists.
        """
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        with self.assertRaises(Exception) as cm:
            sqd_solver._run_sqd_iterations_upstream(
                sqd_cfg={"engine": "upstream", "seed": 11}, sqd_workdir=tmp,
                norb=4, nelec=(2, 2),
                fcidump_path=os.path.join(tmp, "missing_fcidump"),
                count_dict_path=os.path.join(tmp, "count_dict.txt"),
                restart=True)
        self.assertNotIsInstance(cm.exception, ValueError)


@unittest.skipIf(sqd_solver is None, "ewf_geom_opt.sqd_solver not importable")
class TestPruneLevel(unittest.TestCase):
    """`sqd.prune_scratch` is normalised the same way for both engines."""

    def test_absent_means_none(self):
        self.assertEqual(sqd_solver.resolve_prune_level({}), "none")

    def test_known_levels_pass_through(self):
        for level in ("none", "safe", "aggressive"):
            self.assertEqual(
                sqd_solver.resolve_prune_level({"prune_scratch": level}),
                level)

    def test_case_and_whitespace_tolerated(self):
        self.assertEqual(
            sqd_solver.resolve_prune_level({"prune_scratch": "  Aggressive "}),
            "aggressive")

    def test_a_typo_degrades_to_none_and_never_to_more(self):
        # Pruning deletes files, so an unrecognised value must fall back to
        # the level that deletes nothing -- not to a default that deletes.
        for bad in ("agressive", "all", "yes", "1", ""):
            self.assertEqual(
                sqd_solver.resolve_prune_level({"prune_scratch": bad}),
                "none")


@unittest.skipIf(sqd_solver is None, "ewf_geom_opt.sqd_solver not importable")
class TestUpstreamPruning(unittest.TestCase):
    """Tier-1 pruning of `upstream_call_<NNNN>/`, and the Tier-2 refusal.

    `prune_scratch` used to be read only by the legacy loop, so under
    `engine: upstream` it silently did nothing at all.  These tests pin down
    both halves of the fix: that Tier 1 now really happens, and that Tier 2
    deliberately does NOT -- a restart replays upstream's loop and must be
    able to re-serve every batch's wavefunction from these directories.
    """

    #: Everything a replay needs, plus the logs we promise never to prune.
    KEEP = ("matrixformwf.txt", "sbd_solver_logfile.log", "sbd_job.status",
            "slurm.out", "slurm.err", "slurm_job_id.txt")

    def _call_dir(self, n_batches=3, pad=False):
        call = os.path.join(self.tmp, "upstream_call_0001")
        for j in range(n_batches):
            w = os.path.join(call, ("batch_%03d" % j) if pad
                             else ("batch_%d" % j))
            os.makedirs(w)
            for fn in sqd_solver._PRUNE_SAFE_FILES + self.KEEP:
                with open(os.path.join(w, fn), "w") as fh:
                    fh.write("x")
        return call

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def _survivors(self, call, n_batches=3):
        out = {}
        for j in range(n_batches):
            w = os.path.join(call, "batch_%d" % j)
            out[j] = set(os.listdir(w)) if os.path.isdir(w) else set()
        return out

    def test_none_deletes_nothing(self):
        call = self._call_dir()
        removed = sqd_solver._prune_upstream_call_scratch(call, 3, "none")
        self.assertEqual(removed, 0)
        for files in self._survivors(call).values():
            self.assertEqual(
                files,
                set(sqd_solver._PRUNE_SAFE_FILES) | set(self.KEEP))

    def test_safe_removes_tier_one_from_every_batch(self):
        call = self._call_dir()
        removed = sqd_solver._prune_upstream_call_scratch(call, 3, "safe")
        self.assertEqual(removed, 3 * len(sqd_solver._PRUNE_SAFE_FILES))
        for files in self._survivors(call).values():
            self.assertEqual(files, set(self.KEEP))

    def test_aggressive_keeps_every_wavefunction(self):
        # The whole point.  In the legacy engine `aggressive` deletes the
        # non-best batches' matrixformwf.txt; here all of them must survive,
        # including batches 1 and 2, because a replayed call has to return an
        # SCIResult with amplitudes for every subspace -- not just the best.
        call = self._call_dir()
        sqd_solver._prune_upstream_call_scratch(call, 3, "aggressive")
        for j, files in self._survivors(call).items():
            self.assertIn("matrixformwf.txt", files,
                          "batch %d lost its wavefunction, so a restart "
                          "could not replay this call" % j)
            self.assertEqual(files, set(self.KEEP))

    def test_aggressive_matches_safe_exactly(self):
        a, b = self._call_dir(), None
        sqd_solver._prune_upstream_call_scratch(a, 3, "aggressive")
        after_aggressive = self._survivors(a)
        shutil.rmtree(a)
        b = self._call_dir()
        sqd_solver._prune_upstream_call_scratch(b, 3, "safe")
        self.assertEqual(after_aggressive, self._survivors(b))

    def test_legacy_padded_names_are_not_touched(self):
        # Regression for the original defect's mechanism.  The legacy pruner
        # looks for batch_<j:03d>; the upstream call directories are
        # batch_<j>.  Pointing the legacy pruner at an upstream layout finds
        # nothing -- which is exactly why the knob appeared to work and did
        # not.  The upstream pruner must use the unpadded name.
        call = self._call_dir()
        sqd_solver._prune_iteration_scratch(call, 3, 0, "aggressive")
        for files in self._survivors(call).values():
            self.assertEqual(
                files,
                set(sqd_solver._PRUNE_SAFE_FILES) | set(self.KEEP),
                "the legacy pruner silently matched the upstream layout")

    def test_missing_batch_directories_are_skipped(self):
        call = self._call_dir(n_batches=2)
        # Ask for 5; only 2 exist.  A crash here would turn a disk
        # optimisation into a run failure.
        removed = sqd_solver._prune_upstream_call_scratch(call, 5, "safe")
        self.assertEqual(removed, 2 * len(sqd_solver._PRUNE_SAFE_FILES))


@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
class TestPruningIsWiredIntoTheAdapter(unittest.TestCase):
    """`_make_sci_solver` actually calls the pruner, at the configured level.

    The original defect was not that either half was wrong -- it was that the
    two never met -- so the wiring needs its own test.  Both SBD submission
    and SBD parsing are stubbed, and the stubbed submit writes a realistic
    batch directory so there is something to prune.

    Upstream's `SCIResult` / `SCIState` are stubbed too when
    qiskit-addon-sqd is absent, with the same keyword interface the adapter
    uses.  What is under test is our code, and skipping this locally would
    leave the one test that pins the wiring unrun on most machines.
    """

    KEEP = TestUpstreamPruning.KEEP

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.norb, self.nelec = 4, (2, 2)
        self.strs_a = np.array([3, 5], dtype=np.int64)
        self.strs_b = np.array([3, 6], dtype=np.int64)
        self.amps = np.array([[0.9, 0.1], [0.2, 0.3]])

        if not HAVE_UPSTREAM:
            self._install_upstream_stub()

        def fake_submit(cfg, batch_workdirs, ci_strings, norb, with_rdm,
                        verbose=None, job_label="batch"):
            for w in batch_workdirs:
                for fn in sqd_solver._PRUNE_SAFE_FILES + self.KEEP:
                    with open(os.path.join(w, fn), "w") as fh:
                        fh.write("x")

        def fake_parse(workdir, norb, nelec, with_rdm):
            return {
                "energy": -1.25,
                "sci_coeff_flat": self.amps.reshape(-1).copy(),
                "ci_strs_a_unique": self.strs_a,
                "ci_strs_b_unique": self.strs_b,
                "occupancies": (np.zeros(norb), np.zeros(norb)),
            }

        for name, fn in (("_submit_batches_in_parallel", fake_submit),
                         ("_parse_sbd_batch_outputs", fake_parse)):
            original = getattr(sqd_solver, name)
            setattr(sqd_solver, name, fn)
            self.addCleanup(setattr, sqd_solver, name, original)

    def _install_upstream_stub(self):
        """Minimal stand-ins for the two upstream types the adapter builds."""
        import sys
        import types

        class SCIState:
            def __init__(self, amplitudes, ci_strs_a, ci_strs_b, norb, nelec):
                self.amplitudes = amplitudes
                self.ci_strs_a = ci_strs_a
                self.ci_strs_b = ci_strs_b
                self.norb = norb
                self.nelec = nelec

        class SCIResult:
            def __init__(self, energy, sci_state, orbital_occupancies):
                self.energy = energy
                self.sci_state = sci_state
                self.orbital_occupancies = orbital_occupancies

        pkg = sys.modules.get("qiskit_addon_sqd")
        created_pkg = pkg is None
        if created_pkg:
            pkg = types.ModuleType("qiskit_addon_sqd")
            sys.modules["qiskit_addon_sqd"] = pkg
        fermion = types.ModuleType("qiskit_addon_sqd.fermion")
        fermion.SCIResult = SCIResult
        fermion.SCIState = SCIState
        previous = sys.modules.get("qiskit_addon_sqd.fermion")
        sys.modules["qiskit_addon_sqd.fermion"] = fermion

        def restore():
            if previous is None:
                sys.modules.pop("qiskit_addon_sqd.fermion", None)
            else:
                sys.modules["qiskit_addon_sqd.fermion"] = previous
            if created_pkg:
                sys.modules.pop("qiskit_addon_sqd", None)

        self.addCleanup(restore)

    def _run(self, cfg, n=3):
        solver = sqd_solver._make_sci_solver(
            dict({"__fcidump_path": "/nonexistent/fcidump"}, **cfg), self.tmp)
        hcore = np.zeros((self.norb, self.norb))
        eri = np.zeros((self.norb,) * 4)
        results = solver([(self.strs_a, self.strs_b)] * n,
                         hcore, eri, self.norb, self.nelec)
        self.assertEqual(len(results), n)   # pruning must not cost a result
        call = os.path.join(self.tmp, "upstream_call_0001")
        return [set(os.listdir(os.path.join(call, "batch_%d" % j)))
                for j in range(n)]

    def test_configured_safe_level_is_applied(self):
        for files in self._run({"prune_scratch": "safe"}):
            self.assertEqual(files, set(self.KEEP))

    def test_configured_none_level_leaves_everything(self):
        for files in self._run({"prune_scratch": "none"}):
            self.assertEqual(
                files,
                set(sqd_solver._PRUNE_SAFE_FILES) | set(self.KEEP))

    def test_aggressive_still_leaves_every_wavefunction_in_place(self):
        for j, files in enumerate(self._run({"prune_scratch": "aggressive"})):
            self.assertIn("matrixformwf.txt", files,
                          "batch %d lost its wavefunction, so a restart "
                          "could not replay this call" % j)

    def test_default_is_no_pruning(self):
        # No prune_scratch key at all: the adapter must not invent one.
        for files in self._run({}):
            self.assertEqual(
                files,
                set(sqd_solver._PRUNE_SAFE_FILES) | set(self.KEEP))


if __name__ == "__main__":
    unittest.main()
