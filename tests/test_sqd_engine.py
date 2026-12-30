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

try:
    import pyci  # noqa: F401
    _HAVE_PYCI = True
except Exception:  # pragma: no cover
    _HAVE_PYCI = False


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

    def test_a_generated_config_never_relies_on_that_default(self):
        """calculation_setup must STATE the engine, not inherit it.

        The default above is `legacy` and deliberately stays that way, so a
        generated config that omitted the key silently selected the in-tree
        loop -- while every shipped example ran the upstream one, with nothing
        in the run folder saying which was in play.  (That is exactly what the
        FCIDUMP examples did: no `engine:` key, so their logs read
        `engine: legacy` while the geometry runs read `upstream`.)

        Writing the value explicitly is what keeps the two readable side by
        side, so it is pinned here rather than left to review.
        """
        try:
            import yaml
            from ewf_geom_opt import calculation_setup, hpc_settings
        except ImportError as exc:  # pragma: no cover - env without yaml
            self.skipTest("needs yaml + the setup modules: %s" % exc)

        H = hpc_settings.normalize({"name": "T"})
        shapes = (
            ("fcidump GPU", dict(run_mode="fcidump", proc="GPU", multi=False,
                                 run_task="energy", fcidump="x.fcidump")),
            ("fcidump CPU", dict(run_mode="fcidump", proc="CPU", multi=False,
                                 run_task="energy", fcidump="x.fcidump")),
            ("ewf GPU", dict(run_mode="ewf", proc="GPU", multi=False)),
            ("ewf multi CPU", dict(run_mode="ewf", proc="CPU", multi=True)),
        )
        for label, kw in shapes:
            with self.subTest(shape=label):
                run_mode = kw.pop("run_mode")
                proc = kw.pop("proc")
                multi = kw.pop("multi")
                text = calculation_setup.build_config(
                    H, run_mode, multi, "SQD", proc, **kw)
                sqd_cfg = (yaml.safe_load(text) or {}).get("sqd", {})
                self.assertIn("engine", sqd_cfg,
                              "generated config omits sqd.engine, so it falls "
                              "back to legacy without saying so")
                # and it must be a value the driver actually accepts
                settings = sqd_solver.sqd_engine_settings(sqd_cfg)
                self.assertEqual(settings["engine"], "upstream")
                # `engine: upstream` + --restart is refused without a seed, so
                # a generated config that lacked one could not be resumed.
                self.assertIsNotNone(
                    sqd_cfg.get("seed"),
                    "engine: upstream needs sqd.seed for restart to work")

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

    # --- sqd.trim_norb_threshold: the three-layer split ------------------
    #
    # FCI below ewf.multi_solver.norb_threshold, then SQD split again into a
    # standard band and a TrimSQD band at this threshold.  The whole point is
    # that one run shows both schedules, so these check that the *same*
    # config returns different batching for different cluster sizes.

    def _trimcfg(self, **kw):
        cfg = {"engine": "upstream", "trim_norb_threshold": 20}
        cfg.update(kw)
        return cfg

    def test_a_cluster_at_the_threshold_trims(self):
        s = sqd_solver.sqd_engine_settings(self._trimcfg(), norb=20)
        self.assertEqual(s["batching"], "trim")
        self.assertTrue(s["trimmed_by_threshold"])

    def test_a_cluster_below_the_threshold_does_not(self):
        s = sqd_solver.sqd_engine_settings(self._trimcfg(), norb=19)
        self.assertEqual(s["batching"], "standard")
        self.assertFalse(s["trimmed_by_threshold"])

    def test_one_config_gives_acetones_clusters_both_schedules(self):
        """The example this knob exists for: acetone's SQD clusters are
        norb 23, 16, 16, 16, so a threshold of 20 must split them 1 / 3."""
        cfg = self._trimcfg()
        got = {n: sqd_solver.sqd_engine_settings(cfg, norb=n)["batching"]
               for n in (23, 16)}
        self.assertEqual(got, {23: "trim", 16: "standard"})

    def test_without_a_cluster_the_baseline_comes_back(self):
        """Callers that only validate the config pass no norb."""
        s = sqd_solver.sqd_engine_settings(self._trimcfg())
        self.assertEqual(s["batching"], "standard")
        self.assertFalse(s["trimmed_by_threshold"])
        self.assertEqual(s["trim_threshold"], 20)

    def test_absent_threshold_reports_itself_as_absent(self):
        s = sqd_solver.sqd_engine_settings({"engine": "upstream"}, norb=99)
        self.assertIsNone(s["trim_threshold"])
        self.assertFalse(s["trimmed_by_threshold"])
        self.assertEqual(s["batching"], "standard")

    def test_the_legacy_engine_refuses_the_threshold_whatever_the_size(self):
        """Refused on the config, not on the first large cluster: a run that
        worked for the small ones and died hours later would be the worst way
        to learn the engine cannot do it."""
        for norb in (None, 1, 19, 20, 999):
            with self.subTest(norb=norb):
                with self.assertRaises(ValueError) as cm:
                    sqd_solver.sqd_engine_settings(
                        {"engine": "legacy", "trim_norb_threshold": 20},
                        norb=norb)
                self.assertIn("trim_norb_threshold", str(cm.exception))
                self.assertIn("upstream", str(cm.exception))

    def test_the_threshold_and_global_trim_together_are_refused(self):
        """`batching: trim` already trims everything, so a threshold meant to
        promote *some* clusters can only be a mistake."""
        with self.assertRaises(ValueError) as cm:
            sqd_solver.sqd_engine_settings(
                {"engine": "upstream", "batching": "trim",
                 "trim_norb_threshold": 20}, norb=23)
        msg = str(cm.exception)
        self.assertIn("trim_norb_threshold", msg)
        self.assertIn("batching", msg)

    def test_a_nonsense_threshold_is_refused(self):
        for bad in ("twenty", 0, -3, 20.5, None.__class__):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    sqd_solver.sqd_engine_settings(
                        {"engine": "upstream", "trim_norb_threshold": bad},
                        norb=23)

    def test_a_whole_number_float_is_accepted(self):
        """YAML yields a float for `20.0`, and that is unambiguous."""
        s = sqd_solver.sqd_engine_settings(
            {"engine": "upstream", "trim_norb_threshold": 20.0}, norb=23)
        self.assertEqual(s["trim_threshold"], 20)
        self.assertEqual(s["batching"], "trim")

    def test_a_threshold_above_every_cluster_trims_nothing(self):
        """Legal, not an error: it is how you turn the band off for a run
        without deleting the key and losing the record of what it was."""
        s = sqd_solver.sqd_engine_settings(
            {"engine": "upstream", "trim_norb_threshold": 10 ** 6}, norb=23)
        self.assertEqual(s["batching"], "standard")
        self.assertFalse(s["trimmed_by_threshold"])

    def test_the_threshold_carries_the_trim_policy_arguments(self):
        """A promoted cluster must get the configured policy, not defaults."""
        s = sqd_solver.sqd_engine_settings(
            self._trimcfg(trim={"trim_ratio": 0.2}), norb=23)
        self.assertEqual(s["batching"], "trim")
        self.assertEqual(s["trim"], {"trim_ratio": 0.2})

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
        """The realistic way a replay diverges: someone edits sqd.seed.

        The first run *completes*, so it leaves a loop-completion record, and
        the record's fingerprint covers the seed.  The restart is therefore
        refused by the record check before the per-call replay is reached --
        see `test_a_changed_seed_is_caught_mid_loop_too` for the other guard.
        Both refuse; this asserts on the one that actually fires, so that a
        future change to either message cannot leave the test passing on the
        strength of the wrong guard.
        """
        w = os.path.join(self.tmp, "changed_seed")
        self._run(w, restart=False, seed=1234)
        with self.assertRaises(RuntimeError) as cm:
            self._run(w, restart=True, seed=4321)
        msg = str(cm.exception)
        self.assertIn("COMPLETED loop for different inputs", msg)
        self.assertIn(sqd_solver._LOOP_RECORD, msg)

    def test_a_changed_seed_is_caught_mid_loop_too(self):
        """The same edit, but to a run that died before the loop finished.

        With no completion record the restart replays, and the divergence is
        caught per call instead.  That guard was what this file used to test
        through the case above; once the record landed it shadowed it, so it
        needs its own case or it goes untested.
        """
        w = os.path.join(self.tmp, "changed_seed_mid_loop")
        self._run(w, restart=False, seed=1234)
        # Exactly what a run killed mid-loop leaves behind: the finished call
        # directories, and no record that the loop as a whole completed.
        self.assertTrue(sqd_solver.discard_loop_completion_record(w),
                        "the completed run wrote no record to discard")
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


@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
class TestLoopParamResolution(unittest.TestCase):
    """`resolve_loop_params` is the single home of the loop's defaults."""

    DEFAULTS = {
        "iterations": 5, "n_batches": 2, "samples_per_batch": 200,
        "energy_tol": 1.0e-8, "occupancies_tol": 1.0e-5,
        "symmetrize_spin": True, "seed": None, "max_dim": None,
        "add_hf_string": True, "carryover_threshold": 1.0e-4,
    }

    def test_empty_config_gives_the_documented_defaults(self):
        self.assertEqual(sqd_solver.resolve_loop_params({}), self.DEFAULTS)

    def test_writing_out_a_default_changes_nothing(self):
        # The fingerprint's central promise: a user who spells out a value
        # that was previously defaulted has not changed the computation and
        # must not be told on their next restart that they have.
        self.assertEqual(sqd_solver.resolve_loop_params(dict(self.DEFAULTS)),
                         sqd_solver.resolve_loop_params({}))

    def test_every_key_is_actually_read(self):
        for key, alt in (("iterations", 9), ("n_batches", 7),
                         ("samples_per_batch", 123), ("energy_tol", 1e-6),
                         ("occupancies_tol", 1e-3),
                         ("symmetrize_spin", False), ("seed", 42),
                         ("max_dim", 1000), ("add_hf_string", False),
                         ("carryover_threshold", 1e-3)):
            got = sqd_solver.resolve_loop_params({key: alt})
            self.assertEqual(got[key], alt, key)


@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
class TestLoopFingerprint(unittest.TestCase):
    """What must and must not change the loop-completion fingerprint."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.fcidump = os.path.join(self.tmp, "fci_dump.txt")
        self.counts = os.path.join(self.tmp, "count_dict.txt")
        with open(self.fcidump, "w") as fh:
            fh.write("&FCI NORB=4 /\n 1.0 1 1 1 1\n")
        with open(self.counts, "w") as fh:
            fh.write("00110011 0.5\n")
        self.resolved = sqd_solver.resolve_loop_params({"seed": 7})
        self.settings = sqd_solver.sqd_engine_settings(
            {"engine": "upstream", "batching": "standard"})

    def fp(self, **over):
        kw = dict(resolved=self.resolved, settings=self.settings,
                  norb=4, nelec=(2, 2), fcidump_path=self.fcidump,
                  count_dict_path=self.counts)
        kw.update(over)
        return sqd_solver.loop_fingerprint(**kw)

    def test_stable_for_identical_inputs(self):
        self.assertEqual(self.fp(), self.fp())

    def test_each_resolved_parameter_matters(self):
        base = self.fp()
        for key, alt in (("iterations", 6), ("n_batches", 3),
                         ("samples_per_batch", 201), ("energy_tol", 1e-7),
                         ("occupancies_tol", 1e-4),
                         ("symmetrize_spin", False), ("seed", 8),
                         ("max_dim", 10), ("add_hf_string", False),
                         ("carryover_threshold", 2e-4)):
            changed = dict(self.resolved)
            changed[key] = alt
            self.assertNotEqual(base, self.fp(resolved=changed),
                                "%s does not affect the fingerprint" % key)

    def test_engine_batching_and_trim_matter(self):
        base = self.fp()
        self.assertNotEqual(base, self.fp(settings=sqd_solver.
                                          sqd_engine_settings(
                                              {"engine": "legacy"})))
        trim = sqd_solver.sqd_engine_settings(
            {"engine": "upstream", "batching": "trim"})
        self.assertNotEqual(base, self.fp(settings=trim))
        trim2 = sqd_solver.sqd_engine_settings(
            {"engine": "upstream", "batching": "trim",
             "trim": {"trim_ratio": 0.5}})
        self.assertNotEqual(self.fp(settings=trim), self.fp(settings=trim2))

    def test_cluster_size_and_electron_count_matter(self):
        base = self.fp()
        self.assertNotEqual(base, self.fp(norb=5))
        self.assertNotEqual(base, self.fp(nelec=(2, 1)))

    def test_the_hamiltonian_matters(self):
        # The case a config-only fingerprint would wave through: at geometry
        # step N+1 every setting is identical and the FCIDUMP is not.
        base = self.fp()
        with open(self.fcidump, "a") as fh:
            fh.write(" 2.0 2 2 2 2\n")
        self.assertNotEqual(base, self.fp())

    def test_the_quantum_sample_matters(self):
        base = self.fp()
        with open(self.counts, "a") as fh:
            fh.write("00111100 0.5\n")
        self.assertNotEqual(base, self.fp())

    def test_a_missing_input_file_is_distinguished(self):
        base = self.fp()
        os.remove(self.counts)
        self.assertNotEqual(base, self.fp())


@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
class TestLoopCompletionRecord(unittest.TestCase):
    """Write / read / restore, and the statuses that drive restart."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.strs_a = np.array([3, 5, 9], dtype=np.int64)
        self.strs_b = np.array([3, 6], dtype=np.int64)
        self.coeff = np.arange(6, dtype=float) / 7.0
        self.occ = (np.array([1.0, 0.9, 0.1, 0.0]),
                    np.array([1.0, 0.8, 0.2, 0.0]))
        self.best = {
            "energy": -1.2345678901,
            "sci_coeff_flat": self.coeff,
            "ci_strs_a_unique": self.strs_a,
            "ci_strs_b_unique": self.strs_b,
            "ci_strs_a_nonunique": np.repeat(self.strs_a, self.strs_b.size),
            "ci_strs_b_nonunique": np.tile(self.strs_b, self.strs_a.size),
            "occupancies": self.occ,
        }
        self.history = [
            {"iteration": 1, "energies": [-1.1, -1.2], "best_energy": -1.2,
             "dims": [4, 6]},
            {"iteration": 2, "energies": [-1.23, -1.2345678901],
             "best_energy": -1.2345678901, "dims": [6, 6]},
        ]

    def _write(self, fp="abc", cap=5):
        sqd_solver.write_loop_completion_record(
            self.tmp, fp, self.history, self.best, iteration_cap=cap)

    def test_absent_before_anything_is_written(self):
        rec, status = sqd_solver.read_loop_completion_record(self.tmp, "abc")
        self.assertEqual(status, "absent")
        self.assertIsNone(rec)

    def test_round_trip_is_ok_and_exact(self):
        self._write()
        rec, status = sqd_solver.read_loop_completion_record(self.tmp, "abc")
        self.assertEqual(status, "ok")
        out = sqd_solver.loop_result_from_record(self.tmp, rec)
        self.assertAlmostEqual(out["best"]["energy"], self.best["energy"], 12)
        for key in ("sci_coeff_flat", "ci_strs_a_unique", "ci_strs_b_unique",
                    "ci_strs_a_nonunique", "ci_strs_b_nonunique"):
            np.testing.assert_array_equal(out["best"][key], self.best[key],
                                          err_msg=key)
        np.testing.assert_allclose(out["best"]["occupancies"][0], self.occ[0])
        np.testing.assert_allclose(out["best"]["occupancies"][1], self.occ[1])
        self.assertEqual(out["history"], self.history)

    def test_restored_contract_matches_the_live_one_key_for_key(self):
        # A restart must not hand downstream code a differently shaped result
        # than a straight-through run does.
        self._write()
        rec, _ = sqd_solver.read_loop_completion_record(self.tmp, "abc")
        out = sqd_solver.loop_result_from_record(self.tmp, rec)
        self.assertEqual(set(out), {"best", "history"})
        self.assertEqual(set(out["best"]), set(self.best))

    def test_large_determinant_addresses_survive(self):
        # Addresses are int64 bitmasks.  Text would round them through
        # float64 and silently corrupt anything above 2**53, which is why the
        # arrays go to .npz.
        big = np.array([2 ** 53 + 1, 2 ** 60 + 12345], dtype=np.int64)
        self.best["ci_strs_a_unique"] = big
        self.best["sci_coeff_flat"] = np.arange(
            big.size * self.strs_b.size, dtype=float)
        self._write()
        rec, _ = sqd_solver.read_loop_completion_record(self.tmp, "abc")
        out = sqd_solver.loop_result_from_record(self.tmp, rec)
        np.testing.assert_array_equal(out["best"]["ci_strs_a_unique"], big)

    def test_a_different_fingerprint_is_stale_not_ok(self):
        self._write(fp="abc")
        rec, status = sqd_solver.read_loop_completion_record(self.tmp, "xyz")
        self.assertEqual(status, "stale")
        self.assertEqual(rec["sha256"], "abc")

    def test_missing_arrays_read_as_corrupt_not_ok(self):
        self._write()
        os.remove(os.path.join(self.tmp, sqd_solver._LOOP_ARRAYS))
        _, status = sqd_solver.read_loop_completion_record(self.tmp, "abc")
        self.assertEqual(status, "corrupt")

    def test_unreadable_marker_is_corrupt(self):
        self._write()
        with open(os.path.join(self.tmp, sqd_solver._LOOP_RECORD), "w") as fh:
            fh.write("{not json")
        _, status = sqd_solver.read_loop_completion_record(self.tmp, "abc")
        self.assertEqual(status, "corrupt")

    def test_a_future_format_version_is_corrupt_not_stale(self):
        # Not an input change, so it must not refuse the run -- just not be
        # trusted.
        self._write()
        p = os.path.join(self.tmp, sqd_solver._LOOP_RECORD)
        with open(p) as fh:
            rec = json.load(fh)
        rec["version"] = sqd_solver._LOOP_RECORD_VERSION + 1
        with open(p, "w") as fh:
            json.dump(rec, fh)
        _, status = sqd_solver.read_loop_completion_record(self.tmp, "abc")
        self.assertEqual(status, "corrupt")

    def test_arrays_without_a_marker_read_as_absent(self):
        # Crash safety: the JSON is written second and acts as the commit
        # marker.  A job killed between the two must replay, not reuse.
        self._write()
        os.remove(os.path.join(self.tmp, sqd_solver._LOOP_RECORD))
        rec, status = sqd_solver.read_loop_completion_record(self.tmp, "abc")
        self.assertEqual(status, "absent")
        self.assertIsNone(rec)

    def test_no_partial_marker_is_left_behind(self):
        self._write()
        self.assertEqual(
            [f for f in os.listdir(self.tmp) if f.endswith(".partial")], [])

    def test_convergence_is_inferred_from_the_iteration_cap(self):
        self._write(cap=5)                      # 2 iterations of 5 -> early
        rec, _ = sqd_solver.read_loop_completion_record(self.tmp, "abc")
        self.assertTrue(rec["converged"])
        self._write(cap=2)                      # 2 of 2 -> hit the cap
        rec, _ = sqd_solver.read_loop_completion_record(self.tmp, "abc")
        self.assertFalse(rec["converged"])

    def test_occupancies_may_be_absent(self):
        self.best["occupancies"] = None
        self._write()
        rec, status = sqd_solver.read_loop_completion_record(self.tmp, "abc")
        self.assertEqual(status, "ok")
        out = sqd_solver.loop_result_from_record(self.tmp, rec)
        self.assertIsNone(out["best"]["occupancies"])

    def test_discard_removes_both_files_and_reports(self):
        self._write()
        self.assertTrue(sqd_solver.discard_loop_completion_record(self.tmp))
        for p in (sqd_solver._LOOP_RECORD, sqd_solver._LOOP_ARRAYS):
            self.assertFalse(os.path.exists(os.path.join(self.tmp, p)), p)
        self.assertFalse(sqd_solver.discard_loop_completion_record(self.tmp))

    def test_history_feeds_the_batch_history_report(self):
        # The upstream engine keeps no iter_*/ directories, so before the
        # record existed `report_batch_history` printed nothing for it.
        self._write(cap=5)
        rows = sqd_solver._history_rows_from_loop_record(self.tmp)
        self.assertEqual([r["iteration"] for r in rows], [1, 2])
        self.assertEqual(rows[0]["n_batches"], 2)
        self.assertEqual(rows[0]["best_batch"], 1)       # -1.2 < -1.1
        self.assertEqual(rows[1]["dims"], [6, 6])
        self.assertTrue(rows[-1]["converged"])
        self.assertEqual(sqd_solver.report_batch_history(self.tmp), rows)


@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
class TestTierTwoAfterCompletion(unittest.TestCase):
    """`prune_completed_calls` reclaims the wavefunctions, and only then."""

    AUDIT = ("sbd_solver_logfile.log", "sbd_job.status", "slurm.out",
             "slurm.err", "slurm_job_id.txt")

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        for call in ("upstream_call_0001", "upstream_call_0002"):
            for j in range(3):
                w = os.path.join(self.tmp, call, "batch_%d" % j)
                os.makedirs(w)
                for fn in (sqd_solver._PRUNE_SAFE_FILES
                           + self.AUDIT + ("matrixformwf.txt",)):
                    with open(os.path.join(w, fn), "w") as fh:
                        fh.write("x")
            with open(os.path.join(self.tmp, call,
                                   sqd_solver._SUBSPACE_FINGERPRINT),
                      "w") as fh:
                fh.write("{}")
        # Tier 2 is only ever legitimate once the loop has been recorded, and
        # `prune_completed_calls` enforces that, so the fixture has to reflect
        # the real precondition.
        self._record()

    def _record(self):
        strs_a = np.array([3, 5], dtype=np.int64)
        strs_b = np.array([3, 6], dtype=np.int64)
        sqd_solver.write_loop_completion_record(
            self.tmp, "fp", [], {
                "energy": -1.0,
                "sci_coeff_flat": np.zeros(4),
                "ci_strs_a_unique": strs_a,
                "ci_strs_b_unique": strs_b,
                "occupancies": None,
            }, iteration_cap=5)

    def _files(self, call, j):
        return set(os.listdir(os.path.join(self.tmp, call, "batch_%d" % j)))

    def test_every_wavefunction_goes_across_every_call(self):
        sqd_solver.prune_completed_calls(self.tmp)
        for call in ("upstream_call_0001", "upstream_call_0002"):
            for j in range(3):
                self.assertNotIn("matrixformwf.txt", self._files(call, j),
                                 "%s/batch_%d" % (call, j))

    def test_audit_trail_survives(self):
        sqd_solver.prune_completed_calls(self.tmp)
        for call in ("upstream_call_0001", "upstream_call_0002"):
            for j in range(3):
                self.assertEqual(self._files(call, j), set(self.AUDIT))
            self.assertTrue(os.path.isfile(os.path.join(
                self.tmp, call, sqd_solver._SUBSPACE_FINGERPRINT)))

    def test_it_also_finishes_tier_one_for_replayed_batches(self):
        # Batches served from disk on a replay never passed through the
        # in-loop Tier-1 pruning in this process.
        sqd_solver.prune_completed_calls(self.tmp)
        for fn in sqd_solver._PRUNE_SAFE_FILES:
            self.assertNotIn(fn, self._files("upstream_call_0001", 0))

    def test_reclaims_far_more_than_the_legacy_tier_two(self):
        # Legacy Tier 2 keeps the best batch of each iteration; here nothing
        # needs keeping, because the converged state is in the record.
        removed = sqd_solver.prune_completed_calls(self.tmp)
        expected = 2 * 3 * (len(sqd_solver._PRUNE_SAFE_FILES) + 1)
        self.assertEqual(removed, expected)

    def test_nothing_to_do_is_not_an_error(self):
        empty = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, empty)
        self.assertEqual(sqd_solver.prune_completed_calls(empty), 0)

    def test_it_REFUSES_without_a_completion_record(self):
        # The ordering invariant, enforced rather than assumed.  Pruning
        # before the record exists would leave a cluster that can neither be
        # replayed (batches gone) nor resumed (no record).
        sqd_solver.discard_loop_completion_record(self.tmp)
        self.assertEqual(sqd_solver.prune_completed_calls(self.tmp), 0)
        for call in ("upstream_call_0001", "upstream_call_0002"):
            for j in range(3):
                self.assertIn("matrixformwf.txt", self._files(call, j),
                              "%s/batch_%d was pruned with no record on disk"
                              % (call, j))

    def test_it_refuses_when_the_record_is_only_half_written(self):
        # The arrays land first and the JSON is the commit marker, so this is
        # exactly the state a job killed mid-write leaves behind.
        os.remove(os.path.join(self.tmp, sqd_solver._LOOP_RECORD))
        self.assertEqual(sqd_solver.prune_completed_calls(self.tmp), 0)
        self.assertIn("matrixformwf.txt", self._files("upstream_call_0001", 0))


@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
class TestRestartSkipsTheReplay(unittest.TestCase):
    """End to end: a restart with a valid record never re-enters the loop.

    `diagonalize_fermionic_hamiltonian` is stubbed to RAISE.  If the record
    path works, it is never called -- which is the whole claim, and the only
    way to show it is to make the replay impossible.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.fcidump = os.path.join(self.tmp, "fci_dump.txt")
        self.counts = os.path.join(self.tmp, "count_dict.txt")
        # The real count_dict.txt format: a Python-dict repr the loop reads
        # with json.loads after swapping quotes.  A placeholder that does not
        # parse would make the "it really did replay" tests pass for the
        # wrong reason -- they would fail at the fixture, not at the stub.
        with open(self.fcidump, "w") as fh:
            fh.write("&FCI NORB=4 /\n")
        with open(self.counts, "w") as fh:
            fh.write("{'00110011': 1000, '01100110': 24}\n")
        self.cfg = {"engine": "upstream", "seed": 11, "iterations": 5,
                    "__fcidump_path": self.fcidump}
        self._stub_upstream()

    def _stub_upstream(self):
        import sys
        import types

        def must_not_run(*a, **kw):
            raise AssertionError(
                "diagonalize_fermionic_hamiltonian was called: the restart "
                "replayed the loop instead of using the completion record")

        pkg = sys.modules.get("qiskit_addon_sqd")
        created = pkg is None
        if created:
            pkg = types.ModuleType("qiskit_addon_sqd")
            sys.modules["qiskit_addon_sqd"] = pkg
        previous = sys.modules.get("qiskit_addon_sqd.fermion")
        fermion = types.ModuleType("qiskit_addon_sqd.fermion")
        fermion.diagonalize_fermionic_hamiltonian = must_not_run
        fermion.SCIResult = object
        fermion.SCIState = object
        sys.modules["qiskit_addon_sqd.fermion"] = fermion

        def restore():
            if previous is None:
                sys.modules.pop("qiskit_addon_sqd.fermion", None)
            else:
                sys.modules["qiskit_addon_sqd.fermion"] = previous
            if created:
                sys.modules.pop("qiskit_addon_sqd", None)
        self.addCleanup(restore)

    def _write_record(self, cfg=None):
        resolved = sqd_solver.resolve_loop_params(cfg or self.cfg)
        settings = sqd_solver.sqd_engine_settings(cfg or self.cfg)
        fp = sqd_solver.loop_fingerprint(resolved, settings, 4, (2, 2),
                                         self.fcidump, self.counts)
        strs_a = np.array([3, 5], dtype=np.int64)
        strs_b = np.array([3, 6], dtype=np.int64)
        best = {
            "energy": -7.5,
            "sci_coeff_flat": np.array([0.1, 0.2, 0.3, 0.4]),
            "ci_strs_a_unique": strs_a,
            "ci_strs_b_unique": strs_b,
            "ci_strs_a_nonunique": np.repeat(strs_a, 2),
            "ci_strs_b_nonunique": np.tile(strs_b, 2),
            "occupancies": (np.zeros(4), np.zeros(4)),
        }
        sqd_solver.write_loop_completion_record(
            self.tmp, fp, [{"iteration": 1, "energies": [-7.5],
                            "best_energy": -7.5, "dims": [4]}],
            best, iteration_cap=5)
        return fp

    def _run(self, restart=True, cfg=None):
        return sqd_solver._run_sqd_iterations_upstream(
            sqd_cfg=cfg or self.cfg, sqd_workdir=self.tmp, norb=4,
            nelec=(2, 2), fcidump_path=self.fcidump,
            count_dict_path=self.counts, restart=restart)

    def test_a_valid_record_is_returned_without_replaying(self):
        self._write_record()
        out = self._run(restart=True)
        self.assertAlmostEqual(out["best"]["energy"], -7.5, 12)
        self.assertEqual(len(out["history"]), 1)

    def test_the_best_batch_handover_files_are_rebuilt(self):
        # ext-SQD reads these three off disk, and Tier-2 pruning may have
        # removed the batch they were originally written from.
        self._write_record()
        for fn in ("address_alpha_for_lowest_energy_batch.txt",
                   "address_beta_for_lowest_energy_batch.txt",
                   "sci_vector_for_lowest_energy_batch.txt"):
            p = os.path.join(self.tmp, fn)
            if os.path.exists(p):
                os.remove(p)
        self._run(restart=True)
        for fn in ("address_alpha_for_lowest_energy_batch.txt",
                   "address_beta_for_lowest_energy_batch.txt",
                   "sci_vector_for_lowest_energy_batch.txt"):
            self.assertTrue(os.path.isfile(os.path.join(self.tmp, fn)), fn)

    def test_works_with_the_batches_deleted(self):
        # The point of the exercise: aggressive pruning has removed every
        # wavefunction, and the restart still succeeds.
        self._write_record()
        call = os.path.join(self.tmp, "upstream_call_0001", "batch_0")
        os.makedirs(call)
        with open(os.path.join(call, "sbd_job.status"), "w") as fh:
            fh.write("DONE")
        out = self._run(restart=True)
        self.assertAlmostEqual(out["best"]["energy"], -7.5, 12)

    def test_a_stale_record_refuses_rather_than_guessing(self):
        self._write_record()
        with open(self.fcidump, "a") as fh:
            fh.write(" 1.0 1 1 1 1\n")     # the Hamiltonian moved
        with self.assertRaises(RuntimeError) as cm:
            self._run(restart=True)
        self.assertIn("--no-restart", str(cm.exception))

    def test_a_changed_loop_parameter_is_also_stale(self):
        self._write_record()
        cfg = dict(self.cfg, samples_per_batch=4321)
        with self.assertRaises(RuntimeError):
            self._run(restart=True, cfg=cfg)

    def _run_expecting_to_get_past_the_record_check(self, **kw):
        """Run, and return the exception it died of.

        Completing a real replay needs qiskit (`BitArray`) and SBD, which are
        not available here, so these two tests cannot watch the loop finish.
        What they CAN establish is that execution got past the record check --
        the failure must come from the loop machinery, not from the record --
        and that is the behaviour under test.
        """
        try:
            self._run(**kw)
        except Exception as err:                       # noqa: BLE001
            self.assertNotIsInstance(
                err, RuntimeError,
                "died on the record check rather than proceeding: %s" % err)
            self.assertNotIn("loop_complete", str(err))
            return err
        self.fail("returned a result although there was no usable record")

    def test_a_fresh_run_discards_the_record_before_replaying(self):
        self._write_record()
        self._run_expecting_to_get_past_the_record_check(restart=False)
        # The claim: the old record is gone.  Had it survived, a later restart
        # would match its fingerprint -- the inputs being unchanged -- and
        # hand back the OLD answer as though this run had finished.
        _, status = sqd_solver.read_loop_completion_record(self.tmp, "any")
        self.assertEqual(status, "absent",
                         "a from-scratch run left the previous record in "
                         "place, so a later restart could return a stale "
                         "answer as if this run had finished")

    def test_without_a_record_a_restart_still_replays(self):
        self._run_expecting_to_get_past_the_record_check(restart=True)


try:
    from pyscf import ao2mo as _ao2mo          # noqa: F401
    from pyscf.tools import fcidump as _fcidump_tool
    HAVE_PYSCF = True
except Exception:  # pragma: no cover
    # Deliberately broad.  A pyscf whose scipy/numpy pairing is mismatched
    # raises AttributeError from deep inside scipy.sparse rather than
    # ImportError, and catching only ImportError lets that take down the
    # whole module -- every test in this file, not just the ones needing
    # pyscf.
    HAVE_PYSCF = False


@unittest.skipIf(sqd_solver is None or np is None, "numpy / solver missing")
@unittest.skipUnless(HAVE_PYSCF, "pyscf not installed")
class TestCompletedLoopRecordsThenPrunes(unittest.TestCase):
    """The end of the loop, exercised for real: record, then prune, in order.

    This is the one test that runs `_run_sqd_iterations_upstream` all the way
    through a (stubbed) diagonalization, so it pins the part the lower-level
    tests cannot reach: that the loop actually writes the record, that
    `prune_scratch: aggressive` actually reclaims the wavefunctions
    afterwards, and that a following restart then needs neither.

    Stubbed: upstream's `diagonalize_fermionic_hamiltonian` and qiskit's
    `BitArray`.  Real: the FCIDUMP, written by pyscf and read back by the
    function under test.
    """

    NORB, NELEC = 4, (2, 2)

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.fcidump = os.path.join(self.tmp, "fci_dump.txt")
        self.counts = os.path.join(self.tmp, "count_dict.txt")

        rng = np.random.default_rng(0)
        h1 = rng.standard_normal((self.NORB, self.NORB))
        h1 = h1 + h1.T
        eri = np.zeros((self.NORB,) * 4)
        _fcidump_tool.from_integrals(self.fcidump, h1, eri, self.NORB,
                                     self.NELEC, nuc=0, ms=0,
                                     orbsym=[1] * self.NORB)
        # Two configurations, 1024 shots in total.
        with open(self.counts, "w") as fh:
            fh.write("{'00110011': 1000, '01100110': 24}\n")

        self.strs_a = np.array([3, 5], dtype=np.int64)
        self.strs_b = np.array([3, 6], dtype=np.int64)
        self.calls = []
        self.boom = []          # non-empty => the diagonalization dies
        self._stub()

        # Three call directories with wavefunctions, as a finished loop
        # leaves behind before pruning.
        for call in ("upstream_call_0001", "upstream_call_0002"):
            for j in range(2):
                w = os.path.join(self.tmp, call, "batch_%d" % j)
                os.makedirs(w)
                for fn in ("matrixformwf.txt", "sbd_solver_logfile.log",
                           "sbd_job.status"):
                    with open(os.path.join(w, fn), "w") as fh:
                        fh.write("x")

    def _stub(self):
        import sys
        import types

        norb, nelec = self.NORB, self.NELEC
        strs_a, strs_b = self.strs_a, self.strs_b
        calls = self.calls

        class _SCIState:
            amplitudes = np.array([[0.9, 0.1], [0.2, 0.3]])
            ci_strs_a = strs_a
            ci_strs_b = strs_b

        class _Result:
            energy = -3.25
            sci_state = _SCIState()
            orbital_occupancies = (np.zeros(norb), np.zeros(norb))

        boom = self.boom

        def diagonalize(hcore, eri, bit_array, **kw):
            calls.append(kw)
            if boom:
                raise RuntimeError("SBD died mid-loop (simulated)")
            # Upstream drives the callback once per iteration; do the same so
            # the recorded history is populated the way a real run's is.
            cb = kw.get("callback")
            if cb is not None:
                class _R:
                    energy = -3.25

                    class sci_state:
                        amplitudes = np.zeros((2, 2))
                cb([_R(), _R()])
            return _Result()

        class _BitArray:
            def __init__(self, shots):
                self.num_shots = shots

            @classmethod
            def from_counts(cls, counts, num_bits=None):
                return cls(int(sum(counts.values())))

        installed = []

        def install(name, **attrs):
            previous = sys.modules.get(name)
            mod = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(mod, k, v)
            sys.modules[name] = mod
            installed.append((name, previous))

        # Only install a qiskit stub if the real one is absent, so this test
        # exercises the genuine BitArray wherever it is available.
        if "qiskit" not in sys.modules:
            try:
                import qiskit  # noqa: F401
            except ImportError:
                install("qiskit")
                install("qiskit.primitives")
                install("qiskit.primitives.containers", BitArray=_BitArray)
                install("qiskit.primitives.containers.bit_array",
                        BitArray=_BitArray)
        install("qiskit_addon_sqd")
        install("qiskit_addon_sqd.fermion",
                diagonalize_fermionic_hamiltonian=diagonalize,
                SCIResult=object, SCIState=object)

        def restore():
            for name, previous in reversed(installed):
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous
        self.addCleanup(restore)

    def _run(self, cfg, restart=False):
        return sqd_solver._run_sqd_iterations_upstream(
            sqd_cfg=cfg, sqd_workdir=self.tmp, norb=self.NORB,
            nelec=self.NELEC, fcidump_path=self.fcidump,
            count_dict_path=self.counts, restart=restart)

    def _cfg(self, prune):
        return {"engine": "upstream", "seed": 11, "iterations": 5,
                "n_batches": 2, "prune_scratch": prune,
                "__fcidump_path": self.fcidump}

    def _wavefunctions(self):
        return sorted(glob.glob(os.path.join(
            self.tmp, "upstream_call_*", "batch_*", "matrixformwf.txt")))

    def test_a_completed_loop_writes_the_record(self):
        out = self._run(self._cfg("none"))
        self.assertAlmostEqual(out["best"]["energy"], -3.25, 12)
        self.assertTrue(sqd_solver.loop_record_present(self.tmp),
                        "the loop finished but wrote no completion record, so "
                        "a restart would replay it and aggressive pruning "
                        "would stay unsafe")

    def test_safe_level_keeps_the_wavefunctions(self):
        self._run(self._cfg("safe"))
        self.assertEqual(len(self._wavefunctions()), 4)

    def test_aggressive_reclaims_them_after_recording(self):
        self.assertEqual(len(self._wavefunctions()), 4)
        self._run(self._cfg("aggressive"))
        self.assertTrue(sqd_solver.loop_record_present(self.tmp))
        self.assertEqual(self._wavefunctions(), [],
                         "aggressive pruning did not reclaim the per-batch "
                         "wavefunctions even though the loop completed")

    def test_the_restart_after_aggressive_pruning_succeeds(self):
        # The whole point, start to finish: run, prune everything away, then
        # restart and get the same answer back without replaying.
        first = self._run(self._cfg("aggressive"))
        self.assertEqual(self._wavefunctions(), [])
        n_before = len(self.calls)
        second = self._run(self._cfg("aggressive"), restart=True)
        self.assertEqual(len(self.calls), n_before,
                         "the restart re-entered the diagonalization instead "
                         "of using the record")
        self.assertEqual(second["best"]["energy"], first["best"]["energy"])
        np.testing.assert_array_equal(second["best"]["ci_strs_a_unique"],
                                      first["best"]["ci_strs_a_unique"])
        np.testing.assert_array_equal(second["best"]["sci_coeff_flat"],
                                      first["best"]["sci_coeff_flat"])
        self.assertEqual(second["history"], first["history"])

    def test_the_recorded_history_is_what_the_callback_saw(self):
        out = self._run(self._cfg("none"))
        rec, status = sqd_solver.read_loop_completion_record(
            self.tmp,
            sqd_solver.loop_fingerprint(
                sqd_solver.resolve_loop_params(self._cfg("none")),
                sqd_solver.sqd_engine_settings(self._cfg("none")),
                self.NORB, self.NELEC, self.fcidump, self.counts))
        self.assertEqual(status, "ok")
        self.assertEqual(rec["history"], out["history"])
        self.assertEqual(rec["n_iterations"], len(out["history"]))

    def test_best_carries_what_the_no_final_job_path_returns(self):
        # `sqd.ext_sqd: false` with a CI-coefficient assembly route submits no
        # final SBD job at all -- `solve_with_sqd` returns straight from the
        # loop's `best`.  That only works if `best` is shape-compatible with
        # what `_run_ext_sqd` would have returned, so pin the keys that path
        # reads on REAL loop output rather than on a hand-built dict.
        out = self._run(self._cfg("none"))
        best = out["best"]
        for key in ("energy", "sci_coeff_flat",
                    "ci_strs_a_unique", "ci_strs_b_unique"):
            self.assertIn(key, best,
                          "solve_with_sqd reads best[%r] when ext_sqd is off"
                          % key)
        # And the reshape that path performs must be valid.
        n_a = best["ci_strs_a_unique"].size
        n_b = best["ci_strs_b_unique"].size
        self.assertEqual(np.asarray(best["sci_coeff_flat"]).size, n_a * n_b)
        best["sci_coeff_flat"].reshape(n_a, n_b)

    def test_a_fresh_rerun_replaces_rather_than_reuses(self):
        self._run(self._cfg("none"))
        n = len(self.calls)
        self._run(self._cfg("none"), restart=False)
        self.assertEqual(len(self.calls), n + 1,
                         "a from-scratch run reused the previous record")

    def test_a_fresh_run_that_dies_cannot_leave_the_old_answer_behind(self):
        # The hazard the discard exists for, end to end.  Run 1 completes and
        # records E.  Run 2 is from-scratch -- same inputs, so the same
        # fingerprint -- and dies mid-loop.  Run 3 restarts.  If run 2 did not
        # discard run 1's record, run 3 matches that fingerprint and returns
        # run 1's energy as though run 2 had finished, which is a confident
        # wrong answer with nothing in the log to question.
        self._run(self._cfg("none"))
        self.assertTrue(sqd_solver.loop_record_present(self.tmp))

        self.boom.append(True)
        with self.assertRaises(RuntimeError):
            self._run(self._cfg("none"), restart=False)
        self.assertFalse(
            sqd_solver.loop_record_present(self.tmp),
            "the from-scratch run left the previous run's completion record "
            "in place, so the next restart will hand back a stale energy")

        # And the restart must now go back to the loop, not to the record.
        with self.assertRaises(RuntimeError):
            self._run(self._cfg("none"), restart=True)


@unittest.skipIf(sqd_solver is None, "solver missing")
class TestExtSqdKnob(unittest.TestCase):
    """`sqd.ext_sqd`: the published augmented route, or plain SQD."""

    def test_it_defaults_to_the_published_route(self):
        self.assertIs(sqd_solver.resolve_ext_sqd({}), True)
        self.assertIs(sqd_solver.resolve_ext_sqd(None), True)

    def test_booleans_pass_through(self):
        self.assertIs(sqd_solver.resolve_ext_sqd({"ext_sqd": True}), True)
        self.assertIs(sqd_solver.resolve_ext_sqd({"ext_sqd": False}), False)

    def test_yaml_style_strings_are_accepted(self):
        for raw in ("false", "False", " no ", "off", "0"):
            self.assertIs(sqd_solver.resolve_ext_sqd({"ext_sqd": raw}), False,
                          repr(raw))
        for raw in ("true", "TRUE", "yes", "on", "1"):
            self.assertIs(sqd_solver.resolve_ext_sqd({"ext_sqd": raw}), True,
                          repr(raw))

    def test_a_bad_value_raises_rather_than_defaulting(self):
        # Deliberately NOT the `prune_scratch` policy of degrading to the
        # safe level: quietly running the augmented route for someone who
        # asked for plain SQD would publish ext-SQD numbers under a plain-SQD
        # label.  Same reasoning as `batching: trim` + `engine: legacy`.
        for bad in ("maybe", "", "none", 2, [], "truthy"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                sqd_solver.resolve_ext_sqd({"ext_sqd": bad})

    def test_the_error_names_both_options(self):
        with self.assertRaises(ValueError) as ctx:
            sqd_solver.resolve_ext_sqd({"ext_sqd": "maybe"})
        msg = str(ctx.exception)
        self.assertIn("true", msg)
        self.assertIn("false", msg)

    def test_the_final_job_truth_table(self):
        # Exactly one of the four combinations skips the final SBD job.
        # Inverted, this either wastes the most expensive job in the workflow
        # or hands `dm1 = dm2 = None` to a route that needs RDMs.
        f = sqd_solver.needs_final_sbd_job
        self.assertIs(f(True, True), True)    # ext-SQD + RDM routes
        self.assertIs(f(True, False), True)   # ext-SQD + CI routes
        self.assertIs(f(False, True), True)   # plain SQD, RDMs still needed
        self.assertIs(f(False, False), False)  # plain SQD, CI routes only

    def test_the_skip_is_only_ever_the_plain_ci_combination(self):
        # Stated the other way round, so a mutation that widens the skip is
        # caught even if it happens to keep the table above consistent.
        f = sqd_solver.needs_final_sbd_job
        skipped = [(e, r) for e in (True, False) for r in (True, False)
                   if not f(e, r)]
        self.assertEqual(skipped, [(False, False)])


@unittest.skipIf(sqd_solver is None or np is None, "solver / numpy missing")
class TestPlainSqdFinalJob(unittest.TestCase):
    """`_run_ext_sqd(augment=False)` -- the final job without the expansion."""

    NORB, NELEC = 4, (2, 2)

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        # The best-batch artefacts the loop leaves at the workdir root.  The
        # address files are NON-unique -- one entry per determinant pair --
        # which is why the plain route has to unique them per spin.
        self.addr_a = np.array([3, 3, 5, 5], dtype=np.int64)
        self.addr_b = np.array([3, 5, 3, 5], dtype=np.int64)
        np.savetxt(os.path.join(
            self.tmp, "address_alpha_for_lowest_energy_batch.txt"), self.addr_a)
        np.savetxt(os.path.join(
            self.tmp, "address_beta_for_lowest_energy_batch.txt"), self.addr_b)
        np.savetxt(os.path.join(
            self.tmp, "sci_vector_for_lowest_energy_batch.txt"),
            np.array([0.9, 0.2, 0.2, 0.1]))

        self.jobs = []

        def stub_submit(cfg, workdir, strsa, strsb, norb, with_rdm,
                        verbose=None, job_label="batch"):
            os.makedirs(workdir, exist_ok=True)
            self.jobs.append({"workdir": workdir, "strsa": np.asarray(strsa),
                              "strsb": np.asarray(strsb),
                              "label": job_label, "with_rdm": with_rdm})

        def stub_parse(workdir, norb, nelec, with_rdm):
            out = {
                "energy": -2.5,
                "sci_coeff_flat": np.array([0.9, 0.1, 0.1, 0.05]),
                "ci_strs_a_unique": np.array([3, 5], dtype=np.int64),
                "ci_strs_b_unique": np.array([3, 5], dtype=np.int64),
                "ci_strs_a_nonunique": self.addr_a,
                "ci_strs_b_nonunique": self.addr_b,
                "occupancies": (np.zeros(norb), np.zeros(norb)),
            }
            if with_rdm:
                out["rdm1"] = np.zeros((norb, norb))
                out["rdm2"] = np.zeros((norb,) * 4)
            return out

        for name, repl in (("_submit_one_sbd_job", stub_submit),
                           ("_parse_sbd_batch_outputs", stub_parse)):
            original = getattr(sqd_solver, name)
            setattr(sqd_solver, name, repl)
            self.addCleanup(setattr, sqd_solver, name, original)

    def _run(self, augment, restart=False, with_rdm=True):
        return sqd_solver._run_ext_sqd(
            {"ext_sqd_dprime_cutoff": 1.0e-5}, self.tmp, self.NORB,
            self.NELEC, restart=restart, with_rdm=with_rdm, augment=augment)

    def test_it_solves_the_loops_own_subspace(self):
        self._run(augment=False)
        self.assertEqual(len(self.jobs), 1)
        np.testing.assert_array_equal(self.jobs[0]["strsa"], [3, 5])
        np.testing.assert_array_equal(self.jobs[0]["strsb"], [3, 5])

    def test_it_needs_no_pyci(self):
        # pyci is absent in this environment, so a plain run completing at all
        # is the assertion.  Where pyci IS installed this still holds: the
        # import sits inside the `augment` branch.
        self._run(augment=False)
        self.assertEqual(len(self.jobs), 1)

    @unittest.skipUnless(HAVE_UPSTREAM, "qiskit-addon-sqd not installed")
    def test_the_augmented_route_needs_no_pyci_by_default(self):
        # sqd.ext_sqd_expansion defaults to qiskit (qiskit-addon-sqd)
        self._run(augment=True)
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(os.path.basename(self.jobs[0]["workdir"]),
                         "ext_sqd_iter")
        # 0b0011 and 0b0101 and their singles: every 2-of-4 string
        np.testing.assert_array_equal(self.jobs[0]["strsa"], [3, 5, 6, 9, 10, 12])
        np.testing.assert_array_equal(self.jobs[0]["strsb"], [3, 5, 6, 9, 10, 12])

    def test_the_pyci_route_still_demands_pyci(self):
        if _HAVE_PYCI:
            self.skipTest("pyci installed; the ImportError path cannot fire")
        with self.assertRaises(ImportError) as ctx:
            sqd_solver._run_ext_sqd(
                {"ext_sqd_dprime_cutoff": 1.0e-5, "ext_sqd_expansion": "pyci"},
                self.tmp, self.NORB, self.NELEC, restart=False, with_rdm=True,
                augment=True)
        self.assertIn("default, qiskit", str(ctx.exception),
                      "the error should point at the setting that avoids PyCI")
        self.assertEqual(self.jobs, [])

    def test_the_two_routes_use_different_directories(self):
        self._run(augment=False)
        self.assertEqual(os.path.basename(self.jobs[0]["workdir"]),
                         "plain_sqd_final")

    def test_a_completed_augmented_job_is_not_reused_for_plain_sqd(self):
        # The load-bearing property.  The restart check looks only at the
        # status and output files in its directory, so if the two routes
        # shared one, a restart with `ext_sqd` flipped would hand back a
        # result for a subspace it was never asked to solve -- silently, and
        # with a different energy.
        ext_dir = os.path.join(self.tmp, "ext_sqd_iter")
        os.makedirs(ext_dir)
        with open(os.path.join(ext_dir, "sbd_job.status"), "w") as fh:
            fh.write("DONE\n")
        for fn in ("matrixformwf.txt", "1pRDM.txt", "2pRDM.txt"):
            with open(os.path.join(ext_dir, fn), "w") as fh:
                fh.write("x")

        self._run(augment=False, restart=True)
        self.assertEqual(len(self.jobs), 1,
                         "plain SQD reused the completed ext-SQD job instead "
                         "of solving its own subspace")
        self.assertEqual(os.path.basename(self.jobs[0]["workdir"]),
                         "plain_sqd_final")

    def test_its_own_completed_job_IS_reused_on_restart(self):
        plain_dir = os.path.join(self.tmp, "plain_sqd_final")
        os.makedirs(plain_dir)
        with open(os.path.join(plain_dir, "sbd_job.status"), "w") as fh:
            fh.write("DONE\n")
        for fn in ("matrixformwf.txt", "1pRDM.txt", "2pRDM.txt"):
            with open(os.path.join(plain_dir, fn), "w") as fh:
                fh.write("x")

        out = self._run(augment=False, restart=True)
        self.assertEqual(self.jobs, [], "the finished job was re-solved")
        self.assertAlmostEqual(out["energy"], -2.5, 12)

    def test_the_job_label_distinguishes_the_routes(self):
        self._run(augment=False)
        self.assertEqual(self.jobs[0]["label"], "plainsqd")

    def test_the_root_artefacts_are_prefixed_by_route(self):
        # An archived run folder should say which route produced it from the
        # filenames alone.
        self._run(augment=False)
        for stem in ("address_alpha_for_lowest_energy_batch.txt",
                     "address_beta_for_lowest_energy_batch.txt",
                     "sci_vector_for_lowest_energy_batch.txt"):
            self.assertTrue(
                os.path.exists(os.path.join(self.tmp, "plainSQD_" + stem)),
                stem)
            self.assertFalse(
                os.path.exists(os.path.join(self.tmp, "extSQD_" + stem)),
                "plain SQD must not write the extSQD_ artefacts")

    def test_rdms_come_back_when_asked_for(self):
        out = self._run(augment=False, with_rdm=True)
        self.assertIn("rdm1", out)
        self.assertIn("rdm2", out)
        self.assertTrue(self.jobs[0]["with_rdm"])


@unittest.skipIf(sqd_solver is None, "solver missing")
class TestStdoutLogger(unittest.TestCase):
    """The stand-in logger that makes this module's diagnostics reachable.

    Without it, every `verbose.info(...)` in `sqd_solver` was dead code: the
    driver calls `solve_with_sqd` with no logger, so two dozen lines --
    including every submitted batch's Slurm job id and the restart notices --
    went nowhere.
    """

    def setUp(self):
        self.log = sqd_solver._StdoutLogger()
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def _capture(self, fn, *a, **kw):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn(*a, **kw)
        return buf.getvalue()

    def test_it_formats_lazily_like_a_logger(self):
        out = self._capture(self.log.info, "E=%.3f over %d iter", 1.5, 4)
        self.assertEqual(out.strip(), "E=1.500 over 4 iter")

    def test_a_message_without_arguments_is_passed_through(self):
        # Matches `logging`: with no args, no %-substitution is attempted.
        out = self._capture(self.log.info, "no args here")
        self.assertEqual(out.strip(), "no args here")

    def test_levels_are_labelled(self):
        self.assertTrue(
            self._capture(self.log.warning, "hm %s", "x").startswith("WARNING"))
        self.assertTrue(
            self._capture(self.log.error, "no %s", "y").startswith("ERROR"))

    def test_a_format_mismatch_does_not_raise(self):
        # Pruning and reporting happen after a solve has its answer; a bad
        # format string must not turn that into a failed calculation.
        out = self._capture(self.log.info, "two needed: %d %d", 1)
        self.assertIn("two needed", out)
        out = self._capture(self.log.info, "%d", "not-a-number")
        self.assertIn("not-a-number", out)

    def test_debug_is_as_loud_as_info(self):
        # There is no level to filter on here, so a debug line that vanished
        # would be another silent diagnostic.
        self.assertEqual(self._capture(self.log.debug, "d %s", "x").strip(),
                         "d x")

    def test_the_module_offers_a_shared_instance(self):
        self.assertIsInstance(sqd_solver._PRINT_LOGGER,
                              sqd_solver._StdoutLogger)

    def test_resolve_prefers_a_real_logger(self):
        sentinel = object()
        self.assertIs(sqd_solver._resolve_logger(sentinel), sentinel)
        self.assertIs(sqd_solver._resolve_logger(None),
                      sqd_solver._PRINT_LOGGER)

    @unittest.skipUnless(HAVE_PYSCF, "solve_with_sqd imports pyscf")
    def test_solve_with_sqd_substitutes_it(self):
        # The wiring, pinned cheaply: the substitution is the first statement
        # of `solve_with_sqd`, so it has already run by the time a config
        # with no `sqd:` block is rejected.  Without this test, deleting that
        # line would silence two dozen diagnostics with every test still
        # green -- which is exactly how they came to be dead.
        seen = []

        original = sqd_solver._resolve_logger

        def spy(verbose):
            seen.append(verbose)
            return original(verbose)

        sqd_solver._resolve_logger = spy
        try:
            with self.assertRaises(ValueError):
                sqd_solver.solve_with_sqd(None, {}, self.tmp)
        finally:
            sqd_solver._resolve_logger = original
        self.assertEqual(seen, [None],
                         "solve_with_sqd did not resolve a logger before "
                         "doing anything else")


if __name__ == "__main__":
    unittest.main()
