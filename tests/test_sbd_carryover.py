"""`sqd.sbd_carryover`: SBD selects the legacy loop's carryover.

With the option set, loop batches pass `--carryover_type 4` and the loop reads
each batch's energy, occupancies and carryover from SBD's log and files; the
dump is read only after the loop.  These tests pin the option's checks
(including the refusal under `sqd.engine: upstream`, before any job), the
parse of SBD's log lines as SBD prints them, and that with the option unset
the command and the calls are main's.
"""

import json
import os
import re
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "Source"))

try:
    import numpy as np
    import sbd_wrapper
    import sqd_solver
    HAVE_SOLVER = True
except Exception:  # pragma: no cover
    HAVE_SOLVER = False

try:
    import pyscf  # noqa: F401
    import qiskit_addon_sqd  # noqa: F401
    HAVE_LOOP_DEPS = True
except Exception:  # pragma: no cover
    HAVE_LOOP_DEPS = False


ON = {"sbd_carryover": True, "sbd_wf_format": "bin", "sbd_shuffle": 0}

CMD_CFG = {"sbd_exe_path_cpu": "/x/sbd", "proc_type": 0,
           "sbd_dav_iteration": 100, "sbd_block": 10, "sbd_tolerance": 1e-8,
           "sbd_init": 0, "sbd_shuffle": 0, "sbd_carryover_ratio": 0.5,
           "cpus_per_batch": 2}


def _write(path, lines):
    with open(path, "w") as fh:
        fh.write("".join(l + "\n" for l in lines))


@unittest.skipUnless(HAVE_SOLVER, "numpy / sqd_solver unavailable")
class TestChecks(unittest.TestCase):

    def test_off_by_default(self):
        self.assertFalse(sqd_solver._sbd_carryover_on({}))
        sqd_solver.check_opt_in_options({})
        sqd_solver.check_opt_in_options(None)

    def test_on_with_its_requirements(self):
        self.assertTrue(sqd_solver._sbd_carryover_on(dict(ON)))
        self.assertTrue(sqd_solver._sbd_carryover_on(dict(ON, engine="legacy")))

    def test_requirements_are_named(self):
        with self.assertRaisesRegex(ValueError, "max_dim unset.*sbd_wf_format bin"):
            sqd_solver._sbd_carryover_on({"sbd_carryover": True, "max_dim": 10})
        with self.assertRaisesRegex(ValueError, "symmetrize_spin true"):
            sqd_solver._sbd_carryover_on(dict(ON, symmetrize_spin=False))

    def test_upstream_engine_raises(self):
        for engine in ("upstream", " Upstream "):
            with self.assertRaisesRegex(ValueError, "'legacy' only"):
                sqd_solver.check_opt_in_options(dict(ON, engine=engine))

    def test_upstream_raises_before_any_job(self):
        # solve_with_sqd refuses before sampling or any SBD submit.
        calls = []

        def no_job(*a, **k):
            calls.append(a)
            raise AssertionError("a job was submitted")

        for name in ("_submit_job", "_submit_batches_in_parallel"):
            orig = getattr(sqd_solver, name)
            setattr(sqd_solver, name, no_job)
            self.addCleanup(setattr, sqd_solver, name, orig)
        orig = sqd_solver.sqd_quantum_sampling
        self.addCleanup(setattr, sqd_solver, "sqd_quantum_sampling", orig)
        sqd_solver.sqd_quantum_sampling = None   # any use would fail
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        try:
            import pyscf  # noqa: F401
        except Exception:
            self.skipTest("pyscf unavailable (solve_with_sqd imports it)")
        with self.assertRaisesRegex(ValueError, "'legacy' only"):
            sqd_solver.solve_with_sqd(
                None, {"sqd": dict(ON, engine="upstream")},
                os.path.join(tmp, "sqd_scratch_0"))
        self.assertEqual(calls, [])
        self.assertFalse(os.path.exists(os.path.join(tmp, "sqd_scratch_0")))


@unittest.skipUnless(HAVE_SOLVER, "numpy / sqd_solver unavailable")
class TestCommand(unittest.TestCase):

    def _cmd(self, cfg, loop):
        d = "/w/iter_001/batch_000"
        return sqd_solver._build_sbd_command(
            dict(CMD_CFG, **cfg), "/w/fci_dump.txt", d + "/AlphaDets.txt",
            d + "/BetaDets.txt", with_rdm=False, loop_carryover=loop)

    def test_unset_is_mains_command(self):
        base = self._cmd({}, False)
        self.assertNotIn("carryover_type", base)
        self.assertEqual(self._cmd({}, True), base)
        # set, but not a loop batch (ext-SQD, other callers)
        self.assertNotIn("carryover_type", self._cmd(ON, False))

    def test_loop_batch_gets_type_4(self):
        cmd = self._cmd(dict(ON, carryover_threshold=1e-4), True)
        self.assertTrue(cmd.endswith(
            " --dump_matrix_form_wf matrixformwf.bin --carryover_type 4"
            " --carryover_threshold 0.0001"
            " --carryover_adetfile /w/iter_001/batch_000/co_adet.txt"
            " --carryover_bdetfile /w/iter_001/batch_000/co_bdet.txt"), cmd)


def _plant_sbd_batch(w, strsa, strsb, norb, energy, seed, threshold):
    """What SBD (--carryover_type 4, sbd_wf_format bin, shuffle 0) leaves in
    a batch directory, its log lines in the form SBD's main prints them."""
    os.makedirs(w, exist_ok=True)
    sbd_wrapper.write_into_dets(w, sbd_wrapper.gen_dets(strsa, norb), "Alpha")
    sbd_wrapper.write_into_dets(w, sbd_wrapper.gen_dets(strsb, norb), "Beta")
    a = np.array(sorted(set(int(x) for x in strsa)), dtype=np.int64)
    b = np.array(sorted(set(int(x) for x in strsb)), dtype=np.int64)
    rng = np.random.default_rng(seed)
    amps = rng.standard_normal(a.size * b.size) * 1e-3
    amps[0] = 1.0
    amps /= np.linalg.norm(amps)
    amps.tofile(os.path.join(w, "matrixformwf.bin"))
    W = np.abs(amps.reshape(a.size, b.size)) >= threshold
    co_a = a[W.any(axis=1)]
    co_b = b[W.any(axis=0)]
    occ = rng.uniform(0, 1, norb)
    _write(os.path.join(w, "sbd_solver_logfile.log"), [
        " Sample-based diagonalization: Energy = %.12f" % energy,
        " Sample-based diagonalization: density = [" +
        ",".join("%.16g" % (2 * x) for x in occ),
        " Sample-based diagonalization: density_alpha = [" +
        ",".join("%.16g" % x for x in occ) + "]",
        " Sample-based diagonalization: density_beta = [" +
        ",".join("%.16g" % x for x in occ) + "]",
        " Sample-based diagonalization: carryover bitstrings = [], size = %d"
        % co_a.size,
    ])
    _write(os.path.join(w, "co_adet.txt"), sbd_wrapper.gen_dets(co_a, norb))
    _write(os.path.join(w, "co_bdet.txt"), sbd_wrapper.gen_dets(co_b, norb))
    _write(os.path.join(w, "sbd_job.status"), ["DONE"])
    return occ, co_a, co_b


@unittest.skipUnless(HAVE_SOLVER, "numpy / sqd_solver unavailable")
class TestLightParse(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_reads_sbds_lines_and_files(self):
        w = os.path.join(self.tmp, "batch_000")
        occ, co_a, co_b = _plant_sbd_batch(
            w, [3, 5, 6], [3, 5, 6, 9], 4, -1.5, 1, 1e-4)
        out = sqd_solver._parse_sbd_batch_light(w)
        self.assertEqual(out["energy"], -1.5)
        self.assertEqual(out["dim"], 12)
        # SBD prints 16 significant digits
        np.testing.assert_allclose(out["occupancies"][0], occ, rtol=1e-15)
        np.testing.assert_allclose(out["occupancies"][1], occ, rtol=1e-15)
        np.testing.assert_array_equal(out["carryover_a"], co_a)
        np.testing.assert_array_equal(out["carryover_b"], co_b)
        self.assertEqual(out["workdir"], w)

    def test_a_build_without_the_lines_raises(self):
        w = os.path.join(self.tmp, "batch_000")
        _plant_sbd_batch(w, [3, 5], [3, 5], 4, -1.5, 1, 1e-4)
        log = os.path.join(w, "sbd_solver_logfile.log")
        with open(log) as fh:
            kept = [l for l in fh if "density_" not in l]
        with open(log, "w") as fh:
            fh.writelines(kept)
        with self.assertRaisesRegex(RuntimeError, "density_alpha"):
            sqd_solver._parse_sbd_batch_light(w)


@unittest.skipUnless(HAVE_SOLVER and HAVE_LOOP_DEPS,
                     "pyscf / qiskit-addon-sqd unavailable")
class TestLegacyLoop(unittest.TestCase):
    """`_run_sqd_iterations` with SBD stubbed by files as SBD writes them."""

    NORB, NELEC = 4, (2, 2)
    # (iteration, batch) -> energy: the overall best is iteration 1's batch
    # 1, the last iteration's best is iteration 2's batch 0, so the returned
    # best is a different batch from the one the ext-SQD inputs come from.
    ENERGY = {(1, 0): -1.0, (1, 1): -3.0, (2, 0): -2.0, (2, 1): -1.5}

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.calls = []

        def fake_submit(cfg, batch_workdirs, ci_strings, norb, with_rdm,
                        verbose=None, job_label="batch", **kw):
            self.calls.append(kw)
            it = int(re.search(r"iter_(\d+)", batch_workdirs[0]).group(1))
            for j, (w, (sa, sb)) in enumerate(zip(batch_workdirs, ci_strings)):
                _plant_sbd_batch(w, sa, sb, norb, self.ENERGY[(it, j)],
                                 10 * it + j, 1e-4)

        orig = sqd_solver._submit_batches_in_parallel
        sqd_solver._submit_batches_in_parallel = fake_submit
        self.addCleanup(setattr, sqd_solver, "_submit_batches_in_parallel",
                        orig)
        counts = {"00110011": 40, "01010101": 30, "10011001": 20,
                  "01100110": 10, "00111010": 5}
        self.counts = os.path.join(self.tmp, "count_dict.txt")
        with open(self.counts, "w") as fh:
            json.dump(counts, fh)

    def _run(self, **cfg):
        sqd_cfg = dict({"iterations": 2, "n_batches": 2,
                        "samples_per_batch": 5, "seed": 3,
                        "energy_tol": 1e-12, "sbd_shuffle": 0}, **cfg)
        return sqd_solver._run_sqd_iterations(
            sqd_cfg, self.tmp, self.NORB, self.NELEC,
            os.path.join(self.tmp, "fci_dump.txt"), self.counts)

    def _ext_inputs(self):
        return [np.loadtxt(os.path.join(self.tmp, fn)) for fn in (
            "address_alpha_for_lowest_energy_batch.txt",
            "address_beta_for_lowest_energy_batch.txt",
            "sci_vector_for_lowest_energy_batch.txt")]

    def test_unset_calls_are_mains(self):
        self._run(sbd_wf_format="bin")
        self.assertEqual(self.calls, [{}, {}])

    def test_set(self):
        res = self._run(**ON)
        self.assertEqual(self.calls, [{"loop_carryover": True}] * 2)
        last = sqd_solver._parse_sbd_batch_outputs(
            os.path.join(self.tmp, "iter_002", "batch_000"),
            self.NORB, self.NELEC, False)
        a, b, v = self._ext_inputs()
        np.testing.assert_array_equal(a, last["ci_strs_a_nonunique"])
        np.testing.assert_array_equal(b, last["ci_strs_b_nonunique"])
        np.testing.assert_array_equal(v, last["sci_coeff_flat"])
        best = res["best"]
        self.assertEqual(best["energy"], -3.0)
        full = sqd_solver._parse_sbd_batch_outputs(
            os.path.join(self.tmp, "iter_001", "batch_001"),
            self.NORB, self.NELEC, False)
        np.testing.assert_array_equal(best["sci_coeff_flat"],
                                      full["sci_coeff_flat"])
        np.testing.assert_array_equal(best["ci_strs_a_unique"],
                                      full["ci_strs_a_unique"])
        self.assertEqual(best["batch_idx"], 1)


if __name__ == "__main__":
    unittest.main()
