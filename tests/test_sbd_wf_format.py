"""`sbd_wf_format`: SBD's wavefunction dump as text (default) or as `.bin`.

The `.bin` dump holds the amplitudes alone, so the code rebuilds each line's
strings from the det files.  These tests pin that the rebuilt dump reads back
as the text dump of the same state does, that the default changes nothing --
the same SBD command, the same files removed before a submit, the same
pruning -- and that every place that reads, checks, keeps or prunes the dump
handles `.bin` when it is chosen.
"""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "Source"))

try:
    import numpy as np
    import sbd_wrapper
    import scratch_pruning
    HAVE_WRAPPER = True
except Exception:  # pragma: no cover
    HAVE_WRAPPER = False

try:
    import sqd_solver
    HAVE_SOLVER = True
except Exception:  # pragma: no cover
    HAVE_SOLVER = False

try:
    import pyscf  # noqa: F401
    HAVE_PYSCF = True
except Exception:  # pragma: no cover
    HAVE_PYSCF = False


NORB = 4
# Det files as the code writes them: not sorted, and (alpha) with a repeat.
ALPHA = ["0101", "0011", "1001", "0011"]
BETA = ["0110", "0011", "1010"]


def _write(path, lines):
    with open(path, "w") as fh:
        fh.write("".join(l + "\n" for l in lines))


def _plant_batch(d, fmt, amps=None):
    """A batch directory as SBD (sbd_shuffle 0) leaves it: the det files and
    one dump of the same state, as text or as .bin.  Returns the amplitudes
    in dump order (ia-major over the sorted unique strings)."""
    os.makedirs(d, exist_ok=True)
    _write(os.path.join(d, "AlphaDets.txt"), ALPHA)
    _write(os.path.join(d, "BetaDets.txt"), BETA)
    a = sorted(set(ALPHA), key=lambda s: int(s, 2))
    b = sorted(set(BETA), key=lambda s: int(s, 2))
    if amps is None:
        rng = np.random.default_rng(7)
        amps = rng.standard_normal(len(a) * len(b))
        amps /= np.linalg.norm(amps)
    if fmt == "txt":
        lines = []
        k = 0
        for ia, sa in enumerate(a):
            for ib, sb in enumerate(b):
                lines.append("%.6e # %d: %s %d: %s" % (amps[k], ia, sa, ib, sb))
                k += 1
        _write(os.path.join(d, "matrixformwf.txt"), lines)
    else:
        np.asarray(amps, dtype=np.float64).tofile(
            os.path.join(d, "matrixformwf.bin"))
    return amps


@unittest.skipUnless(HAVE_WRAPPER, "numpy / sbd_wrapper unavailable")
class TestReader(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_bin_reads_back_as_the_text_dump_of_the_same_state(self):
        t = os.path.join(self.tmp, "t")
        b = os.path.join(self.tmp, "b")
        amps = _plant_batch(t, "txt")
        _plant_batch(b, "bin", amps)
        ct, at, bt = sbd_wrapper.read_matrix_form_wf(t)
        cb, ab, bb = sbd_wrapper.read_matrix_form_wf(b)
        np.testing.assert_array_equal(at, ab)
        np.testing.assert_array_equal(bt, bb)
        # the text dump carries 6 significant digits, the .bin full float64
        np.testing.assert_allclose(ct, cb, rtol=1e-5, atol=0)
        np.testing.assert_array_equal(cb, amps)
        self.assertEqual(ab.dtype, np.int64)

    def test_text_dump_is_read_as_before(self):
        d = os.path.join(self.tmp, "t")
        _plant_batch(d, "txt")
        path = os.path.join(d, "matrixformwf.txt")
        c, a, b = sbd_wrapper.read_matrix_form_wf(d)
        np.testing.assert_array_equal(
            c, np.asarray(sbd_wrapper.extract_sci_coeff(path), dtype=float))
        np.testing.assert_array_equal(
            a, [int(s, 2) for s in sbd_wrapper.extract_bitstring_column(path, 0)])
        np.testing.assert_array_equal(
            b, [int(s, 2) for s in sbd_wrapper.extract_bitstring_column(path, 1)])

    def test_bin_of_the_wrong_size_raises(self):
        d = os.path.join(self.tmp, "b")
        _plant_batch(d, "bin", np.ones(5))
        with self.assertRaisesRegex(RuntimeError, "expected 3 x 3"):
            sbd_wrapper.read_matrix_form_wf(d)

    def test_no_dump_or_two_dumps_raise(self):
        d = os.path.join(self.tmp, "b")
        os.makedirs(d)
        with self.assertRaisesRegex(RuntimeError, "none"):
            sbd_wrapper.read_matrix_form_wf(d)
        amps = _plant_batch(d, "txt")
        _plant_batch(d, "bin", amps)
        with self.assertRaisesRegex(RuntimeError, "expected one"):
            sbd_wrapper.read_matrix_form_wf(d)


@unittest.skipUnless(HAVE_WRAPPER, "numpy / sbd_wrapper unavailable")
class TestDumpNameAndRemoval(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_names(self):
        self.assertEqual(sbd_wrapper.wf_dump_name({}), "matrixformwf.txt")
        self.assertEqual(sbd_wrapper.wf_dump_name({"sbd_wf_format": "txt",
                                                   "sbd_shuffle": 1}),
                         "matrixformwf.txt")
        self.assertEqual(sbd_wrapper.wf_dump_name({"sbd_wf_format": "bin"}),
                         "matrixformwf.bin")
        with self.assertRaisesRegex(ValueError, "sbd_shuffle 0"):
            sbd_wrapper.wf_dump_name({"sbd_wf_format": "bin", "sbd_shuffle": 1})
        with self.assertRaisesRegex(ValueError, "'txt' or 'bin'"):
            sbd_wrapper.wf_dump_name({"sbd_wf_format": "npy"})

    def _both(self):
        for fn in sbd_wrapper.WF_NAMES:
            _write(os.path.join(self.tmp, fn), ["x"])

    def test_default_removes_only_a_bin(self):
        # main never deleted a text dump before a submit; the default still
        # does not.
        self._both()
        sbd_wrapper.remove_wf_dumps(self.tmp, {})
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "matrixformwf.txt")))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "matrixformwf.bin")))

    def test_bin_removes_both(self):
        self._both()
        sbd_wrapper.remove_wf_dumps(self.tmp, {"sbd_wf_format": "bin"})
        for fn in sbd_wrapper.WF_NAMES:
            self.assertFalse(os.path.exists(os.path.join(self.tmp, fn)))


@unittest.skipUnless(HAVE_WRAPPER, "numpy / scratch_pruning unavailable")
class TestPruningPrimitives(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def _files(self):
        return sorted(os.listdir(self.tmp))

    def test_tier1_keeps_det_files_only_with_a_bin(self):
        _plant_batch(self.tmp, "txt")
        _write(os.path.join(self.tmp, "sbd_job.sh"), ["x"])
        self.assertEqual(scratch_pruning.prune_tier1(self.tmp), 3)
        self.assertEqual(self._files(), ["matrixformwf.txt"])
        shutil.rmtree(self.tmp)
        _plant_batch(self.tmp, "bin")
        _write(os.path.join(self.tmp, "sbd_job.sh"), ["x"])
        self.assertEqual(scratch_pruning.prune_tier1(self.tmp), 1)
        self.assertEqual(self._files(),
                         ["AlphaDets.txt", "BetaDets.txt", "matrixformwf.bin"])

    def test_tier2_takes_the_det_files_with_a_bin(self):
        _plant_batch(self.tmp, "bin")
        self.assertEqual(scratch_pruning.prune_wf_dump(self.tmp), 3)
        self.assertEqual(self._files(), [])

    def test_tier2_on_a_text_dump_removes_it_alone(self):
        _plant_batch(self.tmp, "txt")
        self.assertEqual(scratch_pruning.prune_wf_dump(self.tmp), 1)
        self.assertEqual(self._files(), ["AlphaDets.txt", "BetaDets.txt"])


@unittest.skipUnless(HAVE_WRAPPER and HAVE_SOLVER, "sqd_solver unavailable")
class TestSqdPaths(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    CFG = {"sbd_exe_path_cpu": "/x/sbd", "proc_type": 0,
           "sbd_dav_iteration": 100, "sbd_block": 10, "sbd_tolerance": 1e-8,
           "sbd_init": 0, "sbd_shuffle": 0, "sbd_carryover_ratio": 0.5,
           "cpus_per_batch": 2}

    def _cmd(self, **over):
        cfg = dict(self.CFG, **over)
        return sqd_solver._build_sbd_command(
            cfg, os.path.join(self.tmp, "fci_dump.txt"),
            os.path.join(self.tmp, "AlphaDets.txt"),
            os.path.join(self.tmp, "BetaDets.txt"), with_rdm=False)

    def test_command_names_the_dump(self):
        self.assertTrue(self._cmd().endswith(
            "--rdm 0 --dump_matrix_form_wf matrixformwf.txt"))
        self.assertEqual(self._cmd(sbd_wf_format="txt"), self._cmd())
        self.assertEqual(self._cmd(sbd_wf_format="bin"),
                         self._cmd().replace("matrixformwf.txt",
                                             "matrixformwf.bin"))

    def test_readable_dump(self):
        d = os.path.join(self.tmp, "b")
        _plant_batch(d, "bin")
        self.assertTrue(sqd_solver._wf_dump_readable(d))
        os.remove(os.path.join(d, "BetaDets.txt"))
        self.assertFalse(sqd_solver._wf_dump_readable(d))
        t = os.path.join(self.tmp, "t")
        _plant_batch(t, "txt")
        self.assertTrue(sqd_solver._wf_dump_readable(t))

    def _iteration(self, fmt):
        it = os.path.join(self.tmp, "iter_001")
        for j in range(3):
            w = os.path.join(it, "batch_%03d" % j)
            _plant_batch(w, fmt)
            _write(os.path.join(w, "sbd_job.status"), ["DONE"])
            _write(os.path.join(w, "sbd_job.sh"), ["x"])
        return it

    def test_legacy_aggressive_pruning_keeps_the_best_bin_readable(self):
        it = self._iteration("bin")
        self.assertTrue(sqd_solver._iter_all_batches_done(it, 3))
        sqd_solver._prune_iteration_scratch(it, 3, 1, "aggressive")
        for j in (0, 2):
            self.assertEqual(os.listdir(os.path.join(it, "batch_%03d" % j)),
                             ["sbd_job.status"])
        self.assertTrue(sqd_solver._wf_dump_readable(
            os.path.join(it, "batch_001")))

    def test_legacy_pruning_of_text_dumps_is_unchanged(self):
        it = self._iteration("txt")
        sqd_solver._prune_iteration_scratch(it, 3, 1, "aggressive")
        self.assertEqual(sorted(os.listdir(os.path.join(it, "batch_001"))),
                         ["matrixformwf.txt", "sbd_job.status"])
        self.assertEqual(os.listdir(os.path.join(it, "batch_000")),
                         ["sbd_job.status"])

    def test_upstream_tier1_keeps_a_bin_replayable(self):
        call = os.path.join(self.tmp, "upstream_call_0001")
        for j in range(2):
            _plant_batch(os.path.join(call, "batch_%d" % j), "bin")
        sqd_solver._prune_upstream_call_scratch(call, 2, "aggressive")
        for j in range(2):
            self.assertTrue(sqd_solver._wf_dump_readable(
                os.path.join(call, "batch_%d" % j)))

    def test_upstream_tier2_removes_bin_and_det_files(self):
        call = os.path.join(self.tmp, "upstream_call_0001")
        w = os.path.join(call, "batch_0")
        _plant_batch(w, "bin")
        _write(os.path.join(w, "sbd_job.status"), ["DONE"])
        orig = sqd_solver.loop_record_present
        sqd_solver.loop_record_present = lambda d: True
        self.addCleanup(setattr, sqd_solver, "loop_record_present", orig)
        sqd_solver.prune_completed_calls(self.tmp)
        self.assertEqual(os.listdir(w), ["sbd_job.status"])

    @unittest.skipUnless(HAVE_PYSCF, "pyscf unavailable")
    def test_batch_parse_is_the_same_for_both_dumps(self):
        t = os.path.join(self.tmp, "t")
        b = os.path.join(self.tmp, "b")
        amps = np.round(_plant_batch(t, "txt"), 6)
        # a text dump with exactly the amplitudes the .bin holds
        _plant_batch(t, "txt", amps)
        _plant_batch(b, "bin", amps)
        for d in (t, b):
            _write(os.path.join(d, "sbd_solver_logfile.log"),
                   ["Sample-based diagonalization: Energy = -1.234567890"])
        ot = sqd_solver._parse_sbd_batch_outputs(t, NORB, (2, 2), False)
        ob = sqd_solver._parse_sbd_batch_outputs(b, NORB, (2, 2), False)
        for k in ("sci_coeff_flat", "ci_strs_a_nonunique", "ci_strs_b_nonunique",
                  "ci_strs_a_unique", "ci_strs_b_unique"):
            np.testing.assert_allclose(ot[k], ob[k], rtol=1e-6, err_msg=k)
        for x, y in zip(ot["occupancies"], ob["occupancies"]):
            np.testing.assert_allclose(x, y, atol=1e-6)
        self.assertEqual(ot["energy"], ob["energy"])

    def test_missing_dump_message_is_mains(self):
        d = os.path.join(self.tmp, "b")
        os.makedirs(d)
        _write(os.path.join(d, "sbd_solver_logfile.log"),
               ["Sample-based diagonalization: Energy = -1.0"])
        with self.assertRaisesRegex(RuntimeError, "wrote no matrixformwf.txt"):
            sqd_solver._parse_sbd_batch_outputs(d, NORB, (2, 2), False)



try:
    import external_sci
    HAVE_EXTERNAL_SCI = True
except Exception:  # pragma: no cover
    HAVE_EXTERNAL_SCI = False


@unittest.skipUnless(HAVE_WRAPPER and HAVE_EXTERNAL_SCI,
                     "external_sci / pyscf unavailable")
class TestSciSbdPaths(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.strsa = sorted(set(int(s, 2) for s in ALPHA))
        self.strsb = sorted(set(int(s, 2) for s in BETA))

    def test_dense_mapping_is_the_same_for_both_dumps(self):
        t = os.path.join(self.tmp, "t")
        b = os.path.join(self.tmp, "b")
        amps = np.round(_plant_batch(t, "txt"), 6)
        _plant_batch(t, "txt", amps)
        _plant_batch(b, "bin", amps)
        Ct = external_sci._matrixform_to_dense(t, self.strsa, self.strsb)
        Cb = external_sci._matrixform_to_dense(b, self.strsa, self.strsb)
        np.testing.assert_allclose(Ct, Cb, rtol=1e-6)
        self.assertEqual(Cb.shape, (len(self.strsa), len(self.strsb)))

    def test_dense_mapping_names_the_text_dump_as_before(self):
        d = os.path.join(self.tmp, "t")
        _plant_batch(d, "txt")
        with self.assertRaisesRegex(RuntimeError,
                                    "^matrixformwf.txt contains determinants"):
            external_sci._matrixform_to_dense(d, [0, 100, 200], [0, 100, 200])

    def test_sci_cycle_pruning_keeps_the_latest_bin_readable(self):
        for it in (1, 2):
            _plant_batch(os.path.join(self.tmp, "iter_%03d" % it), "bin")
        external_sci.prune_sci_cycle(self.tmp, 2, "aggressive")
        self.assertEqual(os.listdir(os.path.join(self.tmp, "iter_001")), [])
        self.assertTrue(sqd_solver._wf_dump_readable(
            os.path.join(self.tmp, "iter_002")) if HAVE_SOLVER else True)
        self.assertEqual(sorted(os.listdir(os.path.join(self.tmp, "iter_002"))),
                         ["AlphaDets.txt", "BetaDets.txt", "matrixformwf.bin"])

    def test_rdm_dir_pruning_keeps_a_requested_bin(self):
        _plant_batch(self.tmp, "bin")
        external_sci.prune_sbd_rdm_dir(self.tmp, "aggressive", prune_wf=False)
        self.assertEqual(sorted(os.listdir(self.tmp)),
                         ["AlphaDets.txt", "BetaDets.txt", "matrixformwf.bin"])
        external_sci.prune_sbd_rdm_dir(self.tmp, "aggressive", prune_wf=True)
        self.assertEqual(os.listdir(self.tmp), [])

if __name__ == "__main__":
    unittest.main()
