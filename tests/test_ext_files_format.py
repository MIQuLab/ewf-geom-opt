"""`sqd.ext_files_format`: the ext-SQD hand-off files as `.txt` or `.npy`.

The hand-off between the recovery loop (either engine) and the final SBD job
is three files at the SQD root.  These tests pin that `npy` round-trips them
exactly, that a file of the other format under the same name is removed (so
a stale one can never be read), that the reader takes either format, and that
the default writes what `np.savetxt` wrote before.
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
    import sqd_solver
    HAVE_SOLVER = True
except Exception:  # pragma: no cover
    HAVE_SOLVER = False

STEMS = ("address_alpha_for_lowest_energy_batch",
         "address_beta_for_lowest_energy_batch",
         "sci_vector_for_lowest_energy_batch")


@unittest.skipUnless(HAVE_SOLVER, "numpy / sqd_solver unavailable")
class TestExtFilesFormat(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.strs_a = np.array([3, 5, 6], dtype=np.int64)
        self.strs_b = np.array([3, 9], dtype=np.int64)
        rng = np.random.default_rng(5)
        self.amps = rng.standard_normal(6) / 3.0

    def _write(self, fmt):
        sqd_solver._write_best_batch_arrays(
            self.tmp, self.amps, self.strs_a, self.strs_b, fmt)

    def _files(self):
        return sorted(os.listdir(self.tmp))

    def test_values(self):
        self.assertEqual(sqd_solver._ext_files_format({}), "txt")
        self.assertEqual(sqd_solver._ext_files_format({"ext_files_format": "NPY"}),
                         "npy")
        with self.assertRaisesRegex(ValueError, "txt or npy"):
            sqd_solver._ext_files_format({"ext_files_format": "bin"})
        with self.assertRaisesRegex(ValueError, "txt or npy"):
            sqd_solver.check_opt_in_options({"ext_files_format": "h5"})

    def test_default_is_np_savetxt(self):
        self._write("txt")
        self.assertEqual(self._files(), [s + ".txt" for s in STEMS])
        ref = os.path.join(self.tmp, "ref.txt")
        np.savetxt(ref, self.amps)
        with open(ref, "rb") as a, open(os.path.join(
                self.tmp, STEMS[2] + ".txt"), "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_npy_round_trip_is_exact(self):
        self._write("npy")
        self.assertEqual(self._files(), [s + ".npy" for s in STEMS])
        a = sqd_solver._load_ext_array(self.tmp, STEMS[0], as_int=True)
        b = sqd_solver._load_ext_array(self.tmp, STEMS[1], as_int=True)
        v = sqd_solver._load_ext_array(self.tmp, STEMS[2])
        np.testing.assert_array_equal(a, np.repeat(self.strs_a, 2))
        np.testing.assert_array_equal(b, np.tile(self.strs_b, 3))
        np.testing.assert_array_equal(v, self.amps)
        self.assertEqual(a.dtype, np.int64)

    def test_txt_reads_as_before(self):
        self._write("txt")
        a = sqd_solver._load_ext_array(self.tmp, STEMS[0], as_int=True)
        np.testing.assert_array_equal(a, np.loadtxt(os.path.join(
            self.tmp, STEMS[0] + ".txt")).astype(int))

    def test_stale_file_of_the_other_format_is_removed(self):
        self._write("txt")
        self._write("npy")
        self.assertEqual(self._files(), [s + ".npy" for s in STEMS])
        self._write("txt")
        self.assertEqual(self._files(), [s + ".txt" for s in STEMS])

    def test_both_or_neither_raise(self):
        with self.assertRaisesRegex(RuntimeError, "neither"):
            sqd_solver._load_ext_array(self.tmp, STEMS[2])
        self._write("txt")
        np.save(os.path.join(self.tmp, STEMS[2] + ".npy"), self.amps)
        with self.assertRaisesRegex(RuntimeError, "expected one"):
            sqd_solver._load_ext_array(self.tmp, STEMS[2])

    def test_no_temporary_file_is_left(self):
        self._write("npy")
        self.assertFalse([f for f in self._files() if f.endswith(".tmp")])

    def test_plain_sqd_final_job_reads_and_writes_npy(self):
        self._write("npy")
        stale = os.path.join(
            self.tmp, "plainSQD_sci_vector_for_lowest_energy_batch.txt")
        np.savetxt(stale, [0.0])
        submitted = []

        def fake_submit(cfg, workdir, strsa, strsb, norb, with_rdm, **kw):
            submitted.append((np.asarray(strsa), np.asarray(strsb)))

        def fake_parse(workdir, norb, nelec, with_rdm):
            return {"energy": -1.0, "sci_coeff_flat": self.amps,
                    "ci_strs_a_nonunique": np.repeat(self.strs_a, 2),
                    "ci_strs_b_nonunique": np.tile(self.strs_b, 3),
                    "ci_strs_a_unique": self.strs_a,
                    "ci_strs_b_unique": self.strs_b}

        for name, fn in (("_submit_ext_sqd_job", fake_submit),
                         ("_parse_sbd_batch_outputs", fake_parse)):
            orig = getattr(sqd_solver, name)
            setattr(sqd_solver, name, fn)
            self.addCleanup(setattr, sqd_solver, name, orig)
        sqd_solver._run_ext_sqd({"ext_files_format": "npy"}, self.tmp, 4,
                                (2, 2), with_rdm=False, augment=False)
        np.testing.assert_array_equal(submitted[0][0], self.strs_a)
        np.testing.assert_array_equal(submitted[0][1], self.strs_b)
        self.assertFalse(os.path.exists(stale))
        np.testing.assert_array_equal(
            np.load(os.path.join(
                self.tmp, "plainSQD_sci_vector_for_lowest_energy_batch.npy")),
            self.amps)

    def test_legacy_loop_writes_npy(self):
        out = {"energy": -1.0, "batch_idx": 0,
               "sci_coeff_flat": self.amps,
               "ci_strs_a_nonunique": np.repeat(self.strs_a, 2),
               "ci_strs_b_nonunique": np.tile(self.strs_b, 3),
               "ci_strs_a_unique": self.strs_a,
               "ci_strs_b_unique": self.strs_b,
               "occupancies": (np.zeros(4), np.zeros(4))}
        self._write("txt")      # a previous run's text files
        sqd_solver._apply_iteration_outputs(
            [out], 1, self.tmp, None, None, None, None, 1e-8, 1e-5, 1e-4,
            True, ext_fmt="npy")
        self.assertEqual(sorted(f for f in self._files()
                                if "lowest_energy_batch" in f),
                         [s + ".npy" for s in STEMS])
        np.testing.assert_array_equal(
            sqd_solver._load_ext_array(self.tmp, STEMS[2]), self.amps)


if __name__ == "__main__":
    unittest.main()
