"""Size-based solver selection (``ewf.multi_solver``).

The rule lives in ``solver_for_size`` / ``size_is_large``; every call site
goes through them.  These tests pin the two criteria, the boundary, and that
the solve-wave resolution reads the electron count ``criterion: ndet`` needs
from the cluster file rather than failing on the first fragment.
"""

import importlib
import os
import tempfile
import unittest

try:
    drv = importlib.import_module("ewf_geom_opt.EWF-CI_Geom_Opt_HPC")
    import h5py
except Exception as exc:  # the driver needs the full scientific stack
    drv = None
    _why = repr(exc)
else:
    _why = ""


def _block(**kw):
    block = dict(enabled=True, criterion="norb", norb_threshold=13,
                 ndet_threshold=10 ** 7, high_accuracy_solver="FCI",
                 approximate_solver="SCI_SBD")
    block.update(kw)
    return block


@unittest.skipIf(drv is None, f"driver not importable: {_why}")
class TestRule(unittest.TestCase):

    def test_disabled_returns_the_explicit_solver(self):
        self.assertEqual(drv.solver_for_size({}, 40, "SCI"), ("SCI", "explicit"))
        self.assertEqual(
            drv.solver_for_size(_block(enabled=False), 40, "SCI")[0], "SCI")

    def test_norb_boundary_is_large(self):
        self.assertEqual(drv.solver_for_size(_block(), 12, "X")[0], "FCI")
        self.assertEqual(drv.solver_for_size(_block(), 13, "X")[0], "SCI_SBD")

    def test_orbital_rule_is_blind_to_filling(self):
        # CAS(4,14): 14 orbitals, so large by orbitals ...
        self.assertEqual(drv.cluster_ndet(14, 2, 2), 8281)
        self.assertEqual(drv.solver_for_size(_block(), 14, "X", 2, 2)[0],
                         "SCI_SBD")
        # ... but 8,281 determinants, so small by determinants.
        solver, why = drv.solver_for_size(_block(criterion="ndet"), 14, "X", 2, 2)
        self.assertEqual(solver, "FCI")
        self.assertIn("8,281", why)

    def test_ndet_boundary_is_large(self):
        thr = drv.cluster_ndet(14, 2, 2)
        blk = _block(criterion="ndet", ndet_threshold=thr)
        self.assertEqual(drv.size_is_large(blk, 14, 2, 2)[0], True)
        blk["ndet_threshold"] = thr + 1
        self.assertEqual(drv.size_is_large(blk, 14, 2, 2)[0], False)

    def test_ndet_without_electrons_is_an_error(self):
        with self.assertRaises(ValueError):
            drv.solver_for_size(_block(criterion="ndet"), 14, "X")

    def test_wrapper_agrees(self):
        cfg = {"ewf": {"solver": "SCI", "multi_solver": _block(criterion="ndet")}}
        self.assertEqual(drv.choose_solver_for_cluster(14, cfg, 2, 2), "FCI")
        cfg["ewf"]["multi_solver"] = _block()
        self.assertEqual(drv.choose_solver_for_cluster(14, cfg), "SCI_SBD")


@unittest.skipIf(drv is None, f"driver not importable: {_why}")
class TestSolveWaveResolution(unittest.TestCase):
    """``resolve_solve_solver`` reads norb and nocc from the DUMP-wave file."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp))
        cluster_h5, _ = drv.fragment_paths(self.tmp, 0)
        with h5py.File(cluster_h5, "w") as h5:
            grp = h5.create_group("frag0")
            grp.attrs["norb"] = 14
            grp.attrs["nocc"] = 2

    def _cfg(self, **kw):
        return {"ewf": {"solver": "SCI", "multi_solver": _block(**kw)}}

    def test_ndet(self):
        solver, norb, why = drv.resolve_solve_solver(
            0, self._cfg(criterion="ndet"), self.tmp)
        self.assertEqual((solver, norb), ("FCI", 14))
        self.assertIn("nelec (2,2)", why)

    def test_norb(self):
        solver, norb, why = drv.resolve_solve_solver(0, self._cfg(), self.tmp)
        self.assertEqual((solver, norb, why), ("SCI_SBD", 14, "norb 14 >= 13"))

    def test_single_solver_mode(self):
        cfg = {"ewf": {"solver": "SCI", "multi_solver": {"enabled": False}}}
        self.assertEqual(drv.resolve_solve_solver(0, cfg, self.tmp),
                         ("SCI", None, None))


if __name__ == "__main__":
    unittest.main()
