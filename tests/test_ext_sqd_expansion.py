"""ext-SQD's single-excitation step without PyCI (`sqd.ext_sqd_expansion`).

The default, ``qiskit``, adds the single excitations of the dominant
determinants with qiskit-addon-sqd's ``fermion.enlarge_batch_from_transitions``;
``pyci`` keeps the original PyCI step.  ext-SQD hands SBD only the unique alpha
and unique beta strings of the expanded set, so the two must agree on those.

* ``fixtures/ext_sqd_pyci_reference.json``: four archived MIQuLab ext-SQD runs
  made with PyCI on a Linux cluster (15 orbitals / 18 electrons from the
  legacy, upstream and trim engines; 24 orbitals / 16 electrons from the
  original post-processing workflow).  Per run: ``norb``, the dominant
  determinants (``a_prime`` / ``b_prime``, best batch with |c|^2 > 1e-5) and
  the unique alpha / beta strings of PyCI's expanded set, read back from the
  final SBD job's dump.  The new step must reproduce them exactly.
* Random inputs against two pure-Python references: the per-spin closure, and
  PyCI's per-determinant rule (each determinant, its alpha singles with the
  same beta string, its beta singles with the same alpha string).
"""

import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "Source"))

try:
    import qiskit_addon_sqd.fermion  # noqa: F401
    import sqd_solver
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "fixtures", "ext_sqd_pyci_reference.json")
RUNS = ("legacy_15o18e", "upstream_15o18e", "trim_15o18e", "workflow_24o16e")


def _singles(x, norb):
    occ = [i for i in range(norb) if x >> i & 1]
    vir = [i for i in range(norb) if not x >> i & 1]
    return {x ^ (1 << i) ^ (1 << a) for i in occ for a in vir}


def _pyci_rule(a_prime, b_prime, norb):
    """PyCI's ``fullci_wfn``: add_det, then add_excited_dets(1, det) for
    every determinant; unique strings per spin."""
    dets = set()
    for a, b in zip(map(int, a_prime), map(int, b_prime)):
        dets.add((a, b))
        dets.update((x, b) for x in _singles(a, norb))
        dets.update((a, y) for y in _singles(b, norb))
    return (np.array(sorted({d[0] for d in dets}), dtype=np.int64),
            np.array(sorted({d[1] for d in dets}), dtype=np.int64))


def _random_strings(rng, n, norb, nel):
    return np.array([sum(1 << int(i) for i in rng.choice(norb, nel, replace=False))
                     for _ in range(n)], dtype=np.int64)


@unittest.skipUnless(HAVE, "qiskit-addon-sqd unavailable")
class TestAgainstPyCIRuns(unittest.TestCase):

    @staticmethod
    def _load():
        with open(FIXTURE) as fh:
            runs = json.load(fh)["runs"]
        return {f"{r}_{k}": (np.array(v, dtype=np.int64) if isinstance(v, list) else v)
                for r, d in runs.items() for k, v in d.items()}

    def test_archived_runs_are_reproduced(self):
        ref = self._load()
        for run in RUNS:
            with self.subTest(run=run):
                norb = int(ref[f"{run}_norb"])
                a, b = sqd_solver._expand_singles_qiskit(
                    ref[f"{run}_a_prime"], ref[f"{run}_b_prime"], norb)
                np.testing.assert_array_equal(a, ref[f"{run}_pyci_alpha"])
                np.testing.assert_array_equal(b, ref[f"{run}_pyci_beta"])

    def test_fixture_matches_the_pyci_rule(self):
        # the pure-Python statement of PyCI's rule agrees with PyCI's output,
        # so the random tests below compare against the right thing
        ref = self._load()
        for run in RUNS:
            with self.subTest(run=run):
                a, b = _pyci_rule(ref[f"{run}_a_prime"], ref[f"{run}_b_prime"],
                                  int(ref[f"{run}_norb"]))
                np.testing.assert_array_equal(a, ref[f"{run}_pyci_alpha"])
                np.testing.assert_array_equal(b, ref[f"{run}_pyci_beta"])


@unittest.skipUnless(HAVE, "qiskit-addon-sqd unavailable")
class TestRandom(unittest.TestCase):

    def test_pyci_rule_on_random_determinants(self):
        rng = np.random.default_rng(7)
        for norb, na, nb, n in [(4, 2, 2, 3), (8, 3, 2, 20), (12, 6, 6, 60),
                                (17, 1, 16, 9), (30, 15, 14, 25)]:
            with self.subTest(norb=norb, na=na, nb=nb):
                a = _random_strings(rng, n, norb, na)
                b = _random_strings(rng, n, norb, nb)
                got = sqd_solver._expand_singles_qiskit(a, b, norb)
                want = _pyci_rule(a, b, norb)
                np.testing.assert_array_equal(got[0], want[0])
                np.testing.assert_array_equal(got[1], want[1])

    def test_chunking_and_padding(self):
        # more rows than one chunk, a partial last chunk, duplicates
        rng = np.random.default_rng(3)
        x = _random_strings(rng, 23, 10, 4)
        x = np.concatenate([x, x[:5]])
        want = np.array(sorted(set(map(int, x)).union(
            *(_singles(int(v), 10) for v in x))), dtype=np.int64)
        for chunk in (1, 4, 7, 256):
            np.testing.assert_array_equal(
                sqd_solver._single_excitation_closure(x, 10, chunk=chunk), want)

    def test_edges(self):
        self.assertEqual(sqd_solver._single_excitation_closure([], 6).size, 0)
        # a full or empty string has no single excitations
        np.testing.assert_array_equal(
            sqd_solver._single_excitation_closure([0b111], 3), [0b111])
        np.testing.assert_array_equal(
            sqd_solver._single_excitation_closure([0], 3), [0])
        np.testing.assert_array_equal(
            sqd_solver._single_excitation_closure([1], 3), [1, 2, 4])
        with self.assertRaises(ValueError):
            sqd_solver._single_excitation_closure([1], 64)


@unittest.skipUnless(HAVE, "qiskit-addon-sqd unavailable")
class TestSetting(unittest.TestCase):

    def test_values(self):
        self.assertEqual(sqd_solver._ext_sqd_expansion({}), "qiskit")
        self.assertEqual(sqd_solver._ext_sqd_expansion(
            {"ext_sqd_expansion": " PyCI "}), "pyci")
        with self.assertRaisesRegex(ValueError, "qiskit or pyci"):
            sqd_solver._ext_sqd_expansion({"ext_sqd_expansion": "ffsim"})
        with self.assertRaisesRegex(ValueError, "qiskit or pyci"):
            sqd_solver.check_opt_in_options({"ext_sqd_expansion": "x"})
        sqd_solver.check_opt_in_options({"ext_sqd_expansion": "pyci"})


if __name__ == "__main__":
    unittest.main()
