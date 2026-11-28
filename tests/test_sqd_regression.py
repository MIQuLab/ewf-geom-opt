"""Regression tests for the SQD route, against the published JCTC campaign.

Order-zero prerequisite #2 of the modernization plan: the guard that has to
exist before the SQD route moves onto upstream's
`diagonalize_fermionic_hamiltonian` or `qiskit-addon-sqd` is unpinned.

Read `fixtures/README.md` first.  The short version: the published runs were
**unseeded**, so their per-batch numbers cannot be reproduced bit-for-bit by
anyone.  These tests therefore pin the things that *are* invariant -- the
reference's integrity, two properties that held exactly across all 304
clusters, and whether our own config still expresses what those runs used --
and leave the seeded numerical re-run to `TestRerun`, which needs SBD.

Everything here runs with no qiskit, no SBD and no cluster, in under a second.
"""

import json
import math
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, "fixtures", "sqd_reference.json")
REPO = os.path.dirname(HERE)

#: The archived campaign is 3.3 GB across ~8800 files, so a CI job that only
#: needs the packaging may legitimately check out the tree without it (sparse
#: checkout).  The reference itself records whether each cluster's inputs were
#: present when it was generated, and that assertion always runs; only the
#: re-verification against the current working tree needs the archive, and it
#: skips when the archive is not there rather than failing.
ARCHIVE = os.path.join(
    REPO, "Examples", "Trp-cage_Single_Point", "JCTC_2026",
    "EWF-SQD_FCI_Data")
ARCHIVE_PRESENT = os.path.isdir(ARCHIVE)

#: Physical knobs the published config.yaml carried, mapped to the key that
#: today's Source/sqd_solver.py reads.  `dprime_cutoff` was renamed on our
#: side; the rest kept their names.  `norb`/`nela` are properties of the
#: cluster rather than config knobs, so they are not in this table.
PUBLISHED_TO_CURRENT = {
    "iterations": "iterations",
    "n_batches": "n_batches",
    "samples_per_batch": "samples_per_batch",
    "carryover_threshold": "carryover_threshold",
    "energy_tol": "energy_tol",
    "occupancies_tol": "occupancies_tol",
    "dprime_cutoff": "ext_sqd_dprime_cutoff",
}

EXPECTED_CLUSTERS = 304


def load_reference():
    with open(REFERENCE) as fh:
        return json.load(fh)


@unittest.skipUnless(os.path.isfile(REFERENCE),
                     "sqd_reference.json missing -- regenerate it with "
                     "tests/fixtures/extract_sqd_reference.py")
class TestReferenceIntegrity(unittest.TestCase):
    """The reference is present, complete, and still backed by its inputs."""

    @classmethod
    def setUpClass(cls):
        cls.doc = load_reference()
        cls.clusters = cls.doc["clusters"]

    def test_schema_version(self):
        # Bump deliberately; a consumer reading an unexpected schema should
        # fail loudly rather than silently mis-read fields.
        self.assertEqual(self.doc["schema"], 1)

    def test_cluster_count_and_conformers(self):
        self.assertEqual(len(self.clusters), EXPECTED_CLUSTERS)
        by_conf = {}
        for c in self.clusters:
            by_conf.setdefault(c["conformer"], []).append(c)
        self.assertEqual(sorted(by_conf), ["Folded", "Unfolded"])
        self.assertEqual(len(by_conf["Folded"]), 151)
        self.assertEqual(len(by_conf["Unfolded"]), 153)

    def test_every_cluster_has_a_final_energy(self):
        for c in self.clusters:
            with self.subTest(conformer=c["conformer"], cluster=c["cluster"]):
                self.assertIn("total_energy_ha", c["ext_sqd"])
                self.assertLess(c["ext_sqd"]["total_energy_ha"], 0.0)

    def test_inputs_were_present_when_generated(self):
        """Always runs: the reference's own record of its inputs."""
        for c in self.clusters:
            with self.subTest(conformer=c["conformer"], cluster=c["cluster"]):
                self.assertTrue(c["has_inputs"]["fci_dump"])
                self.assertTrue(c["has_inputs"]["count_dict_xz"])

    @unittest.skipUnless(ARCHIVE_PRESENT,
                         "archived campaign not checked out (3.3 GB); the "
                         "reference's recorded input flags are still checked")
    def test_every_cluster_still_has_its_inputs(self):
        """The fixture is only useful while the runs remain re-runnable.

        If a future cleanup drops the FCIDUMPs or the count dictionaries from
        the archive, the reference becomes a list of numbers nobody can
        reproduce -- so fail here rather than discover it during a migration.
        """
        for c in self.clusters:
            with self.subTest(conformer=c["conformer"], cluster=c["cluster"]):
                wf = os.path.join(REPO, c["path"], "Workflow")
                self.assertTrue(os.path.isfile(
                    os.path.join(wf, "fci_dump.txt")))
                self.assertTrue(os.path.isfile(
                    os.path.join(wf, "count_dict.txt.xz")))

    def test_conformer_totals_present(self):
        for name in ("Folded", "Unfolded"):
            with self.subTest(conformer=name):
                t = self.doc["conformer_totals"][name]
                self.assertIn("total_partitioned_cumulant_ha", t)
                self.assertIn("total_democratic_ha", t)

    def test_caveat_is_recorded(self):
        # The unseeded-RNG caveat is the single most important thing about
        # this reference.  If it ever gets dropped from the generator, a
        # future reader will draw the wrong conclusion from these numbers.
        self.assertIn("NO seed", self.doc["caveat"])


@unittest.skipUnless(os.path.isfile(REFERENCE), "sqd_reference.json missing")
class TestPublishedInvariants(unittest.TestCase):
    """Two properties that held exactly across the published campaign.

    Both were checked against all 304 clusters before being asserted here:
    zero violations each.  They are safe to pin, and a re-run that breaks
    either one is doing something structurally different from the published
    method rather than merely landing on a different random subsample.
    """

    @classmethod
    def setUpClass(cls):
        cls.clusters = load_reference()["clusters"]

    def test_iteration_minima_are_non_increasing(self):
        """Each iteration grows the subspace, so its minimum cannot rise."""
        for c in self.clusters:
            mins = [s["min_energy_ha"] for s in c["iterations_summary"]]
            with self.subTest(conformer=c["conformer"], cluster=c["cluster"]):
                for i in range(1, len(mins)):
                    self.assertLessEqual(
                        mins[i], mins[i - 1] + 1e-12,
                        "iteration %d rose above iteration %d"
                        % (i + 1, i))

    def test_subspace_dimensions_are_perfect_squares(self):
        """dim = n_alpha_strs * n_beta_strs, and these are closed-shell."""
        for c in self.clusters:
            with self.subTest(conformer=c["conformer"], cluster=c["cluster"]):
                for dim in c["final_iteration"]["subspace_dims"]:
                    root = math.isqrt(dim)
                    self.assertEqual(root * root, dim,
                                     "%d is not a perfect square" % dim)

    def test_recorded_delta_matches_its_parts(self):
        """`ext_sqd_minus_loop_min_ha` is derived, so check it is consistent."""
        for c in self.clusters:
            delta = c["ext_sqd_minus_loop_min_ha"]
            if delta is None:
                continue
            with self.subTest(conformer=c["conformer"], cluster=c["cluster"]):
                self.assertAlmostEqual(
                    delta,
                    c["ext_sqd"]["total_energy_ha"] - c["loop_min_energy_ha"],
                    places=10)

    def test_closed_shell_assumption_holds(self):
        """The published config stored one electron count, not two."""
        for c in self.clusters:
            with self.subTest(conformer=c["conformer"], cluster=c["cluster"]):
                na, nb = c["settings"]["nelec"]
                self.assertEqual(na, nb)
                self.assertEqual(na, c["settings"]["nela"])
                self.assertLessEqual(na, c["settings"]["norb"])


@unittest.skipUnless(os.path.isfile(REFERENCE), "sqd_reference.json missing")
class TestConfigSchemaStillExpressesPublishedRuns(unittest.TestCase):
    """Our own drift guard: can today's config still describe those runs?

    This is the test that fires on *our* refactors rather than upstream's.
    The plan proposes removing the legacy `carryover_threshold` argument; if
    that lands while the published campaign still depends on it, this fails
    and the reference says what value was used.
    """

    @classmethod
    def setUpClass(cls):
        cls.clusters = load_reference()["clusters"]
        # Read the solver's source rather than importing it: importing pulls
        # in NumPy and the SQD stack, and all we need is which keys it reads.
        # Locate it through the package so this works for an installed wheel
        # as well as a checkout.
        try:
            import ewf_geom_opt
            pkg_dir = os.path.dirname(os.path.abspath(ewf_geom_opt.__file__))
        except ImportError:
            pkg_dir = os.path.join(REPO, "Source")
        path = os.path.join(pkg_dir, "sqd_solver.py")
        if not os.path.isfile(path):
            raise unittest.SkipTest("sqd_solver.py not found at %s" % path)
        with open(path) as fh:
            src = fh.read()
        cls.known_keys = set(re.findall(r'sqd_cfg\.get\(\s*"([a-z_]+)"', src))
        cls.known_keys |= set(re.findall(r'sqd_cfg\[\s*"([a-z_]+)"\s*\]', src))

    def test_solver_reads_some_config(self):
        # Guards the regex itself: if sqd_cfg access is ever rewritten, the
        # two tests below would pass vacuously on an empty set.
        self.assertGreater(len(self.known_keys), 5,
                           "found almost no sqd_cfg keys -- the source "
                           "pattern this test scrapes has changed")

    def test_every_published_knob_is_still_expressible(self):
        for published, current in sorted(PUBLISHED_TO_CURRENT.items()):
            with self.subTest(published=published, current=current):
                self.assertIn(
                    current, self.known_keys,
                    "the published runs set '%s'; today's solver no longer "
                    "reads '%s'. Either restore it or record in "
                    "tests/fixtures/README.md why the published campaign is "
                    "no longer reproducible." % (published, current))

    def test_reference_carries_every_mapped_knob(self):
        for c in self.clusters:
            with self.subTest(conformer=c["conformer"], cluster=c["cluster"]):
                for published in PUBLISHED_TO_CURRENT:
                    self.assertIn(published, c["settings"])
                    self.assertIsNotNone(c["settings"][published])

    def test_a_seed_knob_exists_for_future_runs(self):
        """What makes the *next* reference reproducible, unlike this one."""
        self.assertIn("seed", self.known_keys,
                      "sqd.seed is what lets a seeded golden snapshot be "
                      "recorded; without it the published campaign's "
                      "irreproducibility repeats itself")


GOLDEN = os.path.join(HERE, "fixtures", "sqd_golden.json")


def _upstream_available():
    try:
        import qiskit_addon_sqd  # noqa: F401
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(os.path.isfile(GOLDEN), "sqd_golden.json missing")
class TestGoldenSnapshotMetadata(unittest.TestCase):
    """Checks on the snapshot that need neither qiskit nor the archive."""

    @classmethod
    def setUpClass(cls):
        with open(GOLDEN) as fh:
            cls.doc = json.load(fh)

    def test_schema_and_seed(self):
        self.assertEqual(self.doc["schema"], 1)
        # The seed is the whole basis of the snapshot: if it is ever changed,
        # every hash below changes with it and the comparison is meaningless.
        self.assertIsInstance(self.doc["seed"], int)

    def test_records_the_pinned_version(self):
        """A snapshot that does not say what produced it cannot be acted on."""
        pinned = self.doc["versions"]["qiskit-addon-sqd"]
        self.assertIsNotNone(pinned)
        self.assertEqual(pinned, "0.14.1",
                         "the golden snapshot was taken against %s but "
                         "pyproject.toml pins 0.14.1 -- regenerate it" % pinned)

    def test_records_the_numpy_bit_generator(self):
        """NumPy's default generator is part of the contract.

        The determinant selection depends on NumPy's stream, not only on
        upstream's code, so a change of default bit generator would move these
        hashes without qiskit-addon-sqd changing at all.
        """
        self.assertEqual(self.doc["numpy_bit_generator"], "PCG64")

    def test_every_batch_has_both_spin_sectors(self):
        for c in self.doc["clusters"]:
            for stage, batches in sorted(c["stages"].items()):
                self.assertEqual(len(batches), self.doc["num_batches"])
                for i, b in enumerate(batches):
                    with self.subTest(cluster=c["cluster"], stage=stage,
                                      batch=i):
                        self.assertGreater(b["n_strs_a"], 0)
                        self.assertGreater(b["n_strs_b"], 0)
                        self.assertEqual(len(b["sha256_a"]), 64)
                        self.assertEqual(len(b["sha256_b"]), 64)

    def test_both_paths_of_the_selector_are_covered(self):
        """iter1 and recovery are different code paths and both must be in."""
        for c in self.doc["clusters"]:
            with self.subTest(cluster=c["cluster"]):
                self.assertEqual(sorted(c["stages"]), ["iter1", "recovery"])


@unittest.skipUnless(os.path.isfile(GOLDEN), "sqd_golden.json missing")
@unittest.skipUnless(ARCHIVE_PRESENT,
                     "archived campaign not checked out; the golden snapshot "
                     "replays its count dictionaries")
@unittest.skipUnless(_upstream_available(),
                     "qiskit-addon-sqd not installed -- this is the test that "
                     "guards the pin, so install it to run it")
class TestGoldenSnapshotMatches(unittest.TestCase):
    """Re-run the sampling boundary and compare to the stored snapshot.

    This is the test that makes a version bump checkable: it exercises
    `postselect_by_hamming_right_and_left`, `recover_configurations`,
    `subsample` and `bitstring_matrix_to_integers` through our own
    `_select_ci_strings`, with a fixed seed and real published samples.  A
    failure means upstream changed which determinants we select -- which is
    exactly the silent breakage the plan's "pin vs track" question is about.

    It takes tens of seconds: the published count dictionaries hold ~860k
    unique bitstrings each.
    """

    def test_sampling_boundary_unchanged(self):
        sys.path.insert(0, os.path.join(HERE, "fixtures"))
        try:
            import make_sqd_golden as gen
        finally:
            sys.path.pop(0)
        with open(GOLDEN) as fh:
            stored = json.load(fh)
        fresh = gen.build(stored["seed"])
        problems = gen.compare(stored, fresh)
        self.assertEqual(
            problems, [],
            "the upstream sampling boundary moved.\n"
            "stored against qiskit-addon-sqd %s, installed %s.\n%s"
            % (stored["versions"].get("qiskit-addon-sqd"),
               fresh["versions"].get("qiskit-addon-sqd"),
               "\n".join("  " + p for p in problems)))


class TestRerun(unittest.TestCase):
    """Placeholder for the seeded numerical re-run.

    Deliberately not implemented as a silent pass.  Running it needs
    `qiskit-addon-sqd`, the SBD binary, Slurm and GPUs: with
    `samples_per_batch=3000` the published subspaces are 36-48 million
    dimensional, so nothing here diagonalises locally.  See
    fixtures/README.md for the recommended shape -- two or three of the
    smallest clusters, a fixed `sqd.seed`, committed as a golden snapshot.
    """

    def test_rerun(self):
        if os.environ.get("EWF_SQD_FIXTURE_RERUN") != "1":
            self.skipTest("set EWF_SQD_FIXTURE_RERUN=1 to attempt the "
                          "numerical re-run (needs qiskit-addon-sqd + SBD)")
        try:
            import qiskit_addon_sqd  # noqa: F401
        except ImportError:
            self.skipTest("qiskit-addon-sqd not installed")
        self.fail("the seeded re-run tier is not implemented yet -- see "
                  "tests/fixtures/README.md")


if __name__ == "__main__":
    unittest.main()
