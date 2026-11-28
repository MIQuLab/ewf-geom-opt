"""Smoke tests for the installed package.

These cover what *packaging* owns -- that the distribution contains what it
should, that the console scripts resolve, and that the two-layout import bridge
behaves as documented -- and nothing about the physics.  Running an actual
calculation needs PySCF and Vayesta and belongs to a campaign, not to CI.

The suite deliberately depends on **nothing but the standard library plus NumPy
and PyYAML**, which is exactly what the five console-script targets need.  That
keeps it runnable in seconds without PySCF or Vayesta, so a packaging
regression is caught by a cheap job rather than by a user three weeks later.

Run from a checkout with the package installed::

    pip install -e .
    python -m unittest discover -s tests -v

Every check here was verified by hand when the packaging landed; this file is
what keeps those checks from rotting.
"""

import importlib
import importlib.metadata
import os
import sys
import unittest

DIST = "ewf-geom-opt"

#: The ``[project.scripts]`` table, duplicated so a silent entry-point
#: rename or deletion fails loudly here instead of at a user's shell prompt.
EXPECTED_SCRIPTS = {
    "ewf-geom-opt": "ewf_geom_opt._cli:main",
    "ewf-setup": "ewf_geom_opt.calculation_setup:main",
    "ewf-hpc-setup": "ewf_geom_opt.utilities.hpc_settings_setup:main",
    "ewf-bulk-setup": "ewf_geom_opt.utilities.bulk_calculations_setup:main",
    "ewf-jobs-check": "ewf_geom_opt.utilities.slurm_jobs_check:main",
}

#: Source modules importable with only the standard library, NumPy, SciPy and
#: PyYAML -- i.e. without PySCF, Vayesta or the SQD stack.
LIGHT_SOURCE_MODULES = [
    "_cli",
    "calculation_setup",
    "hpc_settings",
    "resource_probe",
    "sbd_wrapper",
    "sqd_quantum_sampling",
    "sqd_solver",
]

#: Source modules needing an optional dependency, mapped to the module that
#: has to be importable first.  Imported when it is present, skipped when not,
#: so this suite stays runnable without the heavy scientific stack.
GATED_SOURCE_MODULES = {
    "cluster_ccsd": "pyscf",
    "embedding_lagrangian": "pyscf",
    "external_sci": "pyscf",
    "fcidump_input": "pyscf",
    "isolated_casci_gradient": "pyscf",
    # zigzag_layout builds the LUCJ heavy-hex layout, so it needs the `sqd`
    # extra rather than the core dependencies.
    "zigzag_layout": "rustworkx",
}

UTILITIES_MODULES = [
    "bulk_calculations_setup",
    "circuit_data_analysis",
    "fragment_size_evolution",
    "fragmentation_effect_analysis",
    "geom_compare",
    "hpc_settings_setup",
    "quantum_sampling_effect_analysis",
    "slurm_jobs_check",
]


def _repo_root():
    """The checkout this test file lives in, or None when run from elsewhere."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return root if os.path.isfile(os.path.join(root, "pyproject.toml")) else None


class TestInstalled(unittest.TestCase):
    """The package is installed and importable under its package name."""

    def test_package_imports(self):
        pkg = importlib.import_module("ewf_geom_opt")
        self.assertTrue(hasattr(pkg, "__version__"))

    def test_distribution_metadata_present(self):
        # Raises PackageNotFoundError if the project was never pip-installed,
        # which is the single most likely reason for this whole file to fail.
        dist = importlib.metadata.distribution(DIST)
        self.assertEqual(dist.metadata["Name"].lower(), DIST)

    def test_version_agrees_with_metadata(self):
        pkg = importlib.import_module("ewf_geom_opt")
        self.assertEqual(pkg.__version__, importlib.metadata.version(DIST),
                         "Source/__init__.py __version__ has drifted from the "
                         "version pyproject.toml declares")


class TestImportBridge(unittest.TestCase):
    """The contract of Source/__init__.py: it makes bare names resolvable.

    Everything in Source/ imports its siblings by bare name, because a run
    folder of loose files is not a package.  The bridge is what makes those
    same imports work when the code is imported as a package instead.
    """

    def test_package_dir_is_on_syspath(self):
        pkg = importlib.import_module("ewf_geom_opt")
        here = os.path.dirname(os.path.abspath(pkg.__file__))
        self.assertIn(here, sys.path,
                      "the bridge in Source/__init__.py no longer puts the "
                      "package directory on sys.path, so bare-name imports "
                      "between the modules will fail")

    def test_driver_path_exists(self):
        pkg = importlib.import_module("ewf_geom_opt")
        path = pkg.driver_path()
        self.assertTrue(os.path.isfile(path), path)
        self.assertEqual(os.path.basename(path), "EWF-CI_Geom_Opt_HPC.py")

    def test_driver_cannot_be_an_entry_point_target(self):
        """The reason Source/_cli.py exists at all.

        Note what the obstacle actually is.  ``importlib.import_module`` will
        happily import a hyphenated filename, so the driver *is* reachable by
        that route -- what it cannot be is an entry-point target, because the
        ``module:attr`` grammar in packaging metadata matches ``\\w`` only and a
        hyphen is not a word character.  Hence the runpy bridge.
        """
        ep = importlib.metadata.EntryPoint(
            name="x", value="ewf_geom_opt.EWF-CI_Geom_Opt_HPC:main",
            group="console_scripts")
        # Which exception is raised is a CPython implementation detail -- 3.14
        # trips a bare `assert` inside importlib.metadata -- so accept either
        # rather than pinning the suite to one Python version.
        with self.assertRaises((AssertionError, ValueError)):
            _ = ep.module
        # The declared target is the bridge, not the driver.
        self.assertEqual(EXPECTED_SCRIPTS["ewf-geom-opt"],
                         "ewf_geom_opt._cli:main")


class TestConsoleScripts(unittest.TestCase):
    """All five console scripts are registered and their targets import."""

    def setUp(self):
        eps = importlib.metadata.distribution(DIST).entry_points
        self.scripts = {ep.name: ep for ep in eps
                        if ep.group == "console_scripts"}

    def test_all_registered(self):
        self.assertEqual(set(self.scripts), set(EXPECTED_SCRIPTS))

    def test_targets_are_as_declared(self):
        for name, target in EXPECTED_SCRIPTS.items():
            with self.subTest(script=name):
                self.assertEqual(self.scripts[name].value, target)

    def test_targets_resolve_to_callables(self):
        # ep.load() imports the module and getattrs the function, so this is
        # the same work the shell wrapper does -- a broken target fails here
        # rather than the first time somebody types the command.
        for name in EXPECTED_SCRIPTS:
            with self.subTest(script=name):
                self.assertTrue(callable(self.scripts[name].load()))


class TestPackagedModules(unittest.TestCase):
    """Both mapped directories shipped, and their modules import."""

    def test_light_source_modules_import(self):
        for mod in LIGHT_SOURCE_MODULES:
            with self.subTest(module=mod):
                importlib.import_module("ewf_geom_opt.%s" % mod)

    def test_gated_source_modules_import_when_their_dependency_is_present(self):
        for mod, requires in GATED_SOURCE_MODULES.items():
            with self.subTest(module=mod, requires=requires):
                try:
                    importlib.import_module(requires)
                except ImportError:
                    self.skipTest("%s not installed" % requires)
                importlib.import_module("ewf_geom_opt.%s" % mod)

    def test_utilities_subpackage_imports(self):
        for mod in UTILITIES_MODULES:
            with self.subTest(module=mod):
                importlib.import_module("ewf_geom_opt.utilities.%s" % mod)

    def test_every_source_file_on_disk_was_installed(self):
        """Nothing in Source/ or Utilities/ is missing from the install.

        Guards the failure mode that is invisible from a checkout: a module
        that exists in git but never reaches site-packages, so the code works
        for us and breaks for anybody who pip-installs it.
        """
        root = _repo_root()
        if root is None:
            self.skipTest("not running from a checkout")
        for pkg_name, src_dir in (("ewf_geom_opt", "Source"),
                                  ("ewf_geom_opt.utilities", "Utilities")):
            pkg = importlib.import_module(pkg_name)
            installed = os.path.dirname(os.path.abspath(pkg.__file__))
            on_disk = os.path.join(root, src_dir)
            for fname in sorted(os.listdir(on_disk)):
                if not fname.endswith(".py"):
                    continue
                with self.subTest(package=pkg_name, file=fname):
                    self.assertTrue(
                        os.path.isfile(os.path.join(installed, fname)),
                        "%s/%s is in the repository but not in the install"
                        % (src_dir, fname))

    def test_driver_was_installed(self):
        # The driver is not a .py module import, so it is the file most likely
        # to be dropped by a packaging change without anything else noticing.
        pkg = importlib.import_module("ewf_geom_opt")
        installed = os.path.dirname(os.path.abspath(pkg.__file__))
        self.assertTrue(os.path.isfile(
            os.path.join(installed, "EWF-CI_Geom_Opt_HPC.py")))


if __name__ == "__main__":
    unittest.main()
