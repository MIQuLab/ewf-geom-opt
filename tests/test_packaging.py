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
import importlib.util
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

def _module_present(name):
    """True when `name` can be imported, without importing it.

    `find_spec` only locates the module, which matters here: importing
    Vayesta runs its argparse, which is the very behaviour some of these
    tests exist to pin down.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


#: What the driver imports at module scope.  Tests that run the driver as a
#: subprocess cannot work without these, and -- more to the point -- they
#: cannot *mean* anything without them: the hijack they guard against is
#: Vayesta's import-time parser, so with no Vayesta installed a passing test
#: would only be saying that nothing happened.  Skipped, not failed.
#:
#: This is what made CI's `smoke` job red: it installs numpy, scipy and
#: pyyaml only, deliberately, to prove the package imports in a light
#: environment -- and then these three tests asked it for a full one.
DRIVER_IMPORT_DEPS = ("vayesta", "h5py")
_MISSING_DRIVER_DEPS = [m for m in DRIVER_IMPORT_DEPS if not _module_present(m)]

#: Source modules importable with only the standard library, NumPy, SciPy and
#: PyYAML -- i.e. without PySCF, Vayesta or the SQD stack.
LIGHT_SOURCE_MODULES = [
    "_cli",
    "calculation_setup",
    "hpc_settings",
    "resource_probe",
    "sbd_wrapper",
    "scheduler",
    "scratch_pruning",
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
        # Which exception is raised is a CPython implementation detail, and it
        # differs across the versions this package supports: 3.14 trips a bare
        # `assert` inside importlib.metadata, while 3.10 and 3.12 let the
        # failed regex match through and raise AttributeError on
        # `None.group`.  What matters is that `ep.module` does not quietly
        # succeed -- that is the fact _cli.py exists for -- so assert the
        # refusal, not the spelling of it.
        with self.assertRaises((AssertionError, ValueError, AttributeError)):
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


class TestGeneratedSubmitScriptInvokesTheInstalledDriver(unittest.TestCase):
    """`hpc_settings_setup.submit_script` must not tell a pip user to copy
    source files they do not have.

    It only ever emitted `python EWF-CI_Geom_Opt_HPC.py`, which requires
    `cp Source/*.py` into the run folder.  The shipped examples now run from
    an installed package, so a regenerated script that went back to the
    flat-file form would silently undo them.
    """

    #: Enough of a site definition for submit_script; mirrors
    #: Examples/HPC_Settings/CCF_HPC_settings.yaml in shape.
    SITE = {
        "name": "TEST",
        "python_executable": "python",
        "sbd": {"exe_cpu": "/x/diag", "mpi_launcher_cpu": "/x/mpirun",
                "mpi_launcher_gpu": "/x/mpirun"},
        "scheduler": {
            "use_account": False, "account": "",
            "use_time": False,
            "time": {"main": "1:00:00", "dump": "1:00:00", "fci": "1:00:00",
                     "parent": "1:00:00", "sbd": "1:00:00"},
            "use_partition": True,
            "partition": {"dump": "defq", "fci": "defq", "parent": "defq",
                          "gpu": "gpu"},
        },
        "env": {"cpu": {"modules": [], "paths": []},
                "gpu": {"modules": [], "paths": []}},
        "gpu": {"types": {"default": {"exe": "/x/diag",
                                      "gpus_per_node_type": "",
                                      "cpus_per_gpu": 8}}},
    }

    def _script(self, **overrides):
        mod = importlib.import_module(
            "ewf_geom_opt.utilities.hpc_settings_setup")
        site = dict(self.SITE)
        site.update(overrides)
        return mod.submit_script(site, overrides.pop("_mode", "gpu"))

    def test_console_script_is_the_active_invocation(self):
        for mode in ("cpu", "gpu", "gpu_hf"):
            text = self._script(_mode=mode)
            active = [ln for ln in text.splitlines()
                      if ln.strip() and not ln.lstrip().startswith("#")]
            self.assertTrue(
                any("ewf-geom-opt --config config.yaml" in ln
                    for ln in active),
                "mode %s does not invoke the console script:\n%s"
                % (mode, text))
            self.assertFalse(
                any("python" in ln and "EWF-CI_Geom_Opt_HPC.py" in ln
                    for ln in active),
                "mode %s still runs the flat-file driver as its ACTIVE "
                "command:\n%s" % (mode, text))

    def test_flat_file_form_is_kept_as_a_comment(self):
        # Flat-file mode is still supported and every archived campaign used
        # it, so it should remain a one-line switch rather than be deleted.
        text = self._script()
        self.assertTrue(
            any(ln.lstrip().startswith("#")
                and "EWF-CI_Geom_Opt_HPC.py" in ln
                for ln in text.splitlines()),
            "the flat-file alternative was dropped entirely:\n%s" % text)

    def test_absolute_interpreter_is_honoured(self):
        # A console script is installed into the same bin/ as its interpreter,
        # so an absolute python_executable pins the driver with no activation
        # and no PATH dependency.  Discarding it would be a regression for
        # every site that configured one.
        text = self._script(
            python_executable="/opt/envs/ewf-pkg/bin/python")
        self.assertIn("/opt/envs/ewf-pkg/bin/ewf-geom-opt --config", text)

    def test_relative_interpreter_falls_back_and_says_so(self):
        text = self._script(python_executable="python")
        active = [ln for ln in text.splitlines()
                  if ln.strip() and not ln.lstrip().startswith("#")]
        self.assertTrue(any(ln.startswith("ewf-geom-opt --config")
                            for ln in active), text)
        self.assertIn("must already be active", text)

    def test_unbuffered_output_is_requested(self):
        # A console script takes no -u, which the old `python -u` form
        # relied on; without this a killed job loses the tail of its log.
        self.assertIn("export PYTHONUNBUFFERED=1", self._script())

    def test_parent_cpus_per_task_is_cleared(self):
        self.assertIn("unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK",
                      self._script())


@unittest.skipIf(_MISSING_DRIVER_DEPS,
                 "not installed: %s -- the driver imports these at module "
                 "scope, so here there is no import-time parser to hijack "
                 "and the test would pass without testing anything"
                 % ", ".join(_MISSING_DRIVER_DEPS))
class TestDriverCliIsNotHijacked(unittest.TestCase):
    """`--help` documents THIS program, not Vayesta.

    Vayesta runs its own argparse at import time, to pick up
    `-o/--log/--log-level/-q/-v/--mpi` and configure its logging.  It uses
    parse_known_args, so the driver's flags normally pass straight through --
    but `--help` is handled inside argparse, which printed Vayesta's usage
    and called sys.exit() before the driver's parser was ever built.  Anyone
    running `ewf-geom-opt --help` was shown a different program's options,
    with no mention of `--config`.

    Run as a subprocess because the defect is in import-time behaviour and
    `sys.exit` during an import cannot be observed after the fact in-process.
    """

    def _run_help(self, argv):
        import subprocess
        return subprocess.run(argv, capture_output=True, text=True,
                              timeout=600)

    def _assert_is_the_drivers_help(self, proc, how):
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0,
                         "%s --help exited %d\n%s"
                         % (how, proc.returncode, out[-2000:]))
        self.assertIn("--config", out,
                      "%s --help does not mention --config, so it is not "
                      "the driver's own parser\n%s" % (how, out[-2000:]))
        # Flags that belong to Vayesta's parser and not to ours.  Their
        # presence is the signature of the hijack.
        for foreign in ("--errlog", "--no-mpi"):
            self.assertNotIn(
                foreign, out,
                "%s --help shows %s, which is Vayesta's flag -- its parser "
                "is still intercepting the command line\n%s"
                % (how, foreign, out[-2000:]))

    def test_console_script_help(self):
        import shutil as _shutil
        # Look beside the running interpreter before falling back to PATH:
        # the suite is often launched by absolute path (…/envs/ewf/bin/python)
        # without that env's bin on PATH, and skipping then would leave the
        # console script's own CLI untested on exactly the machines that have
        # it installed.
        exe = os.path.join(os.path.dirname(sys.executable), "ewf-geom-opt")
        if not os.path.isfile(exe):
            exe = _shutil.which("ewf-geom-opt")
        if exe is None:
            self.skipTest("ewf-geom-opt console script not found")
        self._assert_is_the_drivers_help(
            self._run_help([exe, "--help"]), "ewf-geom-opt")

    def test_flat_file_help(self):
        pkg = importlib.import_module("ewf_geom_opt")
        driver = pkg.driver_path()
        self._assert_is_the_drivers_help(
            self._run_help([sys.executable, driver, "--help"]),
            "python EWF-CI_Geom_Opt_HPC.py")

    def test_importing_the_driver_leaves_argv_alone(self):
        """The argv guard must restore what it hid.

        If the import left `sys.argv` truncated, every downstream parser --
        the driver's own included -- would silently see no arguments.
        """
        import subprocess
        pkg = importlib.import_module("ewf_geom_opt")
        code = (
            "import sys, runpy, json\n"
            # Import the package first, exactly as the console script does:
            # it is what puts Source/ on sys.path so the driver's bare-name
            # sibling imports resolve.
            "import ewf_geom_opt\n"
            "sys.argv = ['drv', '--config', 'x.yaml', '--mode', 'driver']\n"
            "before = list(sys.argv)\n"
            # Import the driver's module body without running main(): run_path
            # with a non-__main__ name leaves the `if __name__` guard shut.
            "runpy.run_path(%r, run_name='not_main')\n"
            "print(json.dumps({'before': before, 'after': list(sys.argv)}))\n"
            % pkg.driver_path()
        )
        proc = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0,
                         "importing the driver failed\n%s"
                         % (proc.stdout + proc.stderr)[-2000:])
        import json as _json
        payload = _json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["after"], payload["before"],
                         "the driver's import changed sys.argv and did not "
                         "put it back")


if __name__ == "__main__":
    unittest.main()
