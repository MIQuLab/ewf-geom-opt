"""The SBD comm-size flags must reach the GPU command line.

Regression test for the bug that killed every ``SCI_SBD`` GPU run on CCF on
2026-12-20 while the ``SQD`` GPU runs succeeded on the same node, with the same
binary and the same footprint.

``external_sci._build_sbd_command`` gated the three ``--*_comm_size`` flags on
``proc_type == 0``, on the belief -- written in its own comment -- that "the
comm_size options are ignored in GPU runs".  They are not.  Omitting them does
not mean "no split": SBD falls back to ``1/1/1``, so
``h_comm_size = nranks / 1 = nranks``, and the ``mem:separate`` GPU build
(``build_gpu_sep``) segfaults for ``h_comm_size > 1``.  Every SCI GPU job died
with signal 11 immediately after ``makeQChamDiagTerms``, surfacing as Slurm
``FAILED 139``.

``sqd_solver._build_sbd_command`` already carried the fix.  The two command
builders had silently diverged, so the tests here pin BOTH -- the point is not
just that each is right today but that they agree, which is the property whose
absence caused the outage.
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Source"))

try:
    import numpy  # noqa: F401
    import external_sci
    import sqd_solver
    HAVE_SOLVERS = True
except Exception:  # pragma: no cover
    # Broad on purpose: these modules import pyscf, and a mismatched
    # scipy/numpy pairing raises AttributeError from inside scipy.sparse
    # rather than ImportError.  Same guard as tests/test_scratch_pruning.py.
    HAVE_SOLVERS = False

# The footprint of the runs that failed: one GPU, eight support ranks, and a
# 2x2x2 split whose product equals the rank count (h_comm_size == 1).
GPU_CFG = {
    "proc_type": 1,
    "gpus_per_batch": 1,
    "cpus_per_gpu": 8,
    "sbd_omp_threads": 2,
    "sbd_adet_comm_size": 2,
    "sbd_bdet_comm_size": 2,
    "sbd_task_comm_size": 2,
    "sbd_advanced_memory": False,
    "sbd_block": 8,
    "sbd_dav_iteration": 30,
    "sbd_tolerance": "1.e-5",
    "sbd_init": 0,
    "sbd_shuffle": 0,
    "sbd_carryover_ratio": 0.5,
    "sbd_exe_path_gpu": "/x/build_gpu_sep/diag",
    "sbd_exe_path_cpu": "/x/build_cpu/diag",
    "mpi_launcher": "/x/mpirun",
    "mpi_flavor": "mpich",
}

CPU_CFG = dict(
    GPU_CFG,
    proc_type=0,
    cpus_per_batch=96,
    sbd_omp_threads=1,
)
for _k in ("gpus_per_batch", "cpus_per_gpu"):
    CPU_CFG.pop(_k, None)

COMM_FLAGS = ("--adet_comm_size", "--bdet_comm_size", "--task_comm_size")


def _sqd_cfg(base):
    """sqd_solver reads the same keys but needs its own batch-size name."""
    cfg = dict(base)
    if cfg["proc_type"] == 0:
        cfg["cpus_per_batch"] = base.get("cpus_per_batch", 96)
    return cfg


@unittest.skipUnless(HAVE_SOLVERS, "external_sci / sqd_solver / pyscf unavailable")
class TestCommSizeReachesTheGpuCommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.det = os.path.join(self.tmp, "dets.txt")
        with open(self.det, "w") as fh:
            fh.write("111000000\n110100000\n")

    def _sci(self, cfg, **kw):
        return external_sci._build_sbd_command(
            cfg, self.det, self.det, self.det, **kw)

    def test_sci_sbd_passes_comm_sizes_on_gpu(self):
        """The actual bug: these three flags were absent on GPU."""
        cmd = self._sci(GPU_CFG, rdm=0)
        for flag in COMM_FLAGS:
            self.assertIn(
                flag, cmd,
                f"{flag} missing from the SCI_SBD GPU command -- SBD will "
                f"default to 1/1/1, giving h_comm_size = 8, and build_gpu_sep "
                f"segfaults (signal 11 -> Slurm FAILED 139)")
        self.assertIn("--adet_comm_size 2", cmd)
        self.assertIn("--bdet_comm_size 2", cmd)
        self.assertIn("--task_comm_size 2", cmd)

    def test_sci_sbd_still_passes_comm_sizes_on_cpu(self):
        """The CPU path worked and must keep working."""
        cmd = self._sci(CPU_CFG, rdm=0)
        for flag in COMM_FLAGS:
            self.assertIn(flag, cmd)

    def test_both_builders_emit_the_same_comm_sizes(self):
        """The property whose absence caused the outage.

        SQD GPU succeeded where SCI GPU segfaulted, on identical hardware and
        settings, purely because the two builders disagreed about this.
        """
        for label, cfg in (("GPU", GPU_CFG), ("CPU", CPU_CFG)):
            with self.subTest(proc=label):
                sci = self._sci(cfg, rdm=0)
                sqd = sqd_solver._build_sbd_command(
                    _sqd_cfg(cfg), self.det, self.det, self.det,
                    with_rdm=False)
                for flag, want in zip(COMM_FLAGS, ("2", "2", "2")):
                    self.assertIn(f"{flag} {want}", sci)
                    self.assertIn(f"{flag} {want}", sqd)


@unittest.skipUnless(HAVE_SOLVERS, "external_sci / sqd_solver / pyscf unavailable")
class TestInvalidSplitsAreRefusedNotSegfaulted(unittest.TestCase):
    """A bad split must fail in Python, before a job is ever queued."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.det = os.path.join(self.tmp, "dets.txt")
        with open(self.det, "w") as fh:
            fh.write("111000000\n")

    def _sci(self, cfg):
        return external_sci._build_sbd_command(
            cfg, self.det, self.det, self.det, rdm=0)

    def test_product_that_does_not_divide_nranks_is_refused(self):
        """EWF-FCI_SCI shipped 4/4/4 = 64 against 8 ranks and segfaulted."""
        cfg = dict(GPU_CFG, sbd_adet_comm_size=4, sbd_bdet_comm_size=4,
                   sbd_task_comm_size=4)
        with self.assertRaises(ValueError) as ctx:
            self._sci(cfg)
        self.assertIn("64", str(ctx.exception))
        self.assertIn("8", str(ctx.exception))

    def test_gpu_product_must_equal_nranks(self):
        """Dividing is not enough on GPU: h_comm_size must be exactly 1."""
        cfg = dict(GPU_CFG, sbd_task_comm_size=1)   # 2*2*1 = 4, divides 8
        with self.assertRaises(ValueError) as ctx:
            self._sci(cfg)
        msg = str(ctx.exception)
        self.assertIn("EQUAL", msg)
        self.assertIn("mem:separate", msg)

    def test_cpu_only_needs_a_divisor(self):
        """The looser rule on CPU is deliberate, not an oversight."""
        cfg = dict(CPU_CFG, sbd_task_comm_size=1)   # 2*2*1 = 4, divides 96
        cmd = self._sci(cfg)                        # must NOT raise
        self.assertIn("--task_comm_size 1", cmd)

    def test_a_partially_specified_split_is_refused_on_gpu(self):
        """Defaulting the absent factors to 1 would silently shrink the
        product -- adet alone gives 2 where 8 ranks need 8."""
        cfg = {k: v for k, v in GPU_CFG.items()
               if k not in ("sbd_bdet_comm_size", "sbd_task_comm_size")}
        with self.assertRaises(ValueError):
            self._sci(cfg)


if __name__ == "__main__":
    unittest.main()
