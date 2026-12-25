"""Shared scratch-pruning primitives for the SBD-backed solvers.

Three solver paths drop SBD scratch on a parallel filesystem and none of them
reads most of it back:

* ``sqd_solver``   -- ``iter_<cycle>/batch_<j>/`` (legacy engine) and
  ``upstream_call_<NNNN>/batch_<j>/`` (upstream engine);
* ``external_sci`` -- ``iter_<NNN>/`` per SCI cycle plus ``rdm/`` (``SCI_SBD``),
  and a single flat work directory (``FCI_SBD``).

The *policy* differs between them, because what a restart needs differs, but
the vocabulary does not: the same knob name, the same three levels, and the
same list of files that are never read back. That list lived in
``sqd_solver`` and was therefore unavailable to ``external_sci``, which is why
``prune_scratch`` did nothing at all on the ``SCI_SBD`` path. Keeping it here
means the two cannot drift apart, and neither module has to import the other
(``external_sci`` importing ``sqd_solver`` would pull qiskit's whole
dependency chain into a run that has no quantum sampling in it).

**Two tiers, throughout.**

*Tier 1* is the regenerated inputs and the SBD outputs no code path ever
opens. Deleting them cannot affect any result, so every level above ``none``
does it. Measured, it is also nearly worthless: a batch or cycle directory is
~7.1 MB of ``matrixformwf.txt`` against ~20 KB of Tier-1 files, so Tier 1
recovers about **0.25%**.

*Tier 2* is the wavefunctions, which is where the disk actually goes. It is
only safe once nothing can need them again, and *when* that is depends on the
path -- so each caller owns its own Tier-2 decision and this module
deliberately provides no helper for it.
"""

import os


# Regenerated inputs and SBD outputs nothing in this project reads back.
#
# `AlphaDets.txt` / `BetaDets.txt` are ours, written from determinant strings
# the caller still holds in memory.  `sbd_job.sh` is regenerated on every
# submit (including each bad-node retry).  The rest are SBD outputs no code
# path opens: the energy is parsed from `sbd_solver_logfile.log`, the
# occupancies the workflow uses come from the wavefunction, and carryover is
# done in Python (SBD's own carryover is left disabled on purpose, since it
# would grow a space the caller selected).
PRUNE_SAFE_FILES = (
    "AlphaDets.txt", "BetaDets.txt",
    "sbd_job.sh",
    "davidson_energy.txt", "occ_a.txt", "occ_b.txt",
    "carryover.bin",
)

# Never pruned at any level, so a finished run can always be diagnosed:
# what SBD said, whether the job succeeded, what Slurm said, and the reduced
# resource measurement.  Listed for the documentation and the tests, which
# assert the pruners leave every one of these alone.
KEEP_ALWAYS = (
    "sbd_solver_logfile.log",
    "sbd_job.status",
    "slurm.out", "slurm.err",
    "slurm_job_id.txt",
    "resource_peak.json",
)

PRUNE_LEVELS = ("none", "safe", "aggressive")

# SBD's wavefunction dump: matrixformwf.txt, or matrixformwf.bin with
# `sbd_wf_format: bin` (the amplitudes alone; `sbd_wrapper.read_matrix_form_wf`
# rebuilds their string order from the det files).  So while a directory keeps
# a .bin, Tier 1 keeps its `AlphaDets.txt` / `BetaDets.txt`; they go with it.
# Without a .bin (the default text dump) nothing changes.
WF_DUMPS = ("matrixformwf.txt", "matrixformwf.bin")
WF_BIN_NEEDS = ("AlphaDets.txt", "BetaDets.txt")


def resolve_prune_level(cfg, key="prune_scratch"):
    """Validated pruning level from a solver's config block.

    Separated out so every path reads the knob the same way, and so the
    normalisation is unit-testable without touching Slurm or SBD. An
    unrecognised value degrades to ``none``: pruning is a disk optimisation,
    so a typo must never be able to delete *more* than was asked for.

    ``cfg`` may be ``None`` -- an absent solver block means no pruning rather
    than an AttributeError at the end of a solve that already succeeded.
    """
    if not cfg:
        return "none"
    level = str(cfg.get(key, "none")).strip().lower()
    return level if level in PRUNE_LEVELS else "none"


def try_remove(path):
    """Delete ``path``, returning 1 if it went and 0 if it was not there.

    Never raises. Pruning runs *after* a solve has produced its answer, so a
    permission problem or a filesystem hiccup must not turn a finished
    calculation into a failed one.
    """
    try:
        os.remove(path)
        return 1
    except OSError:
        return 0


def prune_tier1(workdir):
    """Remove every :data:`PRUNE_SAFE_FILES` entry from one directory.

    Returns the number of files removed. A missing directory yields 0.  The
    det files are kept while the directory holds a ``matrixformwf.bin``
    (:data:`WF_BIN_NEEDS`).
    """
    if not os.path.isdir(workdir):
        return 0
    keep = (WF_BIN_NEEDS
            if os.path.isfile(os.path.join(workdir, WF_DUMPS[1])) else ())
    return sum(try_remove(os.path.join(workdir, fn))
               for fn in PRUNE_SAFE_FILES if fn not in keep)


def prune_wf_dump(workdir):
    """Tier 2 for one directory: remove its wavefunction dump, either format.

    A ``.bin`` takes the det files kept for it along (:func:`prune_tier1`);
    a text dump goes alone, as it always has.  Returns the number of files
    removed.
    """
    had_bin = os.path.isfile(os.path.join(workdir, WF_DUMPS[1]))
    removed = sum(try_remove(os.path.join(workdir, fn)) for fn in WF_DUMPS)
    if had_bin:
        removed += sum(try_remove(os.path.join(workdir, fn))
                       for fn in WF_BIN_NEEDS)
    return removed
