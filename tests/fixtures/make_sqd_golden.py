#!/usr/bin/env python3
"""Record a seeded golden snapshot of the upstream sampling boundary.

This is the *regression* half of the fixture (the statistical half lives in
``sqd_reference.json``).  It answers one question: **did a change in
`qiskit-addon-sqd` change which determinants our SQD route selects?**

Why this can run on a laptop at all
-----------------------------------
The expensive part of SQD is diagonalising the selected subspace, which needs
SBD and GPUs.  But the part *upstream owns* is the selection -- post-selection
by Hamming weight, configuration recovery, and subsampling -- and that is pure
NumPy.  So the boundary where an upstream bump can silently change our results
is fully reproducible here, with no eigensolver, provided the RNG is seeded.

The snapshot therefore calls ``sqd_solver._select_ci_strings`` itself rather
than re-implementing the sequence: what gets pinned is *our usage* of upstream,
including the carryover, spin-symmetrisation and ``max_dim`` truncation we wrap
around it.

Two stages, because the function has two paths
----------------------------------------------
``iter1``
    ``current_occupancies is None`` -- the first iteration's path:
    ``postselect_by_hamming_right_and_left`` then ``subsample``.
``recovery``
    Every later iteration: ``recover_configurations`` then ``subsample``.
    That path needs average orbital occupancies, which in a real run come from
    the previous iteration's eigenvector and therefore from SBD.  Here they are
    derived **deterministically** from the post-selected samples themselves
    (probability-weighted mean occupancy per orbital).  They are not the
    physical occupancies of any particular run, and they do not need to be: the
    job is to pin upstream's recovery behaviour against a fixed input, and a
    fixed synthetic input does that exactly as well as a fixed physical one.

Usage::

    python tests/fixtures/make_sqd_golden.py            # regenerate
    python tests/fixtures/make_sqd_golden.py --check    # verify, write nothing

``--check`` is what the test uses.
"""

import argparse
import datetime
import hashlib
import json
import lzma
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DEFAULT_OUT = os.path.join(HERE, "sqd_golden.json")

#: Deliberately small and deliberately fixed.  norb=15 is the smallest cluster
#: in the campaign and its count dictionary is the smallest at 4.0 MB, so the
#: snapshot is cheap to regenerate.  Both clusters come from the published
#: campaign, so the inputs are real LUCJ samples rather than synthetic ones.
CLUSTERS = [
    ("Unfolded", 151),
    ("Folded", 87),
]

SEED = 20261128

#: Fixed sampling parameters.  samples_per_batch is far below the published
#: 3000 on purpose: the point is to pin upstream's behaviour, not to reproduce
#: a production subspace, and a smaller draw keeps the snapshot fast.
SAMPLES_PER_BATCH = 250
NUM_BATCHES = 3


def cluster_dir(conformer, index):
    return os.path.join(
        REPO, "Examples", "Trp-cage_Single_Point", "JCTC_2026",
        "EWF-SQD_FCI_Data", "%s_Conformer" % conformer, "SOLVR_SQD",
        "CLUST_%04d" % index, "Workflow")


def load_counts(path):
    """Read a published ``count_dict.txt.xz``.

    The published files hold a Python dict repr, which is what run-sqd.py
    parsed too: strip newlines, swap quotes, hand it to json.
    """
    with lzma.open(path, "rt") as fh:
        raw = fh.read()
    return json.loads(raw.replace("\n", "").replace("'", '"'))


def digest(arr):
    """Stable hash of an integer array, independent of dtype width."""
    import numpy as np
    return hashlib.sha256(
        np.ascontiguousarray(arr, dtype=np.int64).tobytes()).hexdigest()


def mean_occupancies(bitstrings, probs, norb):
    """Probability-weighted mean occupancy per orbital, per spin.

    Our convention, from ``_select_ci_strings``: within a row the LEFT half is
    beta and the RIGHT half is alpha, matching ``samples[:, norb:]`` for alpha
    and ``samples[:, :norb]`` for beta.
    """
    import numpy as np
    w = np.asarray(probs, dtype=float)
    w = w / w.sum()
    occ_a = (bitstrings[:, norb:].astype(float) * w[:, None]).sum(axis=0)
    occ_b = (bitstrings[:, :norb].astype(float) * w[:, None]).sum(axis=0)
    return (occ_a, occ_b)


def snapshot_cluster(conformer, index, seed):
    import numpy as np
    from qiskit_addon_sqd.counts import counts_to_arrays
    from qiskit_addon_sqd.subsampling import (
        postselect_by_hamming_right_and_left)

    # Import through the package so this works for an installed wheel too.
    from ewf_geom_opt import sqd_solver

    wf = cluster_dir(conformer, index)
    cfg_path = os.path.join(wf, "config.yaml")
    import yaml
    cfg = yaml.safe_load(open(cfg_path))
    norb = int(cfg["norb"])
    n_alpha = n_beta = int(cfg["nela"])

    counts = load_counts(os.path.join(wf, "count_dict.txt.xz"))
    raw_bitstrings, raw_probs = counts_to_arrays(counts)

    # The occupancies for the recovery stage, derived from the post-selected
    # samples so they are deterministic and need no eigensolver.
    ps_bits, ps_probs = postselect_by_hamming_right_and_left(
        raw_bitstrings, raw_probs, hamming_right=n_alpha, hamming_left=n_beta)
    occupancies = mean_occupancies(ps_bits, ps_probs, norb)

    empty = np.array([], dtype=np.int64)
    stages = {}
    for stage, occ in (("iter1", None), ("recovery", occupancies)):
        # A fresh Generator per stage: a shared one would make each stage's
        # result depend on how many draws the previous stage happened to make.
        rng = np.random.default_rng(seed)
        ci_strings = sqd_solver._select_ci_strings(
            raw_bitstrings, raw_probs, occ,
            n_alpha, n_beta,
            SAMPLES_PER_BATCH, NUM_BATCHES,
            False,                 # symmetrize_spin
            None, None,            # max_dim_a, max_dim_b
            empty, empty,          # include_a, include_b
            empty, empty,          # carryover_strings_a, carryover_strings_b
            rng, norb)
        stages[stage] = [{
            "n_strs_a": int(len(a)),
            "n_strs_b": int(len(b)),
            "sha256_a": digest(a),
            "sha256_b": digest(b),
            # A few leading values, so a mismatch is inspectable by eye and
            # not just an opaque hash difference.
            "head_a": [int(x) for x in a[:5]],
            "head_b": [int(x) for x in b[:5]],
        } for a, b in ci_strings]

    return {
        "conformer": conformer,
        "cluster": index,
        "norb": norb,
        "nelec": [n_alpha, n_beta],
        "n_unique_bitstrings": int(len(counts)),
        "n_postselected": int(len(ps_bits)),
        "occupancy_digest": digest(
            np.round(np.concatenate(occupancies) * 1e12).astype(np.int64)),
        "stages": stages,
    }


def build(seed):
    import importlib.metadata as md
    import numpy as np

    versions = {}
    for dist in ("qiskit-addon-sqd", "qiskit", "numpy", "scipy"):
        try:
            versions[dist] = md.version(dist)
        except md.PackageNotFoundError:
            versions[dist] = None

    return {
        "schema": 1,
        "generated_utc": datetime.datetime.now(
            datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_by": "tests/fixtures/make_sqd_golden.py",
        "purpose": (
            "Seeded characterisation of the qiskit-addon-sqd sampling "
            "boundary as used by Source/sqd_solver.py:_select_ci_strings.  A "
            "mismatch means upstream changed which determinants get selected."),
        "seed": seed,
        "samples_per_batch": SAMPLES_PER_BATCH,
        "num_batches": NUM_BATCHES,
        "versions": versions,
        "numpy_bit_generator": type(np.random.default_rng(0).bit_generator).__name__,
        "clusters": [snapshot_cluster(c, i, seed) for c, i in CLUSTERS],
    }


def compare(old, new):
    """Differences that matter, as a list of human-readable strings."""
    problems = []
    if old.get("seed") != new.get("seed"):
        problems.append("seed changed: %r -> %r"
                        % (old.get("seed"), new.get("seed")))
    old_by = {(c["conformer"], c["cluster"]): c for c in old["clusters"]}
    new_by = {(c["conformer"], c["cluster"]): c for c in new["clusters"]}
    if set(old_by) != set(new_by):
        problems.append("cluster set changed: %s -> %s"
                        % (sorted(old_by), sorted(new_by)))
        return problems
    for key in sorted(old_by):
        o, n = old_by[key], new_by[key]
        tag = "%s CLUST_%04d" % key
        if o["occupancy_digest"] != n["occupancy_digest"]:
            problems.append("%s: derived occupancies changed" % tag)
        for stage in sorted(o["stages"]):
            ob, nb = o["stages"][stage], n["stages"][stage]
            if len(ob) != len(nb):
                problems.append("%s/%s: batch count %d -> %d"
                                % (tag, stage, len(ob), len(nb)))
                continue
            for i, (ba, bb) in enumerate(zip(ob, nb)):
                for field in ("n_strs_a", "n_strs_b", "sha256_a", "sha256_b"):
                    if ba[field] != bb[field]:
                        problems.append(
                            "%s/%s batch %d: %s %s -> %s"
                            % (tag, stage, i, field,
                               str(ba[field])[:16], str(bb[field])[:16]))
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--output", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--check", action="store_true",
                    help="compare against the stored snapshot; write nothing")
    args = ap.parse_args()

    new = build(args.seed)

    if args.check:
        if not os.path.isfile(args.output):
            sys.exit("no stored snapshot at %s -- generate it first"
                     % args.output)
        with open(args.output) as fh:
            old = json.load(fh)
        problems = compare(old, new)
        print("stored   : qiskit-addon-sqd %s"
              % old["versions"].get("qiskit-addon-sqd"))
        print("installed: qiskit-addon-sqd %s"
              % new["versions"].get("qiskit-addon-sqd"))
        if problems:
            print("\n%d difference(s):" % len(problems))
            for p in problems:
                print("  %s" % p)
            sys.exit(1)
        print("\nno differences: the sampling boundary is unchanged.")
        return

    with open(args.output, "w") as fh:
        json.dump(new, fh, indent=1)
        fh.write("\n")
    print("wrote %s" % args.output)
    print("  qiskit-addon-sqd %s, numpy %s, seed %d"
          % (new["versions"].get("qiskit-addon-sqd"),
             new["versions"].get("numpy"), args.seed))
    for c in new["clusters"]:
        for stage, batches in sorted(c["stages"].items()):
            print("  %s CLUST_%04d / %-8s  dets per batch: %s"
                  % (c["conformer"], c["cluster"], stage,
                     ", ".join("%d/%d" % (b["n_strs_a"], b["n_strs_b"])
                               for b in batches)))


if __name__ == "__main__":
    main()
