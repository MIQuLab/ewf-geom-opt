#!/usr/bin/env python
"""Rebuild the published Trp-cage SQD batch and ext-SQD subspace of one cluster from the stored files.

The stored data (JCTC_2026/EWF-SQD_FCI_Data/<conf>/SOLVR_SQD/CLUST_NNNN) keeps no RDMs and not
the SQD vector the ext-SQD step started from, but it keeps the SQD batch
(Workflow/address_for_lowest_energy_batch.txt: alpha strings, used for both spins), the
integrals (Workflow/fci_dump.txt), the cutoff (Workflow/config.yaml: norb, dprime_cutoff) and
the logs. The published ext-SQD-run.py then (1) took the SQD vector on addresses x addresses,
(2) kept the determinants with c^2 > dprime_cutoff (d'), (3) added all their single excitations
(pyci add_excited_dets(1, .)), and (4) diagonalised the product space of the unique alpha
strings of that set with SBD. This script does (1)-(3) around SBD runs (run_cluster.sh):

    python ext_sqd.py sqd-dets <Workflow dir> <out dir> [--wrapper DIR]
        writes <out>/AlphaDets.txt for the SQD batch (sbd_wrapper.gen_dets, as solver.py)
    python ext_sqd.py ext-dets <Workflow dir> <sqd run dir> <out dir> [--wrapper DIR]
        reads <sqd run dir>/matrixformwf.txt (SBD --dump_matrix_form_wf on the SQD batch),
        selects d', adds single excitations, writes <out>/AlphaDets.txt and prints d', its
        weight and the augmented subspace size, to compare with ext-SQD-run.log
        ("d-prime is: N weight is: W", "Augmented subspace size: S")

It imports the stored Workflow/sbd_wrapper.py, so the bitstring format is the published one.
One stored cluster (folded CLUST_0010) has no Workflow/sbd_wrapper.py; all 303 stored copies are
identical, so --wrapper DIR names a folder with another cluster's copy (run_cluster.sh copies the
conformer's first cluster's into its work copy of Workflow/). Without --wrapper the script stops
if the Workflow dir has none. The coefficients are matched to addresses in the file's order, as
the published code did; that holds because SBD sorts the AlphaDets it loads (sort_bitarray,
comparing words from the most significant, i.e. ascending numerically) and the address files are
ascending. Of the checks against the log, only the augmented subspace size and the energies
depend on that order, not d' and its weight.
"""

import argparse
import io
import os
import sys

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, io.UnsupportedOperation):
    pass

import numpy as np
import yaml


def wrapper(workflow, wrapper_dir=None):
    d = os.path.abspath(wrapper_dir or workflow)
    if not os.path.isfile(os.path.join(d, "sbd_wrapper.py")):
        sys.exit(f"no sbd_wrapper.py in {d} (use --wrapper DIR with another cluster's Workflow/)")
    sys.path.insert(0, d)
    import sbd_wrapper
    return sbd_wrapper


def singles(s, norb):
    """All strings one electron away from the bit string s (same electron count)."""
    occ = [i for i in range(norb) if s >> i & 1]
    vir = [a for a in range(norb) if not s >> a & 1]
    return [s ^ (1 << i) ^ (1 << a) for i in occ for a in vir]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sqd-dets")
    a.add_argument("workflow")
    a.add_argument("out")
    a.add_argument("--wrapper", default=None, help="folder with sbd_wrapper.py (default: the Workflow dir)")
    b = sub.add_parser("ext-dets")
    b.add_argument("workflow")
    b.add_argument("sqd_dir")
    b.add_argument("out")
    b.add_argument("--wrapper", default=None, help="folder with sbd_wrapper.py (default: the Workflow dir)")
    args = p.parse_args()
    cfg = yaml.safe_load(open(os.path.join(args.workflow, "config.yaml")))
    norb = int(cfg["norb"])
    sw = wrapper(args.workflow, args.wrapper)
    addresses = np.loadtxt(os.path.join(args.workflow, "address_for_lowest_energy_batch.txt")).astype(int)
    os.makedirs(args.out, exist_ok=True)
    if args.cmd == "sqd-dets":
        sw.write_into_alphadets(args.out, sw.gen_dets([int(x) for x in addresses], norb))
        print(f"SQD batch: {len(addresses)} alpha strings, {len(addresses) ** 2} determinants")
        return 0
    coeff = np.array(sw.extract_sci_coeff(os.path.join(args.sqd_dir, "matrixformwf.txt")))
    n = len(addresses)
    if coeff.size != n * n:
        sys.exit(f"matrixformwf.txt has {coeff.size} coefficients, expected {n * n}")
    top = int(np.argmax(np.abs(coeff)))
    print(f"largest |c|: index {top} = ({addresses[top // n]}, {addresses[top % n]}), "
          f"c^2 {coeff[top] ** 2:.6f} (index 0 is the HF determinant when the batch "
          f"starts with it: {addresses[0]})")
    cut = float(cfg["dprime_cutoff"])
    keep = np.where(coeff ** 2 > cut)[0]
    weight = float(np.sum(coeff[keep] ** 2))
    print(f"d-prime is: {len(keep)} weight is: {weight}")
    dets = set()
    for k in keep:
        da, db = int(addresses[k // n]), int(addresses[k % n])
        dets.add((da, db))
        dets.update((x, db) for x in singles(da, norb))
        dets.update((da, y) for y in singles(db, norb))
    print(f"Augmented subspace size: {len(dets)}")
    alpha = sorted({d[0] for d in dets})
    sw.write_into_alphadets(args.out, sw.gen_dets(alpha, norb))
    print(f"ext-SQD: {len(alpha)} alpha strings, {len(alpha) ** 2} determinants")
    return 0


if __name__ == "__main__":
    sys.exit(main())
