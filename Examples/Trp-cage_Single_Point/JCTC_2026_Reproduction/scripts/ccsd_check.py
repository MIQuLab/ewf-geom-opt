#!/usr/bin/env python
"""Check the rebuilt clusters against the stored EWF-CCSD reference: CCSD on every cluster_NNN.h5.

The published EWF-CCSD reference (JCTC_2026/Reference_EWF-CCSD_Data/<conf>/ccsd-solver.py) wrote
each cluster's integrals (heff, eris) to an FCIDUMP, built the cluster mean field from it
(pyscf.tools.fcidump.to_scf), ran the SCF from the HF occupation, then CCSD with conv_tol 1e-9,
and printed E(CCSD) to SOLVR/CLUST_NNNN/solver_frag_NNNN.out. This script solves every rebuilt
cluster the same way and compares its E(CCSD) with the stored one. Equal energies on all 303
clusters are the evidence that the rebuild reproduces the published fragmentation and cluster
integrals (the rebuild of the shipped results agreed to at most 1.94e-7 Ha on both conformers,
folded cluster 100; the next largest 1.06e-7).

    python ccsd_check.py folded|unfolded <workdir with cluster_NNN.h5> [--tol TOL]
        [--frags 0,42] [--normt 1e-8] [--rdm-out DIR] [--csv OUT]

<workdir> is rebuild_clusters.py's workdir (e.g. <out dir>/jobs_EWF). Without --frags every
cluster file is solved and their number must equal the number of stored reference clusters.
One line per cluster: index, atom, norb, E(CCSD), the stored E(CCSD) and the difference, whether
the SCF, CCSD and the lambda equations (behind the RDMs) converged, max|mo_coeff - 1| of the
cluster SCF (signed, so a flipped orbital shows as 2), the number of negative diagonal mo_coeff
entries, the conv_tol_normt used, and the time. Then the largest |difference| and where it is.
Exit 1 if any solve did not converge or a stored energy is missing, and, with --tol, if any
|difference| exceeds it (no tolerance by default: the largest difference is reported).

By default CCSD keeps pyscf's conv_tol_normt (1e-5), as the published solver did; --normt sets it
(for the amplitudes and the lambda equations). --rdm-out writes the CCSD 1- and 2-RDMs per
cluster, in the cluster orbitals (the cluster SCF's mo_coeff applied), to DIR/rdm_NNN.h5 (dm1,
dm2, c_cluster, c_frag; attributes nocc, name, e_cluster = E(CCSD), solver, conv_tol_normt,
converged). --csv writes the per-cluster lines as a table.
"""

import argparse
import csv
import glob
import io
import os
import re
import sys
import tempfile
import time

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, io.UnsupportedOperation):
    pass

import h5py
import numpy as np
from pyscf import cc, tools

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repro_paths as rp  # noqa: E402


def solve(cluster_h5, tmpdir, normt=None):
    with h5py.File(cluster_h5, "r") as f:
        if len(f.keys()) != 1:
            raise SystemExit(f"{cluster_h5}: {len(f.keys())} groups, expected 1")
        grp = f[list(f.keys())[0]]
        norb = int(grp.attrs["norb"])
        nocc = int(grp.attrs["nocc"])
        name = str(grp.attrs.get("name", ""))
        h1e = np.array(grp["heff"])
        h2e = np.array(grp["eris"])
        c_frag = np.array(grp["c_frag"])
        c_cluster = np.array(grp["c_cluster"])
    dump = os.path.join(tmpdir, "fci_dump.txt")
    tools.fcidump.from_integrals(dump, h1e, h2e, norb, (nocc, nocc), nuc=0,
                                 ms=0, orbsym=[1] * norb)
    mf = tools.fcidump.to_scf(dump)
    mf.verbose = 0
    dm0 = np.zeros((norb, norb))
    for i in range(mf.mol.nelectron // 2):
        dm0[i, i] = 2.0
    mf.kernel(dm0=dm0)
    mycc = cc.CCSD(mf)
    mycc.verbose = 0
    mycc.conv_tol = 1e-9
    if normt is not None:
        mycc.conv_tol_normt = normt
    mycc.kernel()
    u = np.asarray(mf.mo_coeff)
    rot = float(np.abs(u - np.eye(norb)).max())
    neg = int((np.diag(u) < 0).sum())
    dm1 = u @ mycc.make_rdm1() @ u.T                  # back to the cluster orbitals
    lam = bool(getattr(mycc, "converged_lambda", False))   # set by make_rdm1's lambda solve
    dm2 = np.einsum("pi,qj,rk,sl,ijkl->pqrs", u, u, u, u, mycc.make_rdm2(),
                    optimize=True)
    return dict(norb=norb, nocc=nocc, name=name, c_frag=c_frag,
                c_cluster=c_cluster, dm1=dm1, dm2=dm2,
                e_ccsd=float(mycc.e_tot),
                converged=bool(mycc.converged) and bool(mf.converged) and lam,
                scf_converged=bool(mf.converged), lambda_converged=lam,
                normt=float(mycc.conv_tol_normt), rot=rot, neg=neg)


def stored_ccsd(conf, idx):
    """E(CCSD) of the stored reference cluster idx (the first 'E(CCSD) =' of its .out file)."""
    path = os.path.join(rp.ccsd_dir(conf), f"CLUST_{idx:04d}", f"solver_frag_{idx:04d}.out")
    if not os.path.isfile(path):
        return None
    m = re.search(r"E\(CCSD\) = (-?[0-9.]+)", open(path, errors="replace").read())
    return float(m.group(1)) if m else None


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("conf", choices=sorted(rp.CONFS))
    p.add_argument("workdir", help="folder with cluster_NNN.h5 (the DUMP output)")
    p.add_argument("--tol", type=float, default=None,
                   help="largest allowed |E(CCSD) - stored E(CCSD)| (Ha; default: none, only reported)")
    p.add_argument("--frags", default="", help="comma-separated indices (default: all)")
    p.add_argument("--normt", type=float, default=None,
                   help="CCSD conv_tol_normt, > 0 (default: pyscf's, as published)")
    p.add_argument("--rdm-out", default=None, help="folder for rdm_NNN.h5 (default: none written)")
    p.add_argument("--csv", default=None, help="per-cluster table")
    args = p.parse_args()
    if args.normt is not None and args.normt <= 0:
        p.error("--normt must be positive")
    files = sorted(glob.glob(os.path.join(args.workdir, "cluster_[0-9][0-9][0-9].h5")))
    nref = len(glob.glob(os.path.join(rp.ccsd_dir(args.conf), "CLUST_[0-9][0-9][0-9][0-9]")))
    if args.frags:
        want = {int(x) for x in args.frags.split(",") if x.strip()}
        files = [f for f in files if int(f[-6:-3]) in want]
        if len(files) != len(want):
            sys.exit(f"--frags: {len(want)} asked, {len(files)} cluster files found")
    elif len(files) != nref:
        sys.exit(f"{len(files)} cluster files in {args.workdir}, {nref} stored reference clusters")
    if args.rdm_out:
        os.makedirs(args.rdm_out, exist_ok=True)
    bad, rows, worst, where = 0, [], 0.0, None
    with tempfile.TemporaryDirectory() as tmp:
        for path in files:
            idx = path[-6:-3]
            t0 = time.time()
            r = solve(path, tmp, args.normt)
            ref = stored_ccsd(args.conf, int(idx))
            diff = None if ref is None else r["e_ccsd"] - ref
            if args.rdm_out:
                with h5py.File(os.path.join(args.rdm_out, f"rdm_{idx}.h5"), "w") as h:
                    for k in ("dm1", "dm2", "c_cluster", "c_frag"):
                        h[k] = r[k]
                    h.attrs["nocc"] = r["nocc"]
                    h.attrs["name"] = r["name"]
                    h.attrs["e_cluster"] = r["e_ccsd"]
                    h.attrs["solver"] = ("CCSD (published reference procedure)"
                                         if args.normt is None else
                                         "CCSD (published procedure, conv_tol_normt changed)")
                    h.attrs["conv_tol_normt"] = r["normt"]
                    h.attrs["converged"] = r["converged"]
            ok = r["converged"] and diff is not None and (args.tol is None or abs(diff) <= args.tol)
            bad += not ok
            if diff is not None and abs(diff) >= worst:
                worst, where = abs(diff), idx
            dt = time.time() - t0
            rows.append(dict(cluster=int(idx), atom=r["name"], norb=r["norb"], e_ccsd=r["e_ccsd"],
                             e_ccsd_stored=ref, difference=diff, converged=r["converged"], time_s=dt))
            ds = "missing" if diff is None else f"{diff:+.1e}"
            print(f"{idx} {r['name']:>2} norb {r['norb']:2d}  E(CCSD) {r['e_ccsd']:.10f}"
                  f"  stored {ref if ref is not None else 'missing'}  diff {ds}"
                  f"  converged scf {r['scf_converged']} lambda {r['lambda_converged']}"
                  f" all {r['converged']}  normt {r['normt']:.0e}"
                  f"  max|mo-1| {r['rot']:.1e}  neg-diag {r['neg']}"
                  f"  {dt:.1f} s")
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    tol = "none" if args.tol is None else f"{args.tol:.1e}"
    print(f"{len(files)} clusters; max |E(CCSD) - stored| = {worst:.2e} Ha (cluster {where}; tol {tol}); "
          f"{bad} failing (stored energy missing, not converged, or difference above tol)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
