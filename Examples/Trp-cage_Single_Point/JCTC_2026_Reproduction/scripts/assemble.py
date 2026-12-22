#!/usr/bin/env python
"""Per-fragment EWF energy contributions and totals of the Trp-cage EWF-(FCI,SQD) run, from the rerun RDMs.

    python assemble.py fragments folded|unfolded <run config> <work root>/<conf> <out.csv>
        [--override NNN=<cluster dir> ...] [--alt N:rdm.h5 ...] [--pub-tol 1e-3]
        [--match-tol 5e-6] [--tol 1e-6] [--source DIR]
    python assemble.py delta <folded totals.json> <unfolded totals.json>

fragments: <run config> is rebuild_clusters.py's <out dir>/config.yaml; the HF mean field is
loaded from its workdir (hf.chk, hf_npy) with the repository's driver
(Source/EWF-CI_Geom_Opt_HPC.py, build_mol_and_mf as a DUMP worker: reused, not rerun), and the
clusters from <workdir>/cluster_NNN.h5. For each cluster:

* if the published run solved it with SQD (a folder JCTC_2026/EWF-SQD_FCI_Data/<conf>/SOLVR_SQD/
  CLUST_NNNN exists), its 1- and 2-RDM come from run_cluster.sh's <work root>/<conf>/NNN/ext
  (Source/sbd_wrapper.get_rdm1_and_rdm2, in the orbitals of Workflow/fci_dump.txt, matched to the
  rebuilt cluster by orbital signs from the one-body integrals). The folder must have status DONE
  and no SBD max_time halt line in ext/sbd_solver_logfile.log. Checks: heff and eris equal the
  stored fci_dump.txt under the signs (--match-tol; for a run with PUBEXT_ROUND_FCIDUMP=1 the
  stored full-precision Workflow/fci_dump.full.txt), ECORE + h1.dm1 + 1/2 (pq|rs) dm2 with the
  integrals SBD used equals the rerun SBD eigenvalue (--tol), and the eigenvalue is within
  --pub-tol of the published ext-SQD energy (ext-SQD-run.log). The rerun folders must be exactly
  the published SQD clusters (151 folded, 153 unfolded);
* otherwise the published run used FCI, and FCI (pyscf direct_spin0, conv_tol 1e-12) is solved on
  the rebuilt cluster. FCI clusters are not checked one by one; ccsd_check.py checks every cluster.

The cluster files must be numbered 0..n-1 with n the number of stored clusters (SOLVR_SQD plus
SOLVR_FCI: 303 per conformer).

--override NNN=<cluster dir> (repeatable) takes cluster NNN from another run_cluster.sh cluster
dir instead of <work root>/<conf>/NNN, e.g. the folded CLUST_0104 run on the CPU build; that dir
must be DONE and have no max_time halt line. Converged at full precision, the folded CLUST_0104
lies 2.2e-3 Ha below its stored (stopped) ext-SQD energy, the other clusters within 2.5e-4: for a
converged folded run with that cluster (by --override or in the work root), give --pub-tol 3e-3.

Per fragment: e1 = f . P dgamma, the two-body terms of the partitioned-cumulant (PC, the published
route: from the cluster 2-RDM only the HF part and the HF x dgamma part are removed) and the
cluster-energy (CE, the driver's true-cumulant route) assemblies, their difference term, and
e_dp, the fragment's democratic-partitioning energy (heff = C^T (hcore + veff/2) C minus the
occupied-orbital terms, the fragment-projected dm1 symmetrised and dm2 projected on its first
index, as the published process_sqd_result.py and sum_ene.py). Writes one CSV row per fragment
(fragment, atom, norb, solver SQD-pub or FCI, e1, e2_ce, e2_pc, term, e_dp), <out>.totals.json,
and prints E_HF + sum(e1 + e2_CE), E_HF + sum(e1 + e2_PC) and the DP total sum(e_dp) + E_nuc,
with the PC and DP totals against the stored sum_ene.log. With --alt N:rdm.h5 (repeatable) it also
prints both totals with fragment N's contributions from another solution's RDMs (an rdm_NNN.h5 in
the rebuilt cluster's orbitals with dm1, dm2, c_cluster, e.g. from ccsd_check.py --rdm-out). Exit 1
when a per-cluster check failed (the CSV is still written).

The rerun reproduces the published ext-SQD energies only to the published Davidson tolerance
(1e-4) at full precision, so that total is expected to differ from the published one by the sum
of those differences, not to 1e-6.

delta: dE = E(unfolded) - E(folded) in kcal/mol (627.509474 kcal/mol per Ha) for the PC, CE and DP
totals of two totals.json files, and the stored sum_ene.log dE (PC and DP).
"""

import argparse
import csv
import glob
import io
import json
import os
import re
import sys

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, io.UnsupportedOperation):
    pass

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repro_paths as rp  # noqa: E402

HALT = "halting iterations due to max_time limit"


# --- EWF energy terms (the two assembly routes) -------------------------------------------------

def wedge(a, b):
    """(a ^ b)_ijkl = a_ij b_kl - 1/2 a_il b_kj (spin-summed, as in the codes)."""
    return (np.einsum("ij,kl->ijkl", a, b, optimize=True)
            - 0.5 * np.einsum("il,kj->ijkl", a, b, optimize=True))


def split_dm2(nocc, dm1, dm2):
    """The published split (ccsd-solver.py): dm2 = dm2_0 + dm2_1 + dm2_2, where
    dm2_0 is the HF 2-RDM and dm2_1 the HF x dm1 part (dm1 = dgamma)."""
    dm2_2 = dm2.copy()
    dm2_1 = np.zeros_like(dm2)
    dm2_0 = np.zeros_like(dm2)
    for i in range(nocc):
        dm2_1[i, i, :, :] += dm1 * 2
        dm2_1[:, :, i, i] += dm1 * 2
        dm2_1[:, i, i, :] -= dm1
        dm2_1[i, :, :, i] -= dm1.T
        for j in range(nocc):
            dm2_0[i, i, j, j] += 4
            dm2_0[i, j, j, i] -= 2
    dm2_2 -= dm2_0 + dm2_1
    return dm2_0, dm2_1, dm2_2


def check_inputs(name, dm1, eris, tol=1e-8):
    """The symmetries the PC - CE identity and the CE cumulant convention rely on."""
    a = float(np.abs(dm1 - dm1.T).max())
    b = float(np.abs(eris - eris.transpose(1, 0, 3, 2)).max())
    if a > tol or b > tol:
        raise SystemExit(f"{name}: max|dm1 - dm1^T| = {a:.1e}, "
                         f"max|(pq|rs) - (qp|sr)| = {b:.1e} (> {tol:.0e})")
    return a, b


def fragment_terms(dm1, dm2, c_cluster, c_frag, nocc, eris, ovlp):
    """Per fragment: (two-body PC, two-body CE, dgamma^dgamma term from dm1
    only, projected dgamma in the cluster basis).  dm2 may be None (then the
    first two are None)."""
    s_cf = c_cluster.T @ ovlp @ c_frag
    px = s_cf @ s_cf.T                       # fragment projector, cluster basis
    dg = dm1.copy()
    dg[np.diag_indices(nocc)] -= 2.0          # dgamma = gamma - gamma_HF
    term = 0.5 * float(np.einsum("pqrs,xp,xqrs->", eris, px,
                                 wedge(dg, dg), optimize=True))
    e2_pc = e2_ce = None
    if dm2 is not None:
        _, _, dm2_2 = split_dm2(nocc, dg, dm2)
        e2_pc = 0.5 * float(np.einsum("pqrs,xp,xqrs->", eris, px, dm2_2,
                                      optimize=True))
        cum = dm2 - wedge(dm1, dm1)
        cum_p = np.einsum("xi,ijkl->xjkl", px, cum, optimize=True)
        cum_p = 0.5 * (cum_p + cum_p.transpose(1, 0, 3, 2))
        e2_ce = 0.5 * float(np.einsum("pqrs,pqrs->", eris, cum_p, optimize=True))
    return e2_pc, e2_ce, term, px @ dg


def signs_from_h1(a, b, tol):
    """Signs s with b_ij ~ s_i s_j a_ij, propagated along the largest
    off-diagonal elements from orbital 0 (a spanning tree of |a| > tol)."""
    n = a.shape[0]
    s = np.zeros(n)
    s[0] = 1.0
    done = {0}
    while len(done) < n:
        best = None
        for i in done:
            for j in range(n):
                if j not in done and abs(a[i, j]) > tol and (
                        best is None or abs(a[i, j]) > abs(a[best[0], best[1]])):
                    best = (i, j)
        if best is None:       # disconnected orbital: no sign information
            j = next(j for j in range(n) if j not in done)
            s[j] = 1.0
            done.add(j)
            continue
        i, j = best
        s[j] = s[i] * np.sign(b[i, j] * a[i, j])
        done.add(j)
    return s


# --- log readers ---------------------------------------------------------------------------------

def sbd_energy(path):
    """The eigenvalue (the last 'Sample-based diagonalization: Energy' of an SBD log)."""
    e = None
    for line in open(path, errors="replace"):
        m = re.search(r"Sample-based diagonalization: Energy = (-?[0-9.eE+-]+)", line)
        if m:
            e = float(m.group(1))
    return e


def published_ext(path):
    m = re.search(r"Total energy based on augmented subspace: (-?[0-9.eE+-]+)",
                  open(path, errors="replace").read())
    return float(m.group(1)) if m else None


def usable_dir(idx, d):
    """Stop unless the run_cluster.sh cluster dir d is DONE and did not stop on max_time."""
    sf = os.path.join(d, "status")
    status = open(sf).read().strip() if os.path.isfile(sf) else "missing"
    if status != "DONE":
        sys.exit(f"cluster {idx}: rerun status {status!r} in {d}, not DONE")
    log = os.path.join(d, "ext", "sbd_solver_logfile.log")
    if os.path.isfile(log) and HALT in open(log, errors="replace").read():
        sys.exit(f"cluster {idx}: {log} stopped on max_time")


# --- fragments -----------------------------------------------------------------------------------

def fragments(args):
    from pyscf import ao2mo, fci
    from pyscf.tools import fcidump

    pub = os.path.abspath(args.pub)
    out = os.path.abspath(args.out)
    drv = rp.load_driver(args.source)
    sbd_wrapper = __import__("sbd_wrapper")
    cfg = drv.load_config(os.path.abspath(args.config))
    workdir = cfg["calculation"]["workdir"]
    mol, mf = drv.build_mol_and_mf(cfg, write_chk=False)
    if mf.mo_coeff.shape[0] != mf.mo_coeff.shape[1]:
        sys.exit(f"nmo {mf.mo_coeff.shape[1]} != nao {mf.mo_coeff.shape[0]}")
    ovlp = mf.get_ovlp()
    fock_ao = mf.get_fock()
    hcore_ao = mf.get_hcore()
    veff_ao = mf.get_veff()
    e_nuc = float(mol.energy_nuc())
    pc_pub, dp_pub = rp.sum_ene_totals(args.conf)

    def dp_terms(dm1, dm2, c_cluster, c_frag, nocc, eris):
        """Democratic partitioning, as the published process_sqd_result.py."""
        s_cf = c_cluster.T @ ovlp @ c_frag
        px = s_cf @ s_cf.T
        heff = c_cluster.T @ (hcore_ao + veff_ao / 2) @ c_cluster
        heff = heff - (np.einsum("iipq->pq", eris[:nocc, :nocc, :, :])
                       - 0.5 * np.einsum("iqpi->pq", eris[:nocc, :, :, :nocc]))
        d1 = px @ dm1
        d1 = 0.5 * (d1 + d1.T)
        d2 = np.einsum("Ijkl,iI->ijkl", dm2, px, optimize=True)
        return float(np.einsum("pq,pq->", heff, d1) + 0.5 * np.einsum("pqrs,pqrs->", eris, d2))

    alts = {}
    for a in args.alt:
        k, v = a.split(":", 1)
        alts.setdefault(int(k), []).append(v)
    overrides = {}
    for o in args.override:
        k, v = o.split("=", 1)
        if not re.fullmatch(r"\d+", k) or not os.path.isdir(v):
            sys.exit(f"--override {o}: expected NNN=<run_cluster.sh cluster dir>")
        overrides[int(k)] = os.path.abspath(v)
    alt_rows = []
    clusters = sorted(glob.glob(os.path.join(workdir, "cluster_[0-9][0-9][0-9].h5")))
    if not clusters or [int(c[-6:-3]) for c in clusters] != list(range(len(clusters))):
        sys.exit(f"cluster files in {workdir} are missing or not numbered 0..n-1")
    stored_sqd = set(rp.stored_sqd_clusters(args.conf))
    nstored = rp.n_stored_clusters(args.conf)
    if len(clusters) != nstored or not stored_sqd <= set(range(len(clusters))):
        sys.exit(f"{len(clusters)} cluster files in {workdir}; the stored data has {nstored} clusters")
    sqd_dirs = {int(x) for x in os.listdir(pub) if re.fullmatch(r"\d{3}", x)} | set(overrides)
    if sqd_dirs != stored_sqd:
        sys.exit(f"{pub}: rerun folders (with --override) for {len(sqd_dirs)} clusters; the published "
                 f"SQD clusters are {len(stored_sqd)}; missing {sorted(stored_sqd - sqd_dirs)}, "
                 f"extra {sorted(sqd_dirs - stored_sqd)}")
    table, bad = [], []
    for path in clusters:
        idx = int(path[-6:-3])
        with h5py.File(path, "r") as h:
            if len(h.keys()) != 1:
                sys.exit(f"{path}: {len(h.keys())} groups, expected 1")
            g = h[list(h.keys())[0]]
            heff = np.array(g["heff"])
            eris = np.array(g["eris"])
            c_cluster = np.array(g["c_cluster"])
            c_frag = np.array(g["c_frag"])
            nocc = int(g.attrs["nocc"])
            name = str(g.attrs.get("name", ""))
        norb = heff.shape[0]
        if eris.ndim != 4:
            eris = ao2mo.restore(1, eris, norb)
        if idx in stored_sqd:
            d = overrides.get(idx, os.path.join(pub, f"{idx:03d}"))
            usable_dir(idx, d)
            # A rerun with PUBEXT_ROUND_FCIDUMP=1 keeps the stored integrals as fci_dump.full.txt and
            # gave SBD a 6-digit copy as fci_dump.txt: match the rebuilt cluster against the stored
            # (full-precision) file, and check the RDM energy with the integrals SBD used.
            wf = os.path.join(d, "Workflow")
            full = os.path.join(wf, "fci_dump.full.txt")
            dump = fcidump.read(os.path.join(wf, "fci_dump.txt"), verbose=0)
            mdump = fcidump.read(full, verbose=0) if os.path.isfile(full) else dump
            if int(dump["NORB"]) != norb or int(mdump["NORB"]) != norb:
                sys.exit(f"cluster {idx}: norb {norb} rebuilt, {dump['NORB']} published")
            h1 = np.asarray(dump["H1"]).reshape(norb, norb)
            h2 = ao2mo.restore(1, dump["H2"], norb)
            mh1 = np.asarray(mdump["H1"]).reshape(norb, norb)
            mh2 = ao2mo.restore(1, mdump["H2"], norb)
            s = signs_from_h1(heff, mh1, args.match_tol)
            e1m = float(np.abs(np.einsum("i,j,ij->ij", s, s, heff) - mh1).max())
            e2m = float(np.abs(np.einsum("i,j,k,l,ijkl->ijkl", s, s, s, s, eris) - mh2).max())
            dm1u, dm2u = sbd_wrapper.get_rdm1_and_rdm2(os.path.join(d, "ext"))
            dm1 = np.einsum("i,j,ij->ij", s, s, dm1u)
            dm2 = np.einsum("i,j,k,l,ijkl->ijkl", s, s, s, s, dm2u)
            e_sbd = sbd_energy(os.path.join(d, "ext", "sbd_solver_logfile.log"))
            e_pub = published_ext(os.path.join(d, "ext-SQD-run.log"))
            if e_sbd is None or e_pub is None:
                sys.exit(f"cluster {idx}: no rerun SBD energy or no published ext-SQD energy")
            e_rdm = float(dump["ECORE"] + np.einsum("pq,pq->", h1, dm1u)
                          + 0.5 * np.einsum("pqrs,pqrs->", h2, dm2u))
            solver = "SQD-pub"
            check = (f"E_RDM - E_SBD {e_rdm - e_sbd:+.1e}  E_SBD - E_published {e_sbd - e_pub:+.1e}"
                     f"  match h1 {e1m:.1e} eri {e2m:.1e}" + ("  (rounded integrals)" if mdump is not dump else "")
                     + (f"  (from {d})" if idx in overrides else ""))
            if (abs(e_rdm - e_sbd) > args.tol or abs(e_sbd - e_pub) > args.pub_tol
                    or e1m > args.match_tol or e2m > args.match_tol):
                bad.append(idx)
        else:
            cis = fci.direct_spin0.FCI()
            cis.conv_tol = 1e-12
            e_fci, civec = cis.kernel(heff, eris, norb, (nocc, nocc))
            dm1, dm2 = cis.make_rdm12(civec, norb, (nocc, nocc))
            solver = "FCI"
            check = f"E_FCI {e_fci:.10f}"
        check_inputs(f"fragment {idx}", dm1, eris)
        e2_pc, e2_ce, term, pdg = fragment_terms(dm1, dm2, c_cluster, c_frag, nocc, eris, ovlp)
        e1 = float(np.einsum("pq,pq->", fock_ao, c_cluster @ pdg @ c_cluster.T))
        e_dp = dp_terms(dm1, dm2, c_cluster, c_frag, nocc, eris)
        table.append(dict(fragment=idx, atom=name, norb=norb, solver=solver,
                          e1=e1, e2_ce=e2_ce, e2_pc=e2_pc, term=term, e_dp=e_dp))
        for path_alt in alts.get(idx, []):
            with h5py.File(path_alt, "r") as h:
                a1, a2 = np.array(h["dm1"]), np.array(h["dm2"])
                if "c_cluster" not in h or not np.allclose(np.array(h["c_cluster"]), c_cluster, atol=1e-8):
                    sys.exit(f"{path_alt}: not in the orbitals of the rebuilt cluster {idx}")
            check_inputs(f"fragment {idx} ({path_alt})", a1, eris)
            p2, _, _, pd = fragment_terms(a1, a2, c_cluster, c_frag, nocc, eris, ovlp)
            a_e1 = float(np.einsum("pq,pq->", fock_ao, c_cluster @ pd @ c_cluster.T))
            alt_rows.append((idx, path_alt, (a_e1 + p2) - (e1 + e2_pc),
                             dp_terms(a1, a2, c_cluster, c_frag, nocc, eris) - e_dp))
        print(f"{idx:03d} {name:>2} {solver:>7} norb {norb:2d}  e1 {e1:+.8f} e2_CE {e2_ce:+.8f}"
              f" e2_PC {e2_pc:+.8f}  {check}")
    e_ce = mf.e_tot + sum(r["e1"] + r["e2_ce"] for r in table)
    e_pc = mf.e_tot + sum(r["e1"] + r["e2_pc"] for r in table)
    e_dp = e_nuc + sum(r["e_dp"] for r in table)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    n_sqd = sum(r["solver"] == "SQD-pub" for r in table)
    print(f"fragments {len(table)} (SQD {n_sqd}, FCI {len(table) - n_sqd}); "
          f"checks failed for {bad or 'none'}")
    missing = set(alts) - {r["fragment"] for r in table}
    if missing:
        sys.exit(f"--alt names no cluster: {sorted(missing)}")
    print(f"E_CE from contributions = {e_ce:.10f}")
    print(f"E_PC from contributions = {e_pc:.10f}   published = {pc_pub:.10f}"
          f"   difference {e_pc - pc_pub:+.1e}")
    print(f"E_DP from contributions = {e_dp:.10f}   published = {dp_pub:.10f}"
          f"   difference {e_dp - dp_pub:+.1e}")
    for idx, path_alt, dpc, ddp in alt_rows:
        print(f"fragment {idx} from {path_alt}: E_PC {e_pc + dpc:.10f} E_DP {e_dp + ddp:.10f}"
              f"  (vs published: PC {(e_pc + dpc - pc_pub) * rp.KCAL:+.2f},"
              f" DP {(e_dp + ddp - dp_pub) * rp.KCAL:+.2f} kcal/mol)")
    totals = os.path.splitext(out)[0] + ".totals.json"
    with open(totals, "w") as fh:
        json.dump(dict(conformer=args.conf, e_hf=float(mf.e_tot), e_nuc=e_nuc, e_pc=e_pc, e_ce=e_ce,
                       e_dp=e_dp, pc_published=pc_pub, dp_published=dp_pub, fragments=len(table),
                       sqd=n_sqd, checks_failed=bad,
                       overrides={f"{k:03d}": v for k, v in sorted(overrides.items())}), fh, indent=1)
    print(f"-> {out}, {totals}")
    return 1 if bad else 0


def delta(args):
    t = {}
    for path in (args.folded, args.unfolded):
        with open(path) as fh:
            j = json.load(fh)
        t[j["conformer"]] = j
    if set(t) != {"folded", "unfolded"}:
        sys.exit(f"need one folded and one unfolded totals.json, got {sorted(t)}")
    f, u = t["folded"], t["unfolded"]
    for key, label in (("e_pc", "PC"), ("e_ce", "CE"), ("e_dp", "DP")):
        line = f"dE ({label}) = {(u[key] - f[key]) * rp.KCAL:.4f} kcal/mol"
        if key != "e_ce":
            pk = "pc_published" if key == "e_pc" else "dp_published"
            line += f"   stored sum_ene.log {(u[pk] - f[pk]) * rp.KCAL:.4f}"
        print(line)
    for conf in ("folded", "unfolded"):
        if t[conf]["checks_failed"] or t[conf]["overrides"]:
            print(f"{conf}: checks failed for {t[conf]['checks_failed'] or 'none'}; "
                  f"overrides {t[conf]['overrides'] or 'none'}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fragments", help="per-fragment contributions and the totals of one conformer")
    a.add_argument("conf", choices=sorted(rp.CONFS))
    a.add_argument("config", help="rebuild_clusters.py's <out dir>/config.yaml")
    a.add_argument("pub", help="run_cluster.sh's <work root>/<conf>")
    a.add_argument("out", help="per-fragment CSV (the totals go to <out>.totals.json)")
    a.add_argument("--override", action="append", default=[],
                   help="NNN=<run_cluster.sh cluster dir> to use for cluster NNN instead")
    a.add_argument("--alt", action="append", default=[],
                   help="N:path of an rdm_NNN.h5 with dm1, dm2 for fragment N")
    a.add_argument("--pub-tol", type=float, default=1e-3,
                   help="|rerun - published ext-SQD energy| per cluster (Ha); the published "
                        "Davidson tolerance was 1e-4")
    a.add_argument("--match-tol", type=float, default=5e-6)
    a.add_argument("--tol", type=float, default=1e-6)
    a.add_argument("--source", default=rp.SOURCE, help="driver folder (default: the repository's Source/)")
    b = sub.add_parser("delta", help="conformer energy difference from two totals.json files")
    b.add_argument("folded")
    b.add_argument("unfolded")
    args = p.parse_args()
    return fragments(args) if args.cmd == "fragments" else delta(args)


if __name__ == "__main__":
    sys.exit(main())
