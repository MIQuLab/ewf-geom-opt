#!/usr/bin/env python3
"""Regenerate the two per-cluster ext-SQD-vs-CCSD figures of ../../README.md.

For every cluster solved by ext-SQD in *both* the published run and the July
2026 re-run, this plots

    dE_tot-frag  =  (E_ext-SQD  -  E_CCSD) * 627.509474     [kcal/mol]

grouped by cluster size (number of molecular orbitals).  Each point is the mean
over the clusters of that size; the error bar is the population standard
deviation within the group.  Lower is better: a positive dE means the ext-SQD
energy has not come all the way down to the CCSD reference.

Three inputs, all tracked in the repository:

  published ext-SQD  ../data/cluster_ext_sqd_energies.csv, column
                     `stored_ext_sqd` -- the energies as stored in
                     ../../JCTC_2026/, not the reproduced ones
  July 2026 ext-SQD  ../../GPU_SBD_Tight_Davidson_July_2026/<conf>_Conformer/
                     jobs_EWF/jobs_ci_calculations/frag_solve_*.out, the last
                     `E_cluster (SQD) = ... Ha` line, which also carries norb
  CCSD reference     ../../JCTC_2026/Reference_EWF-CCSD_Data/<conf>_Conformer/
                     SOLVR/CLUST_*/solver_frag_*.out, the last `E(CCSD) =` line

Both curves use the *same* published CCSD reference, so the reference is held
fixed and only the ext-SQD side differs between them.

The two runs differ in five respects (see ../../README.md), so the gap between
the curves is not an eigensolver-only measurement.

Only clusters present in all three sources are plotted, so the two curves rest
on an identical cluster set at every size.  The July run sends a few more
clusters through SQD than the published run published ext-SQD energies for
(folded 151 of 154, unfolded 153 of 154); those are dropped rather than
compared against nothing, and the script reports the count.

Usage:
    python plot_deltaE_vs_MO.py            # write into Documentation/Images/
    python plot_deltaE_vs_MO.py --outdir . # write here instead
    python plot_deltaE_vs_MO.py --check    # print the table, write nothing
"""

import argparse
import collections
import csv
import glob
import os
import re
import statistics
import sys

HARTREE_TO_KCAL = 627.509474

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = os.path.dirname(HERE)                      # JCTC_2026_Reproduction/
EXAMPLE = os.path.dirname(REPRO)                   # Trp-cage_Single_Point/
REPO = os.path.dirname(os.path.dirname(EXAMPLE))   # repository root

CSV_PUBLISHED = os.path.join(REPRO, "data", "cluster_ext_sqd_energies.csv")
RERUN = os.path.join(EXAMPLE, "GPU_SBD_Tight_Davidson_July_2026")
CCSD = os.path.join(EXAMPLE, "JCTC_2026", "Reference_EWF-CCSD_Data")
IMAGES = os.path.join(REPO, "Documentation", "Images")

CONFORMERS = ("Folded", "Unfolded")

LABEL_PUBLISHED = "JCTC 2026, 22, 6041"
LABEL_RERUN = "GPU SBD, tight Davidson (July 2026)"


def read_published(conformer):
    """{cluster index: stored ext-SQD energy} for one conformer."""
    out = {}
    with open(CSV_PUBLISHED) as handle:
        for row in csv.DictReader(handle):
            if row["conformer"].lower() == conformer.lower():
                out[int(row["cluster"])] = float(row["stored_ext_sqd"])
    if not out:
        sys.exit("no published rows for %s in %s" % (conformer, CSV_PUBLISHED))
    return out


def read_rerun(conformer):
    """{cluster index: (norb, energy)} for the clusters the re-run solved with SQD."""
    pattern = os.path.join(
        RERUN, "%s_Conformer" % conformer,
        "jobs_EWF", "jobs_ci_calculations", "frag_solve_*.out",
    )
    out = {}
    for path in sorted(glob.glob(pattern)):
        index = int(re.search(r"frag_solve_(\d+)\.out", path).group(1))
        text = open(path, errors="replace").read()
        norb = re.search(r"norb=(\d+)", text)
        energies = re.findall(r"E_cluster \((SQD|FCI)\) = (-?\d+\.\d+)", text)
        if norb is None or not energies:
            continue
        solver, energy = energies[-1]
        if solver == "SQD":
            out[index] = (int(norb.group(1)), float(energy))
    if not out:
        sys.exit("no re-run SQD clusters found under %s" % pattern)
    return out


def read_ccsd(conformer):
    """{cluster index: CCSD energy} from the published reference calculation."""
    pattern = os.path.join(
        CCSD, "%s_Conformer" % conformer, "SOLVR", "CLUST_*", "solver_frag_*.out",
    )
    out = {}
    for path in sorted(glob.glob(pattern)):
        index = int(re.search(r"CLUST_(\d+)", path).group(1))
        found = re.findall(r"E\(CCSD\) = (-?\d+\.\d+)",
                           open(path, errors="replace").read())
        if found:
            out[index] = float(found[-1])
    if not out:
        sys.exit("no CCSD energies found under %s" % pattern)
    return out


def collect(conformer):
    """Group both runs' deviations from CCSD by cluster size."""
    published = read_published(conformer)
    rerun = read_rerun(conformer)
    ccsd = read_ccsd(conformer)

    shared = sorted(set(published) & set(rerun) & set(ccsd))
    dropped = sorted(set(rerun) - set(published))

    groups = collections.defaultdict(lambda: ([], []))
    for index in shared:
        norb, energy = rerun[index]
        reference = ccsd[index]
        groups[norb][0].append((published[index] - reference) * HARTREE_TO_KCAL)
        groups[norb][1].append((energy - reference) * HARTREE_TO_KCAL)

    sizes = sorted(groups)
    series = {
        "sizes": sizes,
        "counts": [len(groups[n][0]) for n in sizes],
        "published_mean": [statistics.mean(groups[n][0]) for n in sizes],
        "published_std": [statistics.pstdev(groups[n][0]) for n in sizes],
        "rerun_mean": [statistics.mean(groups[n][1]) for n in sizes],
        "rerun_std": [statistics.pstdev(groups[n][1]) for n in sizes],
        "n_shared": len(shared),
        "n_rerun_sqd": len(rerun),
        "dropped": dropped,
    }
    return series


def report(conformer, series):
    print("\n=== %s: %d clusters in both runs (re-run solved %d with SQD) ==="
          % (conformer, series["n_shared"], series["n_rerun_sqd"]))
    if series["dropped"]:
        print("    not published as ext-SQD, so excluded: %s"
              % ", ".join(str(i) for i in series["dropped"]))
    print("    MO    n   published        July 2026")
    for i, norb in enumerate(series["sizes"]):
        print("    %2d  %3d   %7.2f +- %-5.2f  %7.2f +- %-5.2f" % (
            norb, series["counts"][i],
            series["published_mean"][i], series["published_std"][i],
            series["rerun_mean"][i], series["rerun_std"][i],
        ))


def plot(conformer, series, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "legend.fontsize": 11,
    })

    figure, axes = plt.subplots(figsize=(8.0, 5.0))
    axes.errorbar(
        series["sizes"], series["published_mean"], yerr=series["published_std"],
        color="red", linestyle="--", marker="^", markersize=6, capsize=3,
        linewidth=1.3, label=LABEL_PUBLISHED,
    )
    axes.errorbar(
        series["sizes"], series["rerun_mean"], yerr=series["rerun_std"],
        color="blue", linestyle="-", marker="o", markersize=6, capsize=3,
        linewidth=1.3, label=LABEL_RERUN,
    )

    axes.set_title(r"%s trp-cage: $\Delta E$ vs Molecular Orbitals" % conformer)
    axes.set_xlabel("Molecular Orbitals")
    axes.set_ylabel(r"$\Delta E_{\rm tot-frag}$ (kcal/mol)")
    axes.set_ylim(-10, 50)
    # Orbital counts are integers; let no tick land between two of them.
    axes.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    axes.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
    axes.legend(loc="upper left", frameon=True, framealpha=1.0, edgecolor="black")
    axes.tick_params(direction="in", top=True, right=True)
    figure.tight_layout()

    stem = os.path.join(outdir, "trpcage_%s_deltaE_vs_MO_avg" % conformer.lower())
    written = []
    for extension in ("png", "pdf"):
        path = "%s.%s" % (stem, extension)
        figure.savefig(path, dpi=200 if extension == "png" else None,
                       bbox_inches="tight")
        written.append(path)
    plt.close(figure)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", default=IMAGES,
                        help="where to write the figures (default: Documentation/Images/)")
    parser.add_argument("--check", action="store_true",
                        help="print the grouped table and write no files")
    arguments = parser.parse_args()

    for conformer in CONFORMERS:
        series = collect(conformer)
        report(conformer, series)
        if not arguments.check:
            for path in plot(conformer, series, arguments.outdir):
                print("    wrote %s" % os.path.relpath(path, REPO))


if __name__ == "__main__":
    main()
