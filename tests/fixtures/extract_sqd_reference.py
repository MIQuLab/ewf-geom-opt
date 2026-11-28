#!/usr/bin/env python3
"""Build the SQD regression reference from the published JCTC campaign.

Reads the archived per-cluster inputs and logs under
``Examples/Trp-cage_Single_Point/JCTC_2026/EWF-SQD_FCI_Data/`` and writes
``sqd_reference.json`` next to this script: one record per SQD-solved cluster,
carrying the settings the run used and the numbers it produced.

Why a generated file rather than a hand-written one: there are 304 clusters,
every number in the reference is already in the repository, and a reference
nobody can regenerate is a reference nobody can trust.  Re-run this after any
change to the archived campaign::

    python tests/fixtures/extract_sqd_reference.py

Read ``README.md`` in this directory before using the output -- in particular
the part about the published runs being **unseeded**, which bounds what the
reference can legitimately be compared against.
"""

import argparse
import collections
import datetime
import glob
import json
import os
import re
import sys

try:
    import yaml
except ImportError:
    sys.exit("PyYAML is required: pip install pyyaml")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CAMPAIGN = os.path.join(
    "Examples", "Trp-cage_Single_Point", "JCTC_2026", "EWF-SQD_FCI_Data")

#: Settings that decide the numerical result.  The rest of the published
#: config.yaml is site plumbing (partition, sbd_exe_path, memory_mb, the
#: monitor/submission delays) and is deliberately not carried into the
#: reference: it describes CCF, not the calculation.
PHYSICAL_KEYS = (
    "norb", "nela", "iterations", "n_batches", "samples_per_batch",
    "carryover_threshold", "dprime_cutoff", "energy_tol", "occupancies_tol",
)

# run-sqd.log, written by the callback in run-sqd.py:
#     Iteration 1
#     	Subsample 0
#     		Energy: -200.7335190121516
#     		Subspace dimension: 36000000
RE_ITERATION = re.compile(r"^Iteration (\d+)\s*$")
RE_ENERGY = re.compile(r"^\s+Energy:\s*(-?\d+\.?\d*(?:[eE][-+]?\d+)?)\s*$")
RE_DIM = re.compile(r"^\s+Subspace dimension:\s*(\d+)\s*$")
RE_LOWEST = re.compile(
    r"^Lowest total energy value:\s*(-?\d+\.?\d*(?:[eE][-+]?\d+)?)\s*$")

# ext-SQD-run.log
RE_DPRIME = re.compile(r"^d-prime is:\s*(\d+)\s+weight is:\s*([\d.eE+-]+)")
RE_AUGDIM = re.compile(r"^Augmented subspace size:\s*(\d+)")
RE_EXTENERGY = re.compile(
    r"^Total energy based on augmented subspace:\s*"
    r"(-?\d+\.?\d*(?:[eE][-+]?\d+)?)")
RE_EXTTIME = re.compile(r"^Time of ext-SQD step:\s*([\d.eE+-]+)\s*seconds")

# sum_ene.log, written by the campaign's own aggregation script
RE_TOTAL_PC = re.compile(
    r"^Total energy \(partitioned cumulant\)\s*=\s*(-?[\d.]+)")
RE_TOTAL_DEM = re.compile(
    r"^Total energy \(democratic partitioning\)\s*=\s*(-?[\d.]+)")


def parse_run_sqd_log(path):
    """Per-iteration batch energies and subspace dimensions.

    Returns a list of iterations, each ``{"energies": [...], "dims": [...],
    "lowest": float}``.  The energies already include the nuclear repulsion:
    run-sqd.py's callback adds it before printing.
    """
    iterations = []
    current = None
    with open(path) as fh:
        for line in fh:
            m = RE_ITERATION.match(line)
            if m:
                current = {"iteration": int(m.group(1)), "energies": [],
                           "dims": [], "lowest": None}
                iterations.append(current)
                continue
            if current is None:
                continue
            m = RE_ENERGY.match(line)
            if m:
                current["energies"].append(float(m.group(1)))
                continue
            m = RE_DIM.match(line)
            if m:
                current["dims"].append(int(m.group(1)))
                continue
            m = RE_LOWEST.match(line)
            if m:
                current["lowest"] = float(m.group(1))
    return iterations


def parse_ext_sqd_log(path):
    """The ext-SQD finalisation: PyCI augmentation and the final energy."""
    out = {}
    with open(path) as fh:
        for line in fh:
            m = RE_DPRIME.match(line)
            if m:
                out["d_prime"] = int(m.group(1))
                out["weight"] = float(m.group(2))
                continue
            m = RE_AUGDIM.match(line)
            if m:
                out["augmented_subspace_dim"] = int(m.group(1))
                continue
            m = RE_EXTENERGY.match(line)
            if m:
                out["total_energy_ha"] = float(m.group(1))
                continue
            m = RE_EXTTIME.match(line)
            if m:
                out["wall_seconds"] = float(m.group(1))
    return out


def parse_sum_ene_log(path):
    """The conformer-level totals the campaign reported."""
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path) as fh:
        for line in fh:
            m = RE_TOTAL_PC.match(line)
            if m:
                out["total_partitioned_cumulant_ha"] = float(m.group(1))
            m = RE_TOTAL_DEM.match(line)
            if m:
                out["total_democratic_ha"] = float(m.group(1))
    return out


def spread(values):
    """Range and sample standard deviation, as plain floats.

    This is the number a regression tolerance should be derived from.  The
    published batches within one iteration differ only by their random
    subsample, so their spread measures the method's own stochastic width --
    which is the floor on how tightly any re-run can be expected to agree.
    """
    if len(values) < 2:
        return {"range": 0.0, "stdev": 0.0, "n": len(values)}
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return {"range": max(values) - min(values), "stdev": var ** 0.5,
            "n": len(values)}


def collect(repo):
    campaign = os.path.join(repo, CAMPAIGN)
    if not os.path.isdir(campaign):
        sys.exit("archived campaign not found at %s" % campaign)

    clusters, conformers = [], {}
    pattern = os.path.join(campaign, "*_Conformer", "SOLVR_SQD", "CLUST_*")
    for cdir in sorted(glob.glob(pattern)):
        conformer = cdir.split(os.sep)[-3].replace("_Conformer", "")
        index = int(os.path.basename(cdir).split("_")[1])

        cfg_path = os.path.join(cdir, "Workflow", "config.yaml")
        run_log = os.path.join(cdir, "run-sqd.log")
        ext_log = os.path.join(cdir, "ext-SQD-run.log")
        for p in (cfg_path, run_log, ext_log):
            if not os.path.isfile(p):
                sys.exit("incomplete cluster %s: missing %s" % (cdir, p))

        cfg = yaml.safe_load(open(cfg_path))
        settings = {k: cfg.get(k) for k in PHYSICAL_KEYS}
        # The published config records only `nela`; these clusters are all
        # closed-shell, which is why one number sufficed.  Spell the pair out
        # so a consumer never has to re-derive the assumption.
        settings["nelec"] = [cfg["nela"], cfg["nela"]]

        iterations = parse_run_sqd_log(run_log)
        last = iterations[-1] if iterations else {"energies": [], "dims": []}
        ext = parse_ext_sqd_log(ext_log)

        # Compact per-iteration summary: enough to see the loop converge and
        # to derive a tolerance, without carrying all 10 batch energies per
        # iteration for 304 clusters.
        summary = [{
            "iteration": it["iteration"],
            "n_batches": len(it["energies"]),
            "min_energy_ha": min(it["energies"]) if it["energies"] else None,
            "dim_min": min(it["dims"]) if it["dims"] else None,
            "dim_max": max(it["dims"]) if it["dims"] else None,
        } for it in iterations]
        all_energies = [e for it in iterations for e in it["energies"]]
        loop_min = min(all_energies) if all_energies else None

        clusters.append({
            "conformer": conformer,
            "cluster": index,
            "path": os.path.relpath(cdir, repo),
            "settings": settings,
            "iterations_configured": cfg.get("iterations"),
            "iterations_observed": len(iterations),
            "iterations_summary": summary,
            "loop_min_energy_ha": loop_min,
            "final_iteration": {
                "energies_ha": last["energies"],
                "subspace_dims": last["dims"],
                "batch_spread_ha": spread(last["energies"]),
            },
            "ext_sqd": ext,
            # Negative means ext-SQD improved on everything the loop found.
            # It is positive for a minority of clusters, which is expected
            # rather than wrong: the augmented subspace is grown from one
            # batch's determinants, so it need not contain the batch that
            # happened to produce the lowest loop energy.
            "ext_sqd_minus_loop_min_ha": (
                None if loop_min is None or "total_energy_ha" not in ext
                else ext["total_energy_ha"] - loop_min),
            "has_inputs": {
                "fci_dump": os.path.isfile(
                    os.path.join(cdir, "Workflow", "fci_dump.txt")),
                "count_dict_xz": os.path.isfile(
                    os.path.join(cdir, "Workflow", "count_dict.txt.xz")),
            },
        })

    for conf_dir in sorted(glob.glob(os.path.join(campaign, "*_Conformer"))):
        name = os.path.basename(conf_dir).replace("_Conformer", "")
        conformers[name] = parse_sum_ene_log(
            os.path.join(conf_dir, "sum_ene.log"))

    return clusters, conformers


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--output",
                    default=os.path.join(HERE, "sqd_reference.json"))
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()

    clusters, conformers = collect(args.repo)

    doc = {
        "schema": 1,
        "generated_utc": datetime.datetime.now(
            datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_by": os.path.relpath(os.path.abspath(__file__), args.repo),
        "source": CAMPAIGN,
        "provenance": (
            "Published JCTC 2026 Trp-cage single-point campaign.  Per-cluster "
            "numbers are parsed from each cluster's own run-sqd.log and "
            "ext-SQD-run.log; settings from its Workflow/config.yaml."),
        "caveat": (
            "The published runs passed NO seed to "
            "diagonalize_fermionic_hamiltonian, so batch subsampling drew "
            "from OS entropy.  Per-batch energies and subspace dimensions are "
            "therefore NOT reproducible bit-for-bit, by construction.  See "
            "tests/fixtures/README.md."),
        "conformer_totals": conformers,
        "clusters": clusters,
    }

    with open(args.output, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=False)
        fh.write("\n")

    by_conf = collections.Counter(c["conformer"] for c in clusters)
    print("wrote %s" % args.output)
    print("  clusters: %d  (%s)" % (
        len(clusters), ", ".join("%s=%d" % kv for kv in sorted(by_conf.items()))))
    print("  norb range: %d-%d" % (
        min(c["settings"]["norb"] for c in clusters),
        max(c["settings"]["norb"] for c in clusters)))
    missing = [c["path"] for c in clusters
               if "total_energy_ha" not in c["ext_sqd"]]
    print("  clusters without a final ext-SQD energy: %d" % len(missing))
    for p in missing[:5]:
        print("    %s" % p)


if __name__ == "__main__":
    main()
