#!/usr/bin/env python
"""Per published SQD cluster: which Davidson step of our rerun gives the published ext-SQD energy.

For a run_cluster.sh work root of converged runs with PUBEXT_ROUND_FCIDUMP=1 (integrals at 6
significant digits, as SBD f0b85ad, the published runs' build as the authors state, reads them; no PUBEXT_STOP_AFTER_STEPS), our
Davidson iterates are those of the published run, so the published ext-SQD energy
(ext-SQD-run.log, the RDM energy of the returned vector) should equal one Ritz value of our log to
about 1e-8 Ha: the last one if the published run converged, an earlier one if it stopped early
(consistent with f0b85ad's time check). Reads, per cluster dir <work root>/<conf>/NNN: status, check.txt,
ext-SQD-run.log and ext/sbd_solver_logfile.log. Per cluster: status, rerun - published SQD
energy, the matching step and its residual, the gap there, the next-best gap, our last step and
its energy minus the matching one, d' and augmented size match, written to the CSV; and prints a
summary with the clusters whose published value is at a step before our last.

    python step_match.py <work root> <out.csv>
"""

import csv
import glob
import io
import os
import re
import sys

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, io.UnsupportedOperation):
    pass


def main():
    work, out = sys.argv[1:3]
    rows = []
    for d in sorted(glob.glob(os.path.join(work, "*", "[0-9][0-9][0-9]"))):
        conf, nnn = d.split(os.sep)[-2:]
        st = open(os.path.join(d, "status")).read().strip() if os.path.exists(os.path.join(d, "status")) else "missing"
        r = dict(conformer=conf, cluster=int(nnn), status=st)
        try:
            ck = open(os.path.join(d, "check.txt")).read()
            sq = re.search(r"sqd\s+rerun (\S+)\s+published (\S+)", ck)
            dp = re.search(r"dprime rerun d-prime is: (\d+).*published d-prime is: (\d+)", ck)
            au = re.search(r"aug\s+rerun (\d+)\s+published (\d+)", ck)
            pub = float(re.search(r"Total energy based on augmented subspace: (\S+)",
                                  open(os.path.join(d, "ext-SQD-run.log")).read()).group(1))
            t = float(re.search(r"Time of ext-SQD step: (\S+)", open(os.path.join(d, "ext-SQD-run.log")).read()).group(1))
            steps = re.findall(r"Davidson iteration (\d+\.\d+) \(tol=(\S+)\): (\S+)",
                               open(os.path.join(d, "ext", "sbd_solver_logfile.log")).read())
        except (OSError, AttributeError) as e:
            r["note"] = f"incomplete: {type(e).__name__}"
            rows.append(r)
            continue
        if not steps:
            r["note"] = "incomplete: no Davidson step"
            rows.append(r)
            continue
        g = sorted((abs(pub - float(e)), i) for i, (_, _, e) in enumerate(steps))
        i = g[0][1]
        r.update(time_s=t, d_sqd=float(sq.group(1)) - float(sq.group(2)) if sq else "",
                 dprime_ok=dp and dp.group(1) == dp.group(2), aug_ok=au and au.group(1) == au.group(2),
                 n_steps=len(steps), match_step=steps[i][0], match_index=i + 1, match_tol=float(steps[i][1]),
                 gap=g[0][0], next_gap=g[1][0] if len(g) > 1 else "",
                 e_last_minus_match=float(steps[-1][2]) - float(steps[i][2]),
                 stopped_early=i + 1 < len(steps))
        rows.append(r)
    keys = ["conformer", "cluster", "status", "time_s", "d_sqd", "dprime_ok", "aug_ok", "n_steps", "match_step",
            "match_index", "match_tol", "gap", "next_gap", "e_last_minus_match", "stopped_early", "note"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if "gap" in r]
    print(f"clusters {len(rows)}, complete {len(ok)}, status: " +
          ", ".join(f"{s} {sum(r['status'] == s for r in rows)}" for s in sorted({r['status'] for r in rows})))
    if not ok:
        return
    sq = sorted(abs(r["d_sqd"]) for r in ok if r["d_sqd"] != "")
    print(f"|rerun - published| SQD energy: median {sq[len(sq) // 2]:.1e}, max {sq[-1]:.1e}")
    gp = sorted(r["gap"] for r in ok)
    print(f"|published ext - matching Ritz|: median {gp[len(gp) // 2]:.1e}, 90% {gp[int(0.9 * len(gp))]:.1e}, max {gp[-1]:.1e}")
    bad = [r for r in ok if not (r["dprime_ok"] and r["aug_ok"])]
    print(f"d' or augmented size differ: {len(bad)} " + " ".join(f"{r['conformer']}/{r['cluster']}" for r in bad))
    early = sorted((r for r in ok if r["stopped_early"]), key=lambda r: r["e_last_minus_match"])
    print(f"published value at a step before our last: {len(early)}")
    for r in early:
        print(f"  {r['conformer']:8s} {r['cluster']:3d}  time {r['time_s']:7.0f} s  step {r['match_step']} "
              f"({r['match_index']}/{r['n_steps']}, tol {r['match_tol']:.1e})  gap {r['gap']:.1e}  "
              f"next {r['next_gap']:.1e}  E_last - E_match {r['e_last_minus_match']:+.2e}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
