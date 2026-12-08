#!/usr/bin/env python
"""Compare the installed-package geometry optimizations against Legacy_Code/.

    python compare_geomopt.py                # all three runs
    python compare_geomopt.py EWF-FCI_SCI    # just one

Exit status: 0 every gate passed, 1 a gate failed, 2 a run is missing or
incomplete so nothing could be judged.  Writes ``geomopt_comparison.json``
next to this script.

Why two sets of thresholds
--------------------------
``EWF-FCI_SCI`` and ``Unfragmented_SCI`` are deterministic: FCI, PySCF's SCI
growth and SBD's Davidson all return the same numbers for the same input, so
a correct repackaging must retrace the legacy trajectory essentially exactly.
Those get TIGHT thresholds, and a failure there is a real regression.

``EWF-FCI_SQD`` cannot be exact and is not meant to be.  It samples fresh on
hardware and runs the upstream engine rather than the in-tree loop, so both
its quantum input and its diagonalization differ by design (see that folder's
config.yaml header).  It gets LOOSE thresholds, and a failure there is
evidence worth investigating rather than proof of a bug.

Where the loose numbers come from -- measured, not guessed:

* Legacy SCI vs legacy SQD, same molecule and same optimizer, differ by
  **1.0e-4 Ha** in final energy and **6.1e-4 A** in final geometry.  That is
  this system's observed energy-to-geometry conversion: 1e-4 Ha <-> ~6e-4 A.
* The upstream-vs-legacy engine study measured a per-batch energy scatter of
  **3.686e-04 Ha** on a comparable cluster
  (``Test_Engine_Upstream_Against_Legacy/README.md``).  Three sigma of that,
  rounded up, is the 1.0e-3 Ha energy tolerance below.
* Scaling 1.0e-3 Ha through the conversion above gives ~6e-3 A.  The
  tolerance is set at **1.0e-2 A** rather than 6e-3, because the optimizer's
  own convergence criterion is the looser constraint: ``sella.fmax = 0.1``
  eV/A is about 3.9e-3 Eh/Bohr, and against a stiff stretch (~12 eV/A^2) that
  leaves the converged geometry defined only to roughly 1e-2 A.  Demanding
  better agreement than the convergence criterion itself provides would make
  the gate fail on noise.

The step count is a HARD gate for all three.  A stochastic solver can move
the final geometry a little; it should not change how many cycles sella needs
to satisfy the same fmax, and if it does, that is worth knowing.
"""

import json
import os
import re
import sys

import numpy as np

BOHR = 0.52917721092          # Angstrom per Bohr; PySCF's value

HERE = os.path.dirname(os.path.abspath(__file__))
LEGACY = os.path.join(HERE, "Legacy_Code")

#: run name -> (workdir, trajectory prefix, deterministic?)
RUNS = {
    "EWF-FCI_SCI":      ("jobs_EWF",        "ewf_geomopt",              True),
    "EWF-FCI_SQD":      ("jobs_EWF",        "ewf_geomopt",              False),
    "Unfragmented_SCI": ("jobs_TRUEUNFRAG", "true_unfragmented_geomopt", True),
}

TIGHT = {"energy_ha": 1.0e-6, "disp_ang": 1.0e-4}
LOOSE = {"energy_ha": 1.0e-3, "disp_ang": 1.0e-2}


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------
def read_steps(run_dir, workdir):
    """``[{step, energy, grad_norm, coords_ang}]`` from ``step_*/result.json``.

    ``result.json`` is the driver's own cache of what it handed the optimizer,
    so it is the primary record -- more precise than the log, which rounds.
    ``gradient`` is in Eh/Bohr and ``coords_bohr`` in Bohr; the reported
    ``|grad|`` is the L2 norm of the whole 3N vector, which is what the
    driver's log line prints (verified against all four archived steps).
    """
    base = os.path.join(run_dir, workdir)
    if not os.path.isdir(base):
        return None
    out = []
    for name in sorted(os.listdir(base)):
        m = re.fullmatch(r"step_(\d+)", name)
        if not m:
            continue
        path = os.path.join(base, name, "result.json")
        if not os.path.isfile(path):
            # A step folder with no result.json is a step that did not finish.
            # Record it so the caller can say "incomplete" instead of
            # silently comparing a shorter trajectory.
            out.append({"step": int(m.group(1)), "incomplete": True})
            continue
        with open(path) as fh:
            d = json.load(fh)
        g = np.asarray(d["gradient"], dtype=float).reshape(-1)
        out.append({
            "step": int(m.group(1)),
            "energy": float(d["energy"]),
            "grad_norm": float(np.linalg.norm(g)),
            "coords_ang": np.asarray(d["coords_bohr"],
                                     dtype=float).reshape(-1, 3) * BOHR,
        })
    return out


def read_trajectory(run_dir, workdir, prefix):
    """``[(energy, coords_ang)]`` from the multi-XYZ trajectory, or None.

    Parsed independently of ``result.json`` on purpose: the trajectory is
    what a reader of the repository actually looks at, so if the two ever
    disagree we want to see that rather than trust one of them.
    """
    path = os.path.join(run_dir, workdir, "%s_optim.xyz" % prefix)
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        lines = [ln.rstrip("\n") for ln in fh]
    frames, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        natom = int(lines[i].strip())
        m = re.search(r"Energy\s+(-?\d+\.\d+)", lines[i + 1])
        coords = []
        for ln in lines[i + 2:i + 2 + natom]:
            parts = ln.split()
            coords.append([float(x) for x in parts[1:4]])
        frames.append((float(m.group(1)) if m else None,
                       np.asarray(coords, dtype=float)))
        i += 2 + natom
    return frames


def read_summary(run_dir):
    """``{converged, cycles, final_energy, final_grad}`` from the driver log.

    The log is the only place the optimizer's own verdict is written down:
    ``result.json`` records what each step computed, not whether sella
    declared convergence or simply ran out of ``steps``.
    """
    path = os.path.join(run_dir, "EWF-CI_Geom_Opt_HPC.log")
    if not os.path.isfile(path):
        return None
    with open(path, errors="replace") as fh:
        text = fh.read()
    tail = text[-8000:]          # the summary block is the last thing printed
    out = {}
    m = re.search(r"Converged\s+:\s*(True|False)", tail)
    if m:
        out["converged"] = (m.group(1) == "True")
    m = re.search(r"Cycles evaluated\s+:\s*(\d+)", tail)
    if m:
        out["cycles"] = int(m.group(1))
    m = re.search(r"Final .*?energy:\s*(-?\d+\.\d+)", tail)
    if m:
        out["final_energy"] = float(m.group(1))
    m = re.search(r"Final \|grad\|\s+:\s*([0-9.eE+-]+)", tail)
    if m:
        out["final_grad"] = float(m.group(1))
    return out or None


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
class Gates:
    """Collects pass/fail lines and prints them uniformly."""

    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail):
        # ok is None for "could not be compared", which is neither a pass
        # nor a failure -- saying `ok` about something unmeasured is the
        # exact defect this project has already been bitten by once.
        self.rows.append({"gate": name, "ok": ok, "detail": detail})
        tag = "ok  " if ok else ("FAIL" if ok is False else "----")
        print("  %s  %-28s %s" % (tag, name, detail))

    @property
    def failed(self):
        return any(r["ok"] is False for r in self.rows)

    @property
    def skipped(self):
        return [r["gate"] for r in self.rows if r["ok"] is None]


def compare_one(name):
    workdir, prefix, deterministic = RUNS[name]
    tol = TIGHT if deterministic else LOOSE
    new_dir = os.path.join(HERE, name)
    old_dir = os.path.join(LEGACY, name)

    print("=" * 74)
    print("%s   (%s thresholds: dE <= %.1e Ha, max displacement <= %.1e A)"
          % (name, "TIGHT" if deterministic else "LOOSE",
             tol["energy_ha"], tol["disp_ang"]))
    print("=" * 74)

    result = {"run": name, "deterministic": deterministic, "tolerances": tol}
    g = Gates()

    old_steps = read_steps(old_dir, workdir)
    new_steps = read_steps(new_dir, workdir)
    if not old_steps:
        print("  INVALID: no legacy steps under %s/%s" % (old_dir, workdir))
        return result, "invalid"
    if not new_steps:
        print("  INVALID: the new run has produced nothing yet "
              "(no %s/%s/step_*/result.json)" % (name, workdir))
        return result, "invalid"
    if any(s.get("incomplete") for s in new_steps):
        bad = [s["step"] for s in new_steps if s.get("incomplete")]
        print("  INVALID: step(s) %s have no result.json -- the new run is "
              "unfinished or failed" % bad)
        return result, "invalid"

    # --- the optimizer's own verdict ---------------------------------------
    old_sum = read_summary(old_dir) or {}
    new_sum = read_summary(new_dir) or {}
    result["legacy_summary"], result["new_summary"] = old_sum, new_sum

    if "converged" in old_sum and "converged" in new_sum:
        g.add("converged", bool(new_sum["converged"]) and
                           bool(old_sum["converged"]),
              "legacy %s, new %s" % (old_sum["converged"],
                                     new_sum["converged"]))
    else:
        g.add("converged", None, "no summary block in one of the logs")

    # Step count is hard for every run, stochastic or not.
    #
    # Counted from the step_* folders on disk, NOT from the log's "Cycles
    # evaluated" line.  An early version trusted the log and let a truncated
    # run through: the log still claimed 4 cycles while only 3 step folders
    # existed, so the gate said `ok` and the comparison silently lined step 2
    # up against step 3.  The folders are the ground truth; the log's claim
    # is then checked against them separately, because a disagreement means
    # one of the two is lying and neither should be believed quietly.
    n_old, n_new = len(old_steps), len(new_steps)
    result["cycles_legacy"], result["cycles_new"] = n_old, n_new
    result["log_cycles_legacy"] = old_sum.get("cycles")
    result["log_cycles_new"] = new_sum.get("cycles")
    g.add("step count", n_old == n_new,
          "legacy %d step folder(s), new %d" % (n_old, n_new))

    for side, n_disk, summ in (("legacy", n_old, old_sum),
                               ("new", n_new, new_sum)):
        claimed = summ.get("cycles")
        if claimed is None:
            g.add("%s log vs disk" % side, None,
                  "no 'Cycles evaluated' line in the log")
        else:
            g.add("%s log vs disk" % side, claimed == n_disk,
                  "log says %d cycle(s), %d step folder(s) on disk"
                  % (claimed, n_disk))

    # --- per-step walk ------------------------------------------------------
    # Compared step by step rather than only at the end: two trajectories can
    # arrive at the same minimum by different routes, and for a deterministic
    # solver that would itself be a defect worth seeing.
    n = min(len(old_steps), len(new_steps))
    print("\n  step | legacy E (Ha)      new E (Ha)          dE (Ha)      "
          "max disp (A)")
    print("  -----+--------------------------------------------------------"
          "-------------")
    per_step, worst_de, worst_disp = [], 0.0, 0.0
    for k in range(n):
        o, w = old_steps[k], new_steps[k]
        de = w["energy"] - o["energy"]
        disp = float(np.linalg.norm(w["coords_ang"] - o["coords_ang"],
                                    axis=1).max())
        worst_de = max(worst_de, abs(de))
        worst_disp = max(worst_disp, disp)
        per_step.append({"step": o["step"], "legacy_energy": o["energy"],
                         "new_energy": w["energy"], "delta_energy": de,
                         "max_disp_ang": disp,
                         "legacy_grad": o["grad_norm"],
                         "new_grad": w["grad_norm"]})
        print("  %4d | %18.10f %18.10f  %+.3e   %.3e"
              % (o["step"], o["energy"], w["energy"], de, disp))
    result["per_step"] = per_step
    print()

    g.add("per-step energy", worst_de <= tol["energy_ha"],
          "worst |dE| %.3e Ha over %d step(s) (limit %.1e)"
          % (worst_de, n, tol["energy_ha"]))
    g.add("per-step geometry", worst_disp <= tol["disp_ang"],
          "worst max displacement %.3e A (limit %.1e)"
          % (worst_disp, tol["disp_ang"]))

    # --- the converged structure, which is what the examples are for -------
    o, w = old_steps[-1], new_steps[-1]
    d = np.linalg.norm(w["coords_ang"] - o["coords_ang"], axis=1)
    final_de = w["energy"] - o["energy"]
    result["final"] = {
        "legacy_energy": o["energy"], "new_energy": w["energy"],
        "delta_energy": final_de,
        "max_disp_ang": float(d.max()),
        "rmsd_ang": float(np.sqrt((d ** 2).mean())),
        "legacy_grad": o["grad_norm"], "new_grad": w["grad_norm"],
    }
    g.add("final energy", abs(final_de) <= tol["energy_ha"],
          "legacy %.10f, new %.10f, d = %+.3e Ha"
          % (o["energy"], w["energy"], final_de))
    g.add("final geometry", float(d.max()) <= tol["disp_ang"],
          "max displacement %.3e A, RMSD %.3e A"
          % (d.max(), np.sqrt((d ** 2).mean())))

    # --- trajectory file, read independently of result.json ----------------
    old_traj = read_trajectory(old_dir, workdir, prefix)
    new_traj = read_trajectory(new_dir, workdir, prefix)
    if old_traj is None or new_traj is None:
        g.add("trajectory file", None,
              "%s_optim.xyz missing on %s side"
              % (prefix, "the legacy" if old_traj is None else "the new"))
    else:
        g.add("trajectory frames", len(old_traj) == len(new_traj),
              "legacy %d frame(s), new %d" % (len(old_traj), len(new_traj)))
        # Cross-check the new run's own two records against each other.  If
        # these disagree, neither comparison above means anything.
        te = new_traj[-1][0]
        if te is None:
            g.add("trajectory self-check", None,
                  "the new trajectory's last frame carries no energy comment")
        else:
            agree = abs(te - w["energy"]) <= 1.0e-9
            g.add("trajectory self-check", agree,
                  "last frame %.10f vs result.json %.10f"
                  % (te, w["energy"]))

    result["gates"] = g.rows
    if g.failed:
        return result, "fail"
    return result, "pass"


def main(argv):
    wanted = [a for a in argv[1:] if not a.startswith("-")] or list(RUNS)
    unknown = [w for w in wanted if w not in RUNS]
    if unknown:
        sys.exit("unknown run(s): %s\nknown: %s"
                 % (", ".join(unknown), ", ".join(RUNS)))

    results, verdicts = [], {}
    for name in wanted:
        res, verdict = compare_one(name)
        res["verdict"] = verdict
        results.append(res)
        verdicts[name] = verdict
        print()

    print("=" * 74)
    print("SUMMARY")
    print("=" * 74)
    for name in wanted:
        print("  %-20s %s" % (name, verdicts[name].upper()))

    out = os.path.join(HERE, "geomopt_comparison.json")
    with open(out, "w") as fh:
        json.dump({"runs": results, "verdicts": verdicts,
                   "tight": TIGHT, "loose": LOOSE}, fh, indent=2)
    print("\n  wrote %s" % out)

    if any(v == "invalid" for v in verdicts.values()):
        print("\n  VERDICT: INCOMPLETE -- at least one run has not produced "
              "comparable output yet.")
        return 2
    if any(v == "fail" for v in verdicts.values()):
        print("\n  VERDICT: FAIL -- at least one gate did not pass.  For a "
              "TIGHT run that is a regression in the packaged code; for the "
              "LOOSE SQD run, read the per-step table before concluding "
              "anything.")
        return 1
    print("\n  VERDICT: PASS -- the installed package reproduces every "
          "archived optimization within its thresholds.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
