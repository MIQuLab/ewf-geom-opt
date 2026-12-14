# Geometry optimization of acetone, three ways

Three complete geometry optimizations of the **same** molecule
([`acetone.txt`](EWF-FCI_SCI/acetone.txt), `sto-3g`, sella) — so the solver
strategy is the only thing that differs between them:

| Example | `run_mode` | Cluster solver strategy |
|---|---|---|
| [`EWF-FCI_SCI/`](EWF-FCI_SCI/) | `ewf` | **Multi-solver**: FCI for clusters with `norb < 13`, `SCI_SBD` above |
| [`EWF-FCI_SQD/`](EWF-FCI_SQD/) | `ewf` | **Multi-solver**: FCI for small clusters, **`SQD`** above (upstream engine) |
| [`Unfragmented_SCI/`](Unfragmented_SCI/) | `true_unfragmented` | One `SCI_SBD` solve on the **whole** 26-orbital system |

A fourth folder, [`EWF-FCI_SQD_trimSQD/`](EWF-FCI_SQD_trimSQD/), is **not** part
of the comparison below. It demonstrates **three** solver layers in one run —
FCI (`norb < 13`), SQD (13–19) and **TrimSQD** (`norb >= 20`), split by
`sqd.trim_norb_threshold` — which on acetone comes out 6 / 3 / 1 clusters.
TrimSQD postdates the published runs, so it has no `Legacy_Code/` counterpart
and nothing to be gated against; `compare_geomopt.py` ignores it. Its useful
comparison is against `EWF-FCI_SQD/` on the same geometry, where the only
difference is the 23-orbital cluster's loop schedule.

Each folder holds **inputs only**. The driver comes from an installed
`ewf-geom-opt` and is launched through its console script. That is the
difference from [`Legacy_Code/`](Legacy_Code/), which holds the same three
runs as they were originally published — each with its own copy of
`Source/*.py` sitting next to the config, and with their full output.

## Why `Legacy_Code/` is still here

It is the reference these runs are measured against, and it is temporary.
Once the comparison below passes, `Legacy_Code/` is deleted and these three
folders become the examples.

Its runs converged in **4 cycles** each:

| run | final energy (Ha) | final \|grad\| (Eh/Bohr) | cycles |
|---|---|---|---|
| `EWF-FCI_SCI` | −189.8154046774 | 1.7631e-03 | 4 |
| `EWF-FCI_SQD` | −189.8153048811 | 1.7058e-03 | 4 |
| `Unfragmented_SCI` | −189.8133679138 | 2.6970e-03 | 4 |

## 1. Install the package on the cluster

The point of the exercise is that the run folder carries no source, so the
install has to be a **real** one. An editable install (`pip install -e .`)
points straight back at `Source/`, which would make these runs almost
identical to the legacy ones and would not test packaging at all.

```bash
# on CCF, from a checkout of the `packaging` branch -- and it must BE that
# branch: pyproject.toml does not exist on main, so a clone without
# `-b packaging` fails with "does not appear to be a Python project".
# Already cloned?  `git checkout packaging` in place; sparse config carries over.
git branch --show-current                  # expect: packaging
cd /mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization

conda create -n ewf-pkg --clone ewf        # or build the env from scratch
conda activate ewf-pkg

# CHECK FIRST: qc-pyci ships wheels for CPython 3.10-3.13 only.  Above that
# pip falls back to the sdist, which compiles nothing -- it just repackages the
# prebuilt Linux _pyci.so it carries.  That happens to work here (CCF is Linux
# x86-64) but it is luck, so verify the import below rather than the install.
python -c "import sys; print(sys.version)"

# The clone may carry the WRONG PyCI.  Until 2026-12-13 the [sqd] extra named
# `pyci`, which on PyPI is an unrelated CI server with no fullci_wfn; the one
# ext-SQD needs is theochem's, published as `qc-pyci`.  BOTH import as `pyci`,
# so having the old one installed shadows the right one.  Remove it first.
pip uninstall -y pyci                      # no-op if it was never installed

pip uninstall -y ewf-geom-opt              # in case the clone brought one along
pip install ".[sqd,sella]"                 # NOT -e

# sanity: the driver must resolve to site-packages, not to this checkout
which ewf-geom-opt
python -c "import ewf_geom_opt; print(ewf_geom_opt.driver_path())"
ewf-geom-opt --help | head -3

# sanity: the RIGHT PyCI, and Vayesta.  Both fail late and expensively if
# wrong -- ext-SQD reaches fullci_wfn only after the whole SQD loop has run.
python -c "import pyci; print('pyci OK:', pyci.fullci_wfn)"
python -c "import vayesta; print('vayesta OK:', vayesta.__version__)"
```

If that last `driver_path()` prints a path inside the repository, the install
is editable and the test is void. Each submit script re-checks this at run
time and records the answer in `run_provenance.txt`.

> **Vayesta is no longer a pip dependency** (it is not on PyPI, so naming it
> made `pip install` fail outright — see
> [`Documentation/Installation.md`](../../Documentation/Installation.md)).
> `--clone ewf` carries it over, so the path above is unaffected. Building
> the env **from scratch** now needs it installed explicitly first:
> `pip install git+https://github.com/BoothGroup/Vayesta.git`.

## 2. Update the three site-specific things

In each folder's `config.yaml` and `submit_slurm_CCF_gpu.sh`, every line that
needs attention is marked `<-- UPDATE`. There are three:

1. **The conda environment.** Every `submit_slurm_CCF_gpu.sh` names
   `.../miniforge3/envs/ewf-pkg`, and so does `slurm.python_executable` in
   `EWF-FCI_SCI/config.yaml` and `EWF-FCI_SQD/config.yaml`; point them at
   whatever you called it. That setting is deliberately an absolute path
   rather than the bare `python` the legacy configs used — the per-fragment
   workers are launched as `<python_executable> <driver path>`, and the legacy
   runs worked only because the login shell's `PATH` already carried the env.
   `Unfragmented_SCI/config.yaml` has no such line, and should not: that mode
   has a single "fragment" and launches no per-fragment Python worker, so the
   driver's own interpreter (`sys.executable`) is already the right answer.
   The legacy `Unfragmented_SCI` config did not set it either.
2. **`#SBATCH --partition`.** Set to `defq`, which is what the legacy runs
   used. Confirm it still exists; the SQD/SBD test harness currently uses
   `merzk` instead.
3. **The SBD binaries.** `sbd.sbd_exe_path_gpu` and `mpi_launcher` point into
   `/home/liz7/...`. Confirm those paths still resolve before submitting —
   nothing in the driver can tell you they are stale until a sub-job fails.

`EWF-FCI_SQD` has a fourth: it samples on hardware, so it needs
`sqd.qiskit_backend` to name a backend your account can reach, and IBM
Runtime credentials readable **from the compute node**.

## 3. Run them

```bash
cd EWF-FCI_SCI       && sbatch submit_slurm_CCF_gpu.sh
cd ../Unfragmented_SCI && sbatch submit_slurm_CCF_gpu.sh
cd ../EWF-FCI_SQD    && sbatch submit_slurm_CCF_gpu.sh
```

Each parent job orchestrates its own child jobs; nothing needs babysitting on
the login node. `--restart` passed to the submit script reaches the driver, so
a job that dies can be resumed rather than restarted:

```bash
sbatch submit_slurm_CCF_gpu.sh --restart
```

Then bring back the results and the logs:

```bash
CCF=<you>@<ccf>:/mnt/beegfs/merzk/kaliakd/<wherever you ran these>
rsync -av "$CCF/EWF-FCI_SCI/"      EWF-FCI_SCI/
rsync -av "$CCF/EWF-FCI_SQD/"      EWF-FCI_SQD/
rsync -av "$CCF/Unfragmented_SCI/" Unfragmented_SCI/
```

## 4. Compare against `Legacy_Code/`

```bash
python compare_geomopt.py                # all three
python compare_geomopt.py EWF-FCI_SCI    # one
```

Exit 0 = every gate passed, 1 = a gate failed, 2 = a run has not produced
comparable output yet. It writes `geomopt_comparison.json`.

### What it checks, and why two sets of thresholds

**`EWF-FCI_SCI` and `Unfragmented_SCI` are deterministic** — FCI, PySCF's SCI
growth and SBD's Davidson all return the same numbers for the same input. A
correct repackaging must retrace the legacy trajectory essentially exactly, so
these get **tight** thresholds (1.0e-6 Ha, 1.0e-4 Å) and a failure is a real
regression.

**`EWF-FCI_SQD` cannot be exact, by design.** It samples fresh on hardware and
runs `engine: upstream` rather than the in-tree loop that produced the legacy
numbers, so both its quantum input and its diagonalization differ on purpose
(that folder's `config.yaml` header spells this out). It gets **loose**
thresholds, and a failure there is evidence to investigate rather than proof
of a bug.

The loose numbers are measured, not guessed:

- Legacy SCI vs legacy SQD — same molecule, same optimizer, different
  approximate solver — differ by **1.0e-4 Ha** and **6.1e-4 Å**. That is this
  system's energy-to-geometry conversion: 1e-4 Ha ↔ ~6e-4 Å.
- The upstream-vs-legacy engine study measured a per-batch energy scatter of
  **3.686e-04 Ha** on a comparable cluster
  ([`../../Test_Engine_Upstream_Against_Legacy/README.md`](../../Test_Engine_Upstream_Against_Legacy/README.md)).
  Three sigma of that, rounded up, gives the **1.0e-3 Ha** energy tolerance.
- Scaling that through the conversion gives ~6e-3 Å. The tolerance is set at
  **1.0e-2 Å** because the optimizer's own criterion is looser:
  `sella.fmax = 0.1` eV/Å ≈ 3.9e-3 Eh/Bohr, which against a stiff stretch
  (~12 eV/Å²) leaves the converged geometry defined only to roughly 1e-2 Å.
  Demanding better agreement than the convergence criterion provides would
  make the gate fail on noise.

**The step count is a hard gate for all three.** A stochastic solver may move
the final geometry slightly; it should not change how many cycles sella needs
to meet the same `fmax`, and if it does, that is worth knowing.

The step count is counted from the `step_*` folders on disk, not from the
log's `Cycles evaluated` line, and the two are then cross-checked against each
other. An earlier version of the script trusted the log and let a truncated
run pass: the log still claimed 4 cycles while only 3 step folders existed, so
the gate said `ok` and the comparison silently lined step 2 up against step 3.

Every gate was verified to fail on the defect it is written for — wrong energy
at both thresholds, displaced coordinate, truncated run, log disagreeing with
disk, `Converged: False` — and to report `----` rather than `ok` when a log or
trajectory is missing.

## One thing to expect in the SQD log

`prune_scratch: aggressive` prunes in two stages under the upstream engine,
and the run prints a line saying so. Restart on that engine *replays*
qiskit-addon-sqd's loop, so while the loop is still running every batch's
wavefunction has to stay on disk. Tier 1 (the regenerated determinant inputs
and the SBD outputs nothing reads back) is therefore removed after each call,
while Tier 2 (the per-batch `matrixformwf.txt`) waits until the loop finishes
and its result has been written to `upstream_loop_complete.json`. From that
point a restart returns the recorded result instead of replaying, so the
wavefunctions are no longer needed and go.

What that means when reading the log: scratch usage grows through a cluster's
SQD loop and then drops sharply at the end of it, rather than shrinking
steadily. A job that dies mid-loop keeps its scratch and is still replayable;
only a completed loop is pruned hard. The pruning step refuses to run if the
record is missing or half-written, and says so, so an unexpected
`NOT pruning ...` line means the record did not land — not that the result is
suspect.

## What gets committed back

Inputs, the driver log, `run_provenance.txt`, the trajectory `.xyz`, and each
step's `result.json` / `geometry.txt`. Not the per-fragment `frag_*.out/err`
or the SBD scratch: the legacy folders carry those and come to 528 MB for the
three, which is not what a public example should cost. Everything needed to
re-run and to check the result is still here.
