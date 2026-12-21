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

That comparison has been made, and the folder now ships its output. The two
schedules are visible side by side in one run: the `norb = 16` clusters log
`batching: standard` and `upstream StandardPolicy`, taking five uniform calls
of four ~1600-dimensional subspaces, while the `norb = 23` cluster logs
`batching: trim  (norb=23 >= sqd.trim_norb_threshold=20)` and
`TrimPolicy(carryover_ratio=0.1, carryover_threshold=0.0001, trim_ratio=0.1)`,
taking ten calls that alternate four ~3450-dimensional subspaces with a single
trimmed one of ~710. Against `EWF-FCI_SQD/` the final energies differ by
2.7e-06 Ha and the Kabsch-aligned geometries by 1.4e-05 Å RMSD; against
`Legacy_Code/EWF-FCI_SQD/`, by 1.2e-06 Ha and 9e-06 Å. Both sit three orders
of magnitude inside the loose thresholds `compare_geomopt.py` documents, and
all four runs converge in the same four cycles. The run's offset from
`Legacy_Code/EWF-FCI_SCI/` — 6.0e-04 Å — reproduces the 6.1e-04 Å that the
same header quotes for legacy SCI against legacy SQD, so the TrimSQD geometry
sits where an SQD geometry should relative to SCI rather than somewhere of its
own.

The driver comes from an installed `ewf-geom-opt` and is launched through its
console script. That is the difference from [`Legacy_Code/`](Legacy_Code/),
which holds the same three runs as they were originally published — each with
its own copy of `Source/*.py` sitting next to the config, and with their full
output.

> **`EWF-FCI_SQD/jobs_EWF/` is output from a superseded run.** It reproduced
> `Legacy_Code/` and `compare_geomopt.py` passes on it, but it predates two
> changes that matter: it was produced against the previous, personal SBD
> build rather than the shared December 2026 deployment the inputs now point
> at, and `run_provenance.txt` shows its driver resolving inside the
> repository — an **editable** install, which is exactly what §1 says makes
> the packaging test void. Treat its numbers as a sanity check, not as the
> gate. It is replaced by the re-run.
>
> `EWF-FCI_SQD_trimSQD/jobs_EWF/` carries neither defect and is the current
> reference: its `run_provenance.txt` resolves the driver to a **non-editable**
> install in the `ewf-pkg` environment, and it ran against the shared December
> 2026 SBD deployment. `EWF-FCI_SCI/` and `Unfragmented_SCI/` now ship their
> re-runs too, both from the same non-editable install on 2026-12-21 — but
> read **[Why the two SCI gates fail](#why-the-two-sci-gates-fail)** before
> using `compare_geomopt.py`'s verdict on them.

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
3. **The SBD binaries.** All four folders now point at MIQuLab's **shared**
   December 2026 deployment under `/mnt/isilon/w_ccls/merzklab/Softwares` —
   `sbd/build_cpu/...` and `sbd/build_gpu_sep/...` for the two `diag` builds,
   and `miniforge3/envs/sbd/bin/mpirun` for the launcher, with the whole
   toolchain (MPICH, OpenBLAS) in that one conda environment. Confirm the
   three paths resolve before submitting — nothing in the driver can tell you
   they are stale until a sub-job fails. [`Documentation/INSTALL_SBD.md`](../../Documentation/INSTALL_SBD.md)
   documents the build and every setting it needs.

   Three of those settings are not free parameters, and the configs here carry
   them already: `mpi_flavor: mpich` (MPICH/hydra rejects OpenMPI's `-x`),
   `sbd_omp_threads: 2` or more (the GPU build aborts on 1), and an explicit
   `adet`/`bdet`/`task` split whose **product equals the rank count**
   (`gpus_per_batch × cpus_per_gpu` — 2/2/2 here for 8 ranks, 4/4/4 for 64).
   SBD's own default split segfaults the `mem:separate` GPU build, so the
   driver now refuses to build a GPU command whose product does not match,
   rather than letting the sub-job crash. The generated preamble also drops
   the old `cuda12.3` module load, which is itself one of the documented ways
   to break this build.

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

### Why the two SCI gates fail

As shipped, `compare_geomopt.py` reports:

```
EWF-FCI_SCI          FAIL     (energy gates only; both geometry gates pass)
EWF-FCI_SQD          PASS
Unfragmented_SCI     FAIL     (all four energy and geometry gates)
```

**This is not a regression in the packaged code, and the thresholds are not
wrong.** The tight gates rest on one premise, stated above: the solvers
"return the same numbers *for the same input*". The input is no longer the
same. The legacy runs and these re-runs differ in three environment choices
that the packaging work did not touch:

| | legacy | re-run |
|---|---|---|
| SBD GPU binary | `…/Zhen/sbd-main/apps/test/diag` (personal build, not `mem:separate`) | `…/sbd/build_gpu_sep/…/diag` (shared Dec 2026 deployment) |
| footprint | 4 GPUs × 16 = **64 ranks** | 1 GPU × 8 = **8 ranks** |
| `sbd_omp_threads` | 1 | 2 |
| effective `h_comm_size` | 64 (the split flags were never passed) | 1 (`2/2/2`, now passed — commit `9c37004a`) |

Every one of those changes how the Hamiltonian is distributed and therefore the
order of floating-point summation inside SBD's distributed Davidson. The
method, the cutoff and the RDM path are identical: `sci_select_cutoff: 1.0e-3`,
`rdm_from_sbd: true` and `rdm_warm_start: true` in all four configs.

**The direct evidence that the code itself reproduces legacy** is step 0 of
`Unfragmented_SCI`. Same geometry, same everything the driver controls:

```
step 0   legacy E = -189.8066785223 Ha      new E = -189.8066785223 Ha
         ΔE = -3.07e-12 Ha
```

Twelve digits. What differs at that same step is the **gradient**:

```
step 0   legacy |grad| = 9.7565e-02         new |grad| = 8.9033e-02
```

8.7% apart, from an energy that agrees to 3e-12. That asymmetry is expected
rather than alarming: a variational energy is *stationary* with respect to
wavefunction error, so a first-order error in the wavefunction shows up only at
second order in `E`. The nuclear gradient is built from the 1- and 2-RDMs,
which carry that error at **first** order. A perturbation far too small to move
the energy moves the gradient by percent, sella takes a different first step,
and the two trajectories separate — each converging to its own nearby
stationary point.

That also explains the difference between the two runs. `Unfragmented_SCI`
sends **100%** of its gradient through SBD — one `SCI_SBD` solve on the whole
system. `EWF-FCI_SCI` sends only **4 of its 10 clusters** through SBD; the
other six are below `norb < 13` and solved by FCI, which is binary- and
layout-independent. So its gradients agree to ~3e-5 relative, its geometry
gates both pass, and only the energy gates miss — by 8.3e-6 Ha against a
1.0e-6 Ha threshold.

Both re-runs converge in the same four cycles as legacy, and both land at a
*slightly lower* energy than legacy did (−4.4e-6 Ha for `EWF-FCI_SCI`,
−5.0e-5 Ha for `Unfragmented_SCI`), which is what finding a marginally better
stationary point looks like.

### How big is the geometry difference, really?

Small — and that is what decides whether any of the above matters. Final
geometries, Kabsch-aligned, against the physical effects these runs exist to
measure:

| comparison | RMSD (Å) | max atom disp (Å) | ΔE (Ha) |
|---|---|---|---|
| `EWF-FCI_SQD` new vs legacy | 1.22e-05 | 1.88e-05 | +1.48e-06 |
| `EWF-FCI_SCI` new vs legacy | 4.48e-05 | 5.99e-05 | −4.43e-06 |
| **`Unfragmented_SCI` new vs legacy** | **4.89e-03** | **6.36e-03** | **−4.97e-05** |
| *scale: solver effect* — legacy SCI vs legacy SQD, both EWF | 4.90e-04 | 6.08e-04 | −9.98e-05 |
| *scale: fragmentation error* — legacy unfragmented vs legacy EWF-SCI | 2.09e-02 | 2.62e-02 | +2.04e-03 |

The bottom row is the number `Unfragmented_SCI` exists to produce: the
embedding error, **2.09e-02 Å**. The re-run's scatter against legacy,
4.89e-03 Å, is **4.3× smaller than that**, so the example still measures what
it is for. It is also inside the optimizer's own indeterminacy — `sella.fmax`
leaves the converged geometry defined only to roughly 1e-2 Å — and inside the
1.0e-2 Å loose threshold this file already accepts for the stochastic SQD run.

In chemical terms the whole difference is two C–C bonds moving by 1.8 mÅ and
the C=O bond by 0.5 mÅ:

```
           new        legacy      diff
 O0-C1     1.26662    1.26711   -4.9e-04     C=O
 C1-C2     1.56998    1.56818   +1.8e-03     C-C
 C1-C3     1.56998    1.56818   +1.8e-03     C-C
 C2-H4     1.10871    1.10899   -2.9e-04     C-H  (all six C-H within 3e-04)
```

The one real limitation: 4.89e-03 Å is about **10× the solver effect**
(4.90e-04 Å). So this re-run of `Unfragmented_SCI` cannot be used to resolve
geometry differences at the SCI-vs-SQD scale — only the fragmentation-scale
question it was built for. `EWF-FCI_SCI`, at 4.48e-05 Å, is an order of
magnitude *below* the solver effect and carries no such caveat.

### The two physical conclusions are reproduced

The gates above compare each run against *its own* legacy twin. The questions
the paper actually asks are comparisons *between* runs — and those are
reproduced, which is the acceptance evidence that matters:

**1. Fragmentation error** — unfragmented SCI vs EWF-(FCI,SCI):

| | ΔE (Ha) | RMSD (Å) |
|---|---|---|
| legacy (as published) | +2.037e-03 | 2.090e-02 |
| re-run | +1.992e-03 | 2.087e-02 |
| agreement | 2.2% | **0.1%** |

**2. Solver comparison** — EWF-(FCI,SQD) vs EWF-(FCI,SCI):

| | ΔE (Ha) | RMSD (Å) |
|---|---|---|
| legacy (as published) | +9.980e-05 | 4.899e-04 |
| re-run | +1.057e-04 | 4.403e-04 |
| agreement | 5.9% | 10.1% |

Same magnitude and same sign in both, and the ordering that the paper rests on
is unchanged: the fragmentation error is ~45× the solver difference (42.7× in
legacy, 47.4× in the re-run). The one figure that moved more than the rest is
the fragmentation comparison's *max* atom displacement, 2.62e-02 → 3.08e-02 Å
(+18%), while its RMSD held to 0.1% — a single atom, not a shift of the
structure.

So although `compare_geomopt.py` reports `FAIL` on the two SCI runs for the
reasons above, **both conclusions the examples exist to support survive the
repackaging intact.**

**What this means for the packaging gate.** A tight trajectory comparison is
only meaningful across an unchanged eigensolver, and these two re-runs did not
have one. The gate's tight thresholds are therefore mis-specified for
SBD-dependent runs rather than being evidence against the packaging: the
packaged code reproduces legacy to 3e-12 Ha at identical input, and the
resulting geometries agree far inside the scientific question. Two ways to make
the verdict mean something again, in order of effort:

1. Re-run the two SCI examples at the legacy footprint — `gpus_per_batch: 4`,
   `cpus_per_gpu: 16`, split `4/4/4`, `sbd_omp_threads: 1`. This removes the
   rank-layout variable and leaves only the binary, and is the only way to
   recover a genuinely tight comparison.
2. Treat any run whose gradient passes through SBD as non-deterministic across
   a change of SBD build or footprint, and gate it at the loose thresholds
   (1.0e-3 Ha, 1.0e-2 Å) that `EWF-FCI_SQD` already uses. `EWF-FCI_SCI` then
   passes every gate. `Unfragmented_SCI` passes both **final** gates
   (4.97e-05 Ha, 6.36e-03 Å) but still fails the two **per-step** ones, where
   step 1 is off by 1.35e-03 Ha and 4.44e-02 Å — the trajectories wander apart
   in the middle and come back together at the end. Whether a mid-path gate is
   meaningful at all for a run whose first gradient legitimately differs is
   itself the question option 2 has to answer.

The thresholds have deliberately **not** been changed in the script; option 2
is a decision about what the gate should assert, not something to slip in
alongside a data import.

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

**This example ran `prune_scratch: safe`,** not `aggressive`, so the shipped
log carries no pruning lines at all and the run kept every batch wavefunction
on disk — 183 GB of it. That is the deliberate choice here: the point of the
folder is to show the full output, and the next section says what of it could
not come along.

## What gets committed back

**Everything except four file patterns.** A run of `EWF-FCI_SQD` writes 183 GB
across 3289 files, but 99.9% of that is four kinds of wavefunction dump. Drop
exactly those and the complete output comes to **189 MB in 2839 files**, with
the largest single file at 9.1 MB — so the example can show what the driver
actually produces rather than a summary of it.

What is left out, and what it held:

| pattern | n | size | what it is |
|---|---|---|---|
| `sqd_scratch_*/upstream_call_*/batch_*/matrixformwf.txt` | 320 | 143.5 GB | the SBD wavefunction for one batch of one `qiskit-addon-sqd` iteration; up to ~1 GB each |
| `sqd_scratch_*/ext_sqd_iter/matrixformwf.txt` | 16 | 14.1 GB | the same for the final ext-SQD solve, on the PyCI-augmented subspace; up to ~3 GB each |
| `sqd_scratch_*/*_for_lowest_energy_batch.txt` | 96 | 24.7 GB | the winning batch's CI vector and its alpha/beta addresses, plain and `extSQD_`-prefixed; 0.5-1.1 GB each |
| `sqd_scratch_*/upstream_loop_best.npz` | 16 | 1.0 GB | the restart payload for the upstream loop — occupancies and the best CI vector; 63-172 MB each |

All four are **solver state, not results**: nothing downstream reads them back
once the run has finished, and every number in the log and in `result.json` is
derived from them before they are dropped. `upstream_loop_complete.json`
records the per-iteration energies and subspace dimensions that the `.npz`
array file accompanies, so the loop's history survives without it.

`matrixformwf.txt` and `*.npz` stay in [`.gitignore`](../../.gitignore)
repo-wide, which is deliberate: `upstream_loop_best.npz` is the only artifact
here that GitHub would actually refuse (its 100 MB hard limit), so an
over-broad `rsync` followed by `git add` cannot commit it by accident. The
HDF5, `.chk` and `.npy` artifacts are un-ignored for these folders
specifically — see the note in `.gitignore` — so they need no `git add -f`.

The one thing to cull by hand after an `rsync -a` is `vlog.txt`, Vayesta's own
log; it is gitignored repo-wide and no example tracks it.

`EWF-FCI_SQD_trimSQD` was pulled with the same four patterns and lands in the
same place: **115 GB across 3469 files reduces to 188.5 MB in 2979 files**,
largest file 8.7 MB. The proportions are if anything more extreme there — one
`ext_sqd_iter/matrixformwf.txt` alone is 3.1 GB, because the trimmed cluster
has 23 orbitals — which is the clearest argument that these four patterns are
the right cut.

**The two SCI runs needed only one of the four patterns.** `SCI_SBD` has no
batch loop and no upstream restart payload, so it writes neither
`*_for_lowest_energy_batch.txt` nor `upstream_loop_best.npz`; all of its bulk
is `sci_sbd_scratch_*/iter_*/matrixformwf.txt`.

| run | as produced | committed | dropped | largest kept |
|---|---|---|---|---|
| `EWF-FCI_SCI` | 2.52 GB / 1517 files | **188.9 MB / 1451 files** | 64 × `matrixformwf.txt` = 2.33 GB | 8.7 MB (`rdm/2pRDM.txt`) |
| `Unfragmented_SCI` | 7.45 GB / 297 files | **312.5 MB / 279 files** | 16 × `matrixformwf.txt` = 7.14 GB | 15.9 MB (`sci_converged_wf000003`) |

`Unfragmented_SCI` is the heaviest committed example per file because one
whole-system solve carries a much larger determinant space than any single
cluster: its four `sci_converged_wf*` wavefunctions are ~16 MB each per step,
against 0.9 MB each in the FCIDUMP examples. Those are kept — they are the
converged SCI wavefunction, and nothing else in the tree records it once
`matrixformwf.txt` is dropped — but they are binary and do not compress, so
they are the first thing to reconsider if these folders ever need to shrink.

### What the output tree looks like

```
EWF-FCI_SQD/
├── EWF-CI_Geom_Opt_HPC.log      the driver log for the whole run
├── run_provenance.txt           which install, driver and interpreter actually ran
├── config.yaml                  ┐
├── CCF_HPC_settings.yaml        │ inputs
├── submit_slurm_CCF_gpu.sh      │
├── acetone.txt                  ┘
└── jobs_EWF/
    ├── ewf_geomopt_optim.xyz    the trajectory, one frame per optimizer cycle
    └── step_000 … step_003/     one folder per cycle
        ├── geometry.txt         the geometry this cycle was evaluated at
        ├── result.json          energy, full gradient, coordinates in bohr
        ├── config.yaml          the config as the driver resolved it for this step
        ├── hf.chk, hf_npy/      the mean-field solution: PySCF checkpoint, plus
        │                        fock/hcore/ovlp/veff as .npy for the workers
        ├── cluster_000-009.h5   per-fragment cluster Hamiltonian handed to the
        │                        solver (c_frag, c_cluster, fock, heff, eris)
        ├── rdm_000-009.h5       what came back: dm1, dm2 and the cluster basis
        ├── jobs_fragments_production/   frag_dump_N.{sh,out,err,status} and
        │                                .resource.jsonl, one per fragment
        ├── jobs_ci_calculations/        frag_solve_N.* likewise
        └── sqd_scratch_000-003/  one per SQD fragment — 4 of the 10 clusters
            ├── circuit_metadata.json    norb/nelec, qubit counts, depth, gate
            │                            counts, backend, IBM job id, shots
            ├── logical_circuit.qpy      the LUCJ circuit before transpilation
            ├── isa_circuit.qpy          the ISA circuit actually submitted
            ├── count_dict.txt           the measured bitstrings and their counts
            ├── qpu_usage.json           backend, job id, queue/wall seconds,
            │                            QPU charge time, resource units
            ├── fci_dump.txt             the Hamiltonian the subspaces are solved in
            ├── upstream_call_0001-0005/ one per qiskit-addon-sqd iteration
            │   ├── subspace_fingerprint.json  sha256 and per-batch dimensions
            │   └── batch_0-3/           one SBD solve each: sbd_solver_logfile.log,
            │                            resource_probe.jsonl, slurm_job_id.txt,
            │                            slurm.out/err, sbd_job.status
            ├── upstream_loop_complete.json  every iteration's four batch energies
            │                                and subspace dimensions; the restart record
            └── ext_sqd_iter/            the final PyCI-augmented ext-SQD solve
                ├── AlphaDets.txt, BetaDets.txt   the determinant basis
                ├── 1pRDM.txt, 2pRDM.txt          what the cluster energy is built from
                └── sbd_job.sh, sbd_solver_logfile.log, resource_probe.jsonl,
                    resource_peak.json   peak VRAM and host RSS for the solve
```

The other examples write the same tree with a different scratch layer:
`EWF-FCI_SCI` has `sci_sbd_scratch_000-002` where this one has `sqd_scratch_*`
(and no `.qpy`, `count_dict.txt` or `qpu_usage.json`, since nothing is
sampled). `Unfragmented_SCI` writes to `jobs_TRUEUNFRAG/` rather than
`jobs_EWF/` and has neither `cluster_*.h5` nor `rdm_*.h5`: one fragment, one
`sci_sbd_scratch_000`, no per-fragment worker jobs.
