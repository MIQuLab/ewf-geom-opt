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
TrimSQD postdates the published runs, so it reproduces no published number.
Its useful comparison is against `EWF-FCI_SQD/` on the same geometry, where the
only difference is the 23-orbital cluster's loop schedule.

That comparison has been made, and the folder now ships its output. The two
schedules are visible side by side in one run: the `norb = 16` clusters log
`batching: standard` and `upstream StandardPolicy`, taking five uniform calls
of four ~1600-dimensional subspaces, while the `norb = 23` cluster logs
`batching: trim  (norb=23 >= sqd.trim_norb_threshold=20)` and
`TrimPolicy(carryover_ratio=0.1, carryover_threshold=0.0001, trim_ratio=0.1)`,
taking ten calls that alternate four ~3450-dimensional subspaces with a single
trimmed one of ~710. Against `EWF-FCI_SQD/` the final energies differ by
2.7e-06 Ha and the Kabsch-aligned geometries by 1.4e-05 Å RMSD; against the
published SQD numbers, by 1.2e-06 Ha and 9e-06 Å. All four runs converge in
the same four cycles. The run's offset from `EWF-FCI_SCI/` — 6.0e-04 Å —
reproduces the 6.1e-04 Å that §4 quotes for SCI against SQD, so the TrimSQD
geometry sits where an SQD geometry should relative to SCI rather than
somewhere of its own.

The driver comes from an installed `ewf-geom-opt` and is launched through its
console script — there is no copy of `Source/*.py` beside any config. All four
folders ship their full output under `jobs_*/`.

> **`EWF-FCI_SQD/jobs_EWF/` is output from a superseded run.** It reproduces
> the published numbers, but it predates two changes that matter: it was
> produced against the previous, personal SBD build rather than the shared
> December 2026 deployment the inputs now point at, and `run_provenance.txt`
> shows its driver resolving inside the repository — an **editable** install,
> which is exactly what §1 says makes the packaging test void. Treat its
> numbers as a sanity check rather than as the reference.
>
> The other three carry neither defect: `run_provenance.txt` resolves the
> driver to a **non-editable** install in the `ewf-pkg` environment, and all
> ran against the shared December 2026 SBD deployment — `EWF-FCI_SQD_trimSQD`
> on 2026-12-16, `EWF-FCI_SCI` and `Unfragmented_SCI` on 2026-12-21.

All four converged in **4 cycles**:

| run | final energy (Ha) | final \|grad\| (Eh/Bohr) | cycles |
|---|---|---|---|
| `EWF-FCI_SCI` | −189.8154091065 | 1.7015e-03 | 4 |
| `EWF-FCI_SQD` | −189.8153033961 | 1.7376e-03 | 4 |
| `EWF-FCI_SQD_trimSQD` | −189.8153061260 | 1.7038e-03 | 4 |
| `Unfragmented_SCI` | −189.8134175786 | 1.9467e-03 | 4 |

## 1. Install the package on the cluster

The point of the exercise is that the run folder carries no source, so the
install has to be a **real** one. An editable install (`pip install -e .`)
points straight back at `Source/`, which would not test packaging at all.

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
   `EWF-FCI_SCI/config.yaml`, `EWF-FCI_SQD/config.yaml` and
   `EWF-FCI_SQD_trimSQD/config.yaml`; point them at
   whatever you called it. That setting is deliberately an absolute path
   rather than a bare `python` — the per-fragment workers are launched as
   `<python_executable> <driver path>`, so a bare name resolves only if the
   login shell's `PATH` already carries the env.
   `Unfragmented_SCI/config.yaml` has no such line, and should not: that mode
   has a single "fragment" and launches no per-fragment Python worker, so the
   driver's own interpreter (`sys.executable`) is already the right answer.
2. **`#SBATCH --partition`.** The shipped folders carry a mix of what each run
   actually used — `xtreme` for the two SCI runs, `defq` for `EWF-FCI_SQD`,
   and `merzk-a100` for the SBD sub-jobs in `Unfragmented_SCI/config.yaml`.
   Confirm the one you want still exists on your site before submitting; the
   parent job's partition in the submit script and the sub-job partitions in
   `config.yaml` are set independently.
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

## 4. Validation

These runs reproduce the two results the geometry-optimization paper
([arXiv:2607.16410](https://arxiv.org/abs/2607.16410)) reports for acetone.
Both are comparisons *between* runs, which is what the paper's argument rests
on — not the absolute energies, which depend on basis and solver settings.

**1. Fragmentation error** — unfragmented SCI vs EWF-(FCI,SCI). This is the
number `Unfragmented_SCI/` exists to produce:

| | ΔE (Ha) | RMSD (Å) |
|---|---|---|
| as published | +2.037e-03 | 2.090e-02 |
| these runs | +1.992e-03 | 2.087e-02 |
| agreement | 2.2% | **0.1%** |

**2. Solver comparison** — EWF-(FCI,SQD) vs EWF-(FCI,SCI):

| | ΔE (Ha) | RMSD (Å) |
|---|---|---|
| as published | +9.980e-05 | 4.899e-04 |
| these runs | +1.057e-04 | 4.403e-04 |
| agreement | 5.9% | 10.1% |

Same magnitude and same sign in both, and the ordering the argument depends on
is unchanged: the fragmentation error is **~45×** the solver difference (42.7×
as published, 47.4× here). Geometry RMSDs are Kabsch-aligned on the final
frame of each `*_optim.xyz` trajectory.

### One caveat if you re-run these

The SBD eigensolver is distributed, so its arithmetic ordering depends on the
rank layout, and `SCI_SBD` runs inherit a sensitivity that `FCI` clusters do
not have. Changing the SBD binary or the rank footprint perturbs the
**gradient** far more than the energy: a variational energy is stationary with
respect to wavefunction error and absorbs a first-order perturbation at second
order, while the nuclear gradient is built from the 1- and 2-RDMs and carries
it at first order.

Measured on `Unfragmented_SCI`, which puts 100% of its gradient through SBD:
moving from a 64-rank personal build to the 8-rank shared `build_gpu_sep` left
the step-0 energy identical to **3e-12 Ha** at the same geometry while shifting
`|grad|` by **8.7%** (9.7565e-02 → 8.9033e-02). Sella then walks a slightly
different path to a slightly different stationary point — 4.89e-03 Å RMSD and
4.97e-05 Ha away, which is well inside the optimizer's own convergence
indeterminacy (`sella.fmax` leaves the geometry defined to roughly 1e-2 Å) and
4.3× smaller than the fragmentation error above.

`EWF-FCI_SCI` is two orders of magnitude tighter, at 4.48e-05 Å, because only
4 of its 10 clusters go through SBD — the other six are below
`multi_solver.norb_threshold` and solved by FCI.

So: expect bit-level reproduction only at a fixed SBD build and footprint.
Expect the *conclusions* to hold regardless, which is what the tables above
verify.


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
exactly those and the complete output comes to **180.3 MB in 2843 files**, with
the largest single file at 8.7 MB — so the example can show what the driver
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
same place: **115 GB across 3469 files reduces to 179.8 MB in 2983 files**,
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
