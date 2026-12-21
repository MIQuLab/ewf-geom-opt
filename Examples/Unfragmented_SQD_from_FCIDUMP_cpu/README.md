# Unfragmented SQD from a FCIDUMP

An unfragmented single-point energy on **ethane / STO-3G**, where the Hamiltonian
is not derived from a geometry but read from an existing **FCIDUMP**, and solved
with **SQD** (sample-based quantum diagonalization).

This is the worked example for `calculation.run_mode: fcidump`. Every other run
in [`../Geometry_Optimization_Runs/`](../Geometry_Optimization_Runs/) starts the
same way — read coordinates, build `gto.Mole`, run RHF, derive the cluster
Hamiltonian from the resulting MOs. That chain is not always available: a
collaborator or a third-party code sometimes supplies a FCIDUMP and nothing
else. This example starts from that file.

| | |
|---|---|
| `run_mode` | `fcidump` |
| `run_task` | `energy` (the only task this mode supports — see below) |
| Solver | `SQD` on CPU (`proc_type: 0`, 96 MPI ranks per batch) |
| System | ethane, STO-3G, **16 orbitals / 18 electrons**, unfragmented |
| CI space | 1.31 × 10⁸ determinants (`C(16,9)²`) |
| LUCJ qubits | 32 |

---

## Files

| File | Role |
|---|---|
| [`ethane_sto3g.fcidump`](ethane_sto3g.fcidump) | **The input.** The complete 16-orbital Hamiltonian in the canonical RHF MO basis (784 KB) |
| [`ethane.txt`](ethane.txt) | The geometry the dump was made at. **Not read by the run** — kept so the dump is reproducible |
| [`make_fcidump.py`](make_fcidump.py) | Regenerates the dump and the reference energies. This script *is* the third party, written down |
| [`reference_energies.json`](reference_energies.json) | RHF / MP2 / CCSD / CCSD(T) / exact FCI at this geometry |
| [`config.yaml`](config.yaml) | Emitted by `calculation_setup.py`, unedited |
| [`CCF_HPC_settings.yaml`](CCF_HPC_settings.yaml) | The site definition it was rendered from |
| [`submit_slurm_CCF_cpu.sh`](submit_slurm_CCF_cpu.sh) | Driver submission script |
| [`run_provenance.txt`](run_provenance.txt) | Written by the submit script: which install, driver and SBD binaries actually ran |

**This folder carries no source.** The driver comes from an installed
`ewf-geom-opt` and is launched through its `ewf-geom-opt` console script, which
is what the submit script does. That is deliberate: the earlier
[`../Unfragmented_SQD_from_FCIDUMP_Legacy/`](../Unfragmented_SQD_from_FCIDUMP_Legacy/)
kept a copy of every `Source/*.py` beside its config, and a copy is a second
version of the driver that drifts silently from the first. Install the package
instead — see [Installation](../../Documentation/Installation.md).

---

## The geometry, and why this one

[`ethane.txt`](ethane.txt) is the final frame of
[`../Geometry_Optimization_Results/ethane/ewf_geomopt_optim_SCI-SBD_unfragmented.xyz`](../Geometry_Optimization_Results/ethane/ewf_geomopt_optim_SCI-SBD_unfragmented.xyz)
— the **unfragmented** SCI-SBD optimization (C–C = 1.5634 Å, reported
`Energy -78.4537718655 Ha`).

That folder also holds two *fragmented* trajectories (`_SQD.xyz` and
`_SCI-SBD.xyz`). The unfragmented one is used deliberately: this example is an
unfragmented single point, so taking an unfragmented-optimized geometry means
the energy is not sitting on top of inherited fragmentation error from the
geometry as well. The fragmented EWF-SQD frame has C–C = 1.5454 Å — 0.018 Å
shorter — which is the fragmentation error in the geometry, and it would
propagate silently into any single point built on it.

---

## Reference energies

All at the same geometry and basis, so they are directly comparable. Produced by
`python make_fcidump.py --with-fci`.

| Method | Energy (Ha) | vs FCI (mHa) | Notes |
|---|---|---|---|
| `E_nuc` | `41.4504486310` | — | this is the dump's `ECORE` |
| RHF | `-78.3027926271` | `+152.546` | also the dump's **reference determinant** — the driver prints it and it matches to the last digit |
| MP2 | `-78.4139735280` | `+41.365` | |
| CCSD | `-78.4544949346` | `+0.844` | |
| CCSD(T) | `-78.4550511852` | `+0.287` | brackets FCI from the single-reference side |
| **FCI (exact)** | **`-78.4553385641`** | `0` | **the answer SQD is converging toward** |

Correlation energy is `-0.1525459369` Ha. The FCI solve took 415 s over
1.31 × 10⁸ determinants, peaking around 22 GiB.

**FCI is the number that matters here.** SQD diagonalizes a *sampled subspace* of
the full CI space, so its result approaches the exact FCI energy as the sampled
subspace grows. Without the FCI value an SQD energy has nothing to be measured
against; with it, the gap to FCI is exactly the subspace-truncation error. The
ordering above is the expected one — every approximate method lies above the
variational FCI result, with CCSD(T) closest.

For scale: the unfragmented SCI-SBD trajectory's own reported final energy
(`-78.4537718655`) is **1.567 mHa above FCI**, because it is a *selected-CI*
approximation rather than the exact value. It is useful as the energy that
produced this geometry, not as an accuracy reference.

---

## Running it

```bash
sbatch submit_slurm_CCF_cpu.sh
```

`run_provenance.txt` is written first; check that its `install` line points
into site-packages and that the three SBD paths resolve before letting the job
submit anything.

Output lands in **`jobs_FCIDUMP/`** — the driver forces a mode-specific marker
into the workdir name, so an FCIDUMP run can never overwrite a `jobs_EWF/` or
`jobs_TRUEUNFRAG/` tree from the same base config.

### Before you run

| Check | Why |
|---|---|
| `sqd.sbd_exe_path_gpu`, `mpi_launcher`, `sqd.slurm.preamble` | Rendered from the CCF site definition; they are paths on *that* cluster |
| `sqd.slurm.sbatch.partition` | `merzk-a100` here |
| `sqd.slurm.sbatch.extra.exclude` | Ships as `m003` (the CCF node that fails `mpirun`). Set this to whichever node is faulty at your site |
| The quantum-sampling source | See the next section — the shipped config samples live, which needs IBM credentials on the compute node |

---

## Three ways to supply the quantum samples

SQD needs measured bitstring counts. The shipped `config.yaml` requests live
sampling, but all three routes work from a FCIDUMP:

**1. Sample live (what ships).** Needs `qiskit-ibm-runtime`, `ffsim` and an IBM
Quantum account in the compute-node environment.

```yaml
sqd:
  sample_on_the_fly: true
  qiskit_backend: ibm_cleveland
  default_shots: 100000
```

**2. Reuse a `count_dict.txt` you already hold.** No circuit is built and no
QPU is touched — the sample is copied into the scratch directory and used as-is.
This is the route for a sample collected earlier, or handed over with the dump.

```yaml
sqd:
  sample_on_the_fly: false
  count_dict_path: /path/to/count_dict.txt
```

**3. Resume a run whose sampling already finished.**

```bash
sbatch submit_slurm_CCF_cpu.sh --restart
```

`calculation.restart` (or `--restart`) reuses the `count_dict.txt` already in
`jobs_FCIDUMP/sqd_scratch_000/` rather than drawing a fresh sample, so a killed
run does not spend another IBM Runtime job on the same Hamiltonian. No
`count_dict_path` is needed for this.

Routes 2 and 3 previously failed for **any** cluster without a Vayesta HDF5
dump — both unfragmented run modes as well as `fcidump` — because the sampler
always tried to convert a cluster dump that does not exist in those modes. It
now uses the FCIDUMP the solver has already written from the cluster integrals,
and refuses with a clear message when neither is available.

---

## What the run prints

`run_mode: fcidump` solves one Hamiltonian, which makes it the tool for
examining *how* SQD behaves rather than only what it returns. So unlike the
fragmented runs it reports the full batch detail — `sqd.report_batches: true`
in the config, which is the default for this mode.

Per iteration, every batch's energy and subspace dimension, then the lowest:

```
[SQD] iteration 3/5: 4 batch(es)
        Subsample 0
                Energy: -78.45533856406823
                Subspace dimension: 15944049
        Subsample 1
                Energy: -78.45521133442100
                Subspace dimension: 15936064
        ...
Lowest energy batch index: 0
Lowest total energy value: -78.45533856406823
```

`Subsample` is the batch index, 0-based, matching the `batch_<NNN>/`
directories and the "Lowest energy batch index" line. Energies print at full
float precision on purpose: batch-to-batch differences often live in the last
digits.

Then one consolidated table at the end, read back from the
`iter_*/iteration_summary.json` records — so it reads the same whether the run
went straight through or resumed from a restart:

```
[fcidump] SQD batch history (jobs_FCIDUMP/sqd_scratch_000)
  iter  batches          lowest E (Ha)   best batch      dim(best)  spread (mHa)
  ------------------------------------------------------------------------------
     1        4       -78.454300000000            3        1006009      0.300000
     2        4       -78.455200000000            3        1006009      0.300000
  lowest over all iterations: -78.455200000000 Ha (iteration 2, batch 3)
```

**`spread` is the column to watch** — the energy range across one iteration's
batches, i.e. how much the answer depends on which sample was drawn. If it
stays large while the lowest energy stops moving, the result is still
sampling-limited rather than converged, which the lowest energy alone does not
tell you. Against the exact `-78.4553385641` above, both the gap to FCI and the
spread are directly readable.

This reporting is off in every other run mode: a fragmented protein single
point would emit `n_fragments × iterations × n_batches` of these blocks and bury
the log. `sqd.report_batches` overrides the default either way.

---

## What this mode cannot do

A FCIDUMP is a complete second-quantized Hamiltonian and nothing more. The
cluster solvers need exactly that — they read only `norb`, `nocc`, `heff` and
`eris` — but everything around the solve needs a molecule:

- **Energy only.** `run_task: geomopt` and `gradient` are refused by name. There
  are no nuclear coordinates to differentiate with respect to, so no gradient
  exists; `--task gradient` is rejected too, not just the config key.
- **No fragmentation.** IAO/DMET fragments are defined by atoms and AO shells,
  neither of which survives into a FCIDUMP.
- **Closed shell only.** A dump with `MS2 ≠ 0`, an odd electron count, or
  separate α/β blocks (`IUHF`/`UHF`) is refused up front.
- **`ORBSYM`/`ISYM` are ignored.** The solvers here do not use point-group
  symmetry, so the result is the lowest state of the full space.

### The orbital order is the reference determinant

The one trap worth knowing. SQD — like SCI and SCI_SBD — starts from the
determinant occupying the **first `NELEC/2` orbitals as listed in the file**. The
dump here is in canonical RHF order, so that determinant is the Hartree–Fock one
and the driver reports:

```
[fcidump]   reference determinant (orbitals 0..8 doubly occupied):
[fcidump]     E_elec = -119.7532412581 Ha   E_total = -78.3027926271 Ha
[fcidump]   orbital order: aufbau for this Hamiltonian -- no single occupied/virtual
[fcidump]     swap lowers the reference determinant.
```

`E_total` there equals RHF to the last digit — a free check that the dump was
read correctly. A dump of localized or natural orbitals would *not* be in aufbau
order, and the driver warns and names the orbitals and the energy gain rather
than silently reordering them. See
[`../../Documentation/Run_Modes_and_Tasks.md`](../../Documentation/Run_Modes_and_Tasks.md).

---

## Status: run on CCF, 2026-12-20

**This example ships its complete output.** The run is in
[`jobs_FCIDUMP/`](jobs_FCIDUMP/), produced on CCF on 2026-12-20 (Slurm job
`7551897`) from a **non-editable install** — `run_provenance.txt` shows the
driver resolving to `site-packages/ewf_geom_opt/`, version 0.1.0 — against the
shared December 2026 SBD deployment (`build_gpu_sep` / `build_cpu`, both dated
Dec 18, MPICH hydra).

| | |
|---|---|
| Total energy | **`-78.4551784079 Ha`** |
| vs exact FCI (`-78.4553385641`) | **+0.160 mHa** |
| Upstream schedule | five calls of four subspaces (`[4, 4, 4, 4, 4]`) |
| ext-SQD retained | 99.57% of the loop's best subspace |
| Resources | peak host RSS reported as 1434.83 GiB, which is the shared node's cgroup ceiling rather than this job's own usage — all three CPU runs report the identical figure |

**The CPU and GPU runs agree to 8.6e-09 Ha**: this folder's
`-78.4551784079` against
[`../Unfragmented_SQD_from_FCIDUMP_gpu/`](../Unfragmented_SQD_from_FCIDUMP_gpu/)'s
`-78.4551784165`. That is the point of shipping both — the two SBD builds are
independent implementations of the same eigensolve, so their agreement on one
Hamiltonian bounds the build-dependence of every SQD number in this repository.

The committed `config.yaml` is **byte-identical** to the one that produced this
output, so the shipped input reproduces the shipped result.

> One cosmetic mismatch to expect in the log: it opens with
> `[driver] NOTE: SQD from a FCIDUMP is only PARTLY validated...`. That warning
> was retired in commit `f64c9c85` — these very runs are what retired it — but
> the installed package predates that commit, so the message still printed.
> Nothing else in these logs differs from current `Source/`.

### What was left out, and what it held

The run is 3.5 GB on disk; what is committed here is **8.6 MB in 155 files**,
largest file 3.7 MB. Four patterns account for the difference, the same four
used for the geometry examples in
[`../Geometry_Optimization_Runs/`](../Geometry_Optimization_Runs/):

| pattern | n | size | what it is |
|---|---|---|---|
| `sqd_scratch_*/upstream_call_*/batch_*/matrixformwf.txt` | 20 | 2.97 GB | the SBD wavefunction for one batch of one `qiskit-addon-sqd` call; up to ~195 MB each |
| `sqd_scratch_*/ext_sqd_iter/matrixformwf.txt` | 1 | 0.15 GB | the same for the final ext-SQD solve, on the PyCI-augmented subspace |
| `sqd_scratch_*/*_for_lowest_energy_batch.txt` | 6 | 0.38 GB | the winning batch's CI vector and its alpha/beta addresses, plain and `extSQD_`-prefixed |
| `sqd_scratch_*/upstream_loop_best.npz` | 1 | 20 MB | the restart payload for the upstream loop |

All four are **solver state, not results**: nothing reads them back once the run
has finished, and every number in the log is derived from them before they are
dropped. `upstream_loop_complete.json` keeps the per-iteration energies and
subspace dimensions the `.npz` accompanied, so the loop's history survives it.

What that leaves is the part worth reading: every `sbd_solver_logfile.log` and
`slurm.out`, all 21 `sbd_job.status` files, the `resource_probe.jsonl`
samples, the per-call `subspace_fingerprint.json`, the final `1pRDM.txt` /
`2pRDM.txt`, the LUCJ circuits (`logical_circuit.qpy`, `isa_circuit.qpy`) with
`circuit_metadata.json` and `qpu_usage.json`, and — the one artifact here that
could never be regenerated — the measured bitstring counts in
`sqd_scratch_000/count_dict.txt` (3.69 MB, the largest file committed).
