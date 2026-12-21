# Examples

Worked examples for the EWF-based geometry-optimization workflow: HPC site
configurations you can adapt to your own cluster, geometry optimizations on a
small molecule with three different solver strategies, the resulting optimized
geometries for every molecule in the geometry-optimization paper, a single point
that starts from a FCIDUMP instead of a geometry, and a large-scale
single-point study on the Trp-cage protein that reproduces and extends
published results.

| Path | Contents |
|---|---|
| [`HPC_Settings/`](HPC_Settings/) | Site definitions for two real clusters + Slurm submission templates |
| [`Geometry_Optimization_Runs/`](Geometry_Optimization_Runs/) | Acetone geometry optimization, worked end to end: EWF-(FCI,SCI), EWF-(FCI,SQD), unfragmented SCI |
| [`Geometry_Optimization_Results/`](Geometry_Optimization_Results/) | Optimized geometries for all 12 molecules of the geometry-optimization paper, under the same three methods |
| [`Unfragmented_SQD_from_FCIDUMP_gpu/`](Unfragmented_SQD_from_FCIDUMP_gpu/) | Unfragmented SQD single point on ethane whose Hamiltonian comes from a **FCIDUMP** rather than a geometry (`run_mode: fcidump`), solved on one A100 per batch. **Ships its full output**: `-78.4551784165 Ha`, +0.160 mHa from exact FCI |
| [`Unfragmented_SQD_from_FCIDUMP_cpu/`](Unfragmented_SQD_from_FCIDUMP_cpu/) | The same run on CPU, so the two SBD builds can be compared on identical input. **Ships its full output**: `-78.4551784079 Ha`, agreeing with the GPU run to 8.6 × 10⁻⁹ Ha |
| [`Unfragmented_trimSQD_from_FCIDUMP_gpu/`](Unfragmented_trimSQD_from_FCIDUMP_gpu/) | The GPU run again with **`batching: trim`** — TrimSQD + ext-SQD on the same dump, differing from the pair above by two config keys. **Ships its full output**: `-78.4551702955 Ha`, so trimming costs 8 × 10⁻⁶ Ha |
| [`Unfragmented_trimSQD_from_FCIDUMP_cpu/`](Unfragmented_trimSQD_from_FCIDUMP_cpu/) | The CPU counterpart of that TrimSQD run. **Ships its full output**, identical to the GPU run to all ten digits |
| [`Unfragmented_SCI_from_FCIDUMP_gpu/`](Unfragmented_SCI_from_FCIDUMP_gpu/) | The same dump solved by **SCI-SBD** instead — selected CI on the SBD eigensolver, no quantum sampling, so it is reproducible from this folder alone and acts as the control for the SQD runs. **Ships its full output**: `-78.4537718656 Ha`, matching its CPU twin to all ten digits — and the regression test for the GPU bug fixed in `9c37004a` |
| [`Unfragmented_SCI_from_FCIDUMP_cpu/`](Unfragmented_SCI_from_FCIDUMP_cpu/) | The CPU counterpart of that SCI-SBD run. **Ships its full output**: `-78.4537718656 Ha`, reproducing the published SCI-SBD trajectory energy to 1 × 10⁻¹⁰ Ha |
| [`Unfragmented_SQD_from_FCIDUMP_Legacy/`](Unfragmented_SQD_from_FCIDUMP_Legacy/) | The original of the SQD pair, kept as a reference point while the new runs were validated. They now are, so this folder is **ready to delete** |
| [`Trp-cage_Single_Point/`](Trp-cage_Single_Point/) | Large-scale single-point energies on folded / unfolded Trp-cage, with reference data from [*JCTC* **2026**, *22* (12), 6041–6056](https://pubs.acs.org/jctcce/article/22/12/6041/5166449/Molecular-Quantum-Computations-on-a-Protein) |

---

## 1. HPC site configurations

[`HPC_Settings/`](HPC_Settings/) holds complete, working site definitions for
two clusters with deliberately different scheduler conventions. They are meant
to be read side by side and used as templates:

| File | Site | Scheduler style |
|---|---|---|
| [`CCF_HPC_settings.yaml`](HPC_Settings/CCF_HPC_settings.yaml) | CCF | Selects **partitions** (`defq`, `merzk-a100`); no account, no wall-time limits |
| [`MSU_HPC_settings.yaml`](HPC_Settings/MSU_HPC_settings.yaml) | MSU | Requires an **account** (`merzjrke`) and explicit wall times; no partitions |

Between them they cover the two cases most clusters fall into — partition-based
scheduling versus allocation/account-based scheduling — so one of the two is
usually close to what your site needs.

### Creating a definition for your own cluster

A site definition tells the workflow three things:

1. **Where the external SBD eigensolver lives** — `sbd.exe_cpu`, and the MPI
   launchers `sbd.mpi_launcher_cpu` / `sbd.mpi_launcher_gpu`
2. **Which Python to run** — `python_executable` (an absolute path to the
   interpreter in your environment is safest)
3. **How your scheduler wants jobs described** — the `scheduler` block, with
   `use_account`, `use_time`, `use_partition` toggling each mechanism on or
   off, plus per-job-type values for `main`, `dump`, `fci`, `parent`, `sbd`
   and `gpu`

The `use_*` switches exist precisely so a site can omit what it does not use:
set `use_partition: false` and no `--partition` flag is emitted at all. Every
key is documented in [`../Source/hpc_settings.py`](../Source/hpc_settings.py).

The intended route is to generate the file rather than hand-write it, using
`Utilities/hpc_settings_setup.py`, then edit paths, partitions, accounts, time
limits and modules to match your cluster. Once a site definition exists,
`calculation_setup.py` consumes it to render both a focused `config.yaml` and
the matching `submit_slurm_*` scripts — so the site-specific details are
declared once and reused by every calculation.

### Submission templates

| Script | Purpose |
|---|---|
| [`submit_slurm_CCF_cpu.sh`](HPC_Settings/submit_slurm_CCF_cpu.sh) | CPU-only driver job |
| [`submit_slurm_CCF_gpu.sh`](HPC_Settings/submit_slurm_CCF_gpu.sh) | GPU job for the SBD eigensolver |
| [`submit_slurm_CCF_gpu_hf.sh`](HPC_Settings/submit_slurm_CCF_gpu_hf.sh) | GPU job sized for the GPU-accelerated Hartree–Fock stage |

Each example directory also ships the site YAML and submit script it was
run with, so a run can be inspected end to end without reconstructing
its environment.

---

## 2. Geometry optimization: a worked run on acetone

[`Geometry_Optimization_Runs/`](Geometry_Optimization_Runs/) contains three complete
optimizations of the **same** acetone molecule ([`acetone.txt`](Geometry_Optimization_Runs/EWF-FCI_SCI/acetone.txt),
`sto-3g`, four steps `step_000`–`step_003`). Holding the system fixed makes the
three solver strategies directly comparable:

| Example | `run_mode` | Cluster solver strategy |
|---|---|---|
| [`EWF-FCI_SCI/`](Geometry_Optimization_Runs/EWF-FCI_SCI/) | `ewf` | **Multi-solver**: FCI for clusters with `norb < 13`, `SCI_SBD` above that — 6 of 10 clusters FCI, 4 through SBD. **Ships its full output** |
| [`EWF-FCI_SQD/`](Geometry_Optimization_Runs/EWF-FCI_SQD/) | `ewf` | **Multi-solver**: FCI for small clusters, **`SQD`** above that (upstream engine) |
| [`Unfragmented_SCI/`](Geometry_Optimization_Runs/Unfragmented_SCI/) | `true_unfragmented` | Single `SCI_SBD` solve on the **whole system** — no fragmentation. **Ships its full output** |

The multi-solver threshold (`multi_solver.norb_threshold`) is the key knob in
the first two: small clusters are solved exactly, and only the clusters too
large for FCI are handed to the approximate solver. Swapping
`approximate_solver` between `SCI_SBD` and `SQD` is the *only* methodological
difference between `EWF-FCI_SCI` and `EWF-FCI_SQD`.

`Unfragmented_SCI` is the reference point for both: it optimizes the same
molecule without any embedding, so the fragmentation error in the EWF runs can
be quantified rather than assumed. Its output lands in `jobs_TRUEUNFRAG/`
instead of `jobs_EWF/`.

All three directories now ship **inputs and their full output** — `config.yaml`,
the geometry, the HPC settings, a submit script, the driver log and the
per-step `jobs_*/step_<NNN>/` trees. The driver comes from an installed
`ewf-geom-opt` and is launched through its console script
(`ewf-geom-opt --config config.yaml`), so there is no copy of `Source/*.py`
next to the config.

`Geometry_Optimization_Runs/Legacy_Code/` holds the same three runs as
originally published: each with its own full copy of the driver source, its
log, and the per-step `jobs_*/step_<NNN>/` trees with per-fragment job
scripts, cluster dumps and solver output. It is the reference the installed
-package runs are measured against by
[`compare_geomopt.py`](Geometry_Optimization_Runs/compare_geomopt.py), and it
is **temporary** — it goes away once that comparison passes.

As of 2026-12-21 it passes for `EWF-FCI_SQD` and fails for the two SCI runs,
but *not* because the packaged code is wrong: at an identical geometry the
re-run reproduces the legacy energy to 3 × 10⁻¹² Ha. The two SCI runs were
re-run on a different SBD binary and an 8-rank rather than 64-rank footprint,
which perturbs the RDM-derived nuclear gradient by percent while leaving the
variational energy untouched, so the optimizer walks a slightly different path
to a slightly lower minimum. The geometries it arrives at still agree to
**4.9 × 10⁻³ Å RMSD**, which is 4.3× smaller than the fragmentation error these
runs exist to measure (2.1 × 10⁻² Å), so the examples remain fit for purpose.
See
[Why the two SCI gates fail](Geometry_Optimization_Runs/README.md#why-the-two-sci-gates-fail)
for the evidence and what it would take to close the gate, plus
[`Geometry_Optimization_Runs/README.md`](Geometry_Optimization_Runs/README.md)
for how to install the package on a cluster, what to update before submitting,
and the acceptance thresholds.

---

## 3. Geometry optimization: optimized geometries

[`Geometry_Optimization_Results/`](Geometry_Optimization_Results/) holds the optimized
geometries for every molecule reported in the geometry-optimization paper
([arXiv:2607.16410](https://arxiv.org/abs/2607.16410)) — 12 systems spanning water (3
atoms) to menthone (29 atoms). Each molecule has its own folder holding one file per
method: `ewf_geomopt_optim_SCI-SBD.xyz` for EWF-(FCI,SCI), `ewf_geomopt_optim_SQD.xyz` for
EWF-(FCI,SQD), and `ewf_geomopt_optim_SCI-SBD_unfragmented.xyz` for the unfragmented SCI
reference — the same three methods demonstrated end to end in
`Geometry_Optimization_Runs/`.

Each file is the full optimization trajectory rather than the final structure alone, and
every frame carries its energy on the comment line (`Energy -75.0099131978 Ha`), so the
converged geometry and energy are those of the last frame.

All 12 molecules have an EWF-(FCI,SCI) optimization. Nine also have EWF-(FCI,SQD): water,
acetylene and ammonia are absent because all of their fragments fall below the 13-orbital
`multi_solver.norb_threshold` at which the SQD solver takes over, so none of their
fragments is treated with SQD. Ten have an unfragmented SCI reference; benzidine and
menthone do not, because unfragmented simulations at that size are too computationally
expensive.

---

## 4. Starting from a FCIDUMP instead of a geometry

[`Unfragmented_SQD_from_FCIDUMP_gpu/`](Unfragmented_SQD_from_FCIDUMP_gpu/) and
[`_cpu/`](Unfragmented_SQD_from_FCIDUMP_cpu/) are the worked
example for `calculation.run_mode: fcidump`. Everything above begins with
coordinates: read the geometry, build the molecule, run RHF, derive the cluster
Hamiltonian from the resulting MOs. That chain is not always available —
sometimes a collaborator or a third-party code supplies a **FCIDUMP** and
nothing else. This mode takes that file as the whole input: no geometry, no AO
basis, no SCF.

The example is an unfragmented **SQD** single point on **ethane / STO-3G** (16
orbitals, 18 electrons, 32 LUCJ qubits) at the geometry produced by the
unfragmented SCI-SBD optimization in `Geometry_Optimization_Results/ethane/`. It
ships the FCIDUMP itself, the script that generated it (so an otherwise opaque
input is auditable), and RHF / MP2 / CCSD / CCSD(T) / exact-FCI reference
energies — FCI being the value SQD converges toward as its sampled subspace
grows.

Because a FCIDUMP has no nuclei, this mode is **energy-only**: no gradient
exists to compute, and `geomopt` / `gradient` are refused by name. Its output
goes to `jobs_FCIDUMP/`.

[`Unfragmented_trimSQD_from_FCIDUMP_gpu/`](Unfragmented_trimSQD_from_FCIDUMP_gpu/)
and [`_cpu/`](Unfragmented_trimSQD_from_FCIDUMP_cpu/) are the same run with
**`batching: trim`**, so the pair differs from the one above by two config keys
and nothing else — same dump, same seed, same resources, same ext-SQD
finalisation. They exist because a FCIDUMP is the simplest place to read the
TrimSQD schedule: with one Hamiltonian there is one cluster, so the alternating
wide/narrow `[SQD/upstream] call` pattern is the only thing that changes.
`sqd.trim_norb_threshold` — the per-cluster promotion used by
`Geometry_Optimization_Runs/EWF-FCI_SQD_trimSQD/` — has no meaning here and is
deliberately unset; the driver refuses it alongside `batching: trim`.

[`Unfragmented_SCI_from_FCIDUMP_gpu/`](Unfragmented_SCI_from_FCIDUMP_gpu/) and
[`_cpu/`](Unfragmented_SCI_from_FCIDUMP_cpu/) solve that same dump with
**SCI-SBD**: PySCF selected-CI growth with the SBD binary doing every
diagonalization, and no quantum sampling anywhere. They are the **control** for
the four SQD folders above. All six read one Hamiltonian and diagonalize a
truncated subspace of it; the difference between their energies is the
difference between *selecting* determinants by amplitude and *sampling* them.

That difference also decides what can be shipped. An SQD run depends on measured
bitstring counts, which no repository can regenerate, so those folders can only
ever be completed on a cluster with samples in hand. Selection is a
deterministic function of the Hamiltonian and `ewf.sci_select_cutoff`, so the
SCI pair is reproducible from its own files given SBD and Slurm — which makes it
the regression test for the FCIDUMP path itself, and a cheap way to prove an SBD
deployment works before spending QPU time. Its sub-job settings live under
**`sbd:`** rather than `sqd:`; same binary, same Slurm machinery, different key.

**All six ship their complete output**, run on CCF on 2026-12-20 and 2026-12-21 from a
non-editable install against the shared December 2026 SBD deployment. The four SQD variants
land within **0.17 mHa of the exact FCI energy**, and each CPU/GPU pair agrees
far more tightly than either agrees with FCI — which is the point of shipping
both, since the two SBD builds are independent implementations of the same
eigensolve:

| run | total energy (Ha) | vs FCI | CPU/GPU agreement |
|---|---|---|---|
| `Unfragmented_SQD_from_FCIDUMP_cpu` | `-78.4551784079` | +0.160 mHa | 8.6 × 10⁻⁹ Ha |
| `Unfragmented_SQD_from_FCIDUMP_gpu` | `-78.4551784165` | +0.160 mHa | " |
| `Unfragmented_trimSQD_from_FCIDUMP_cpu` | `-78.4551702955` | +0.168 mHa | identical to all 10 digits |
| `Unfragmented_trimSQD_from_FCIDUMP_gpu` | `-78.4551702955` | +0.168 mHa | " |
| `Unfragmented_SCI_from_FCIDUMP_cpu` | `-78.4537718656` | +1.567 mHa | identical to all 10 digits |
| `Unfragmented_SCI_from_FCIDUMP_gpu` | `-78.4537718656` | +1.567 mHa | " |

Three things those numbers settle. **Trimming is nearly free here**: TrimSQD
costs 8 × 10⁻⁶ Ha against standard batching while halving the wide-call work.
**The predicted schedules are what ran**: standard made five uniform calls of
four subspaces, trim made ten alternating `[4, 1, 4, 1, …]`, exactly as the
TrimSQD READMEs describe. And **SCI-SBD reproduced the published trajectory
energy to 1 × 10⁻¹⁰ Ha**, which retires the caveat in its README about the
unrecorded `sci_select_cutoff`.

The sixth, `Unfragmented_SCI_from_FCIDUMP_gpu`, is also the **regression test
for commit `9c37004a`**. On 2026-12-20 it segfaulted, along with every other
`SCI_SBD` GPU job, because `external_sci.py` did not pass the SBD rank split on
GPU while `sqd_solver.py` did — omitting the flags makes SBD fall back to
`1/1/1`, and the `mem:separate` build segfaults for `h_comm_size > 1`. With the
fix installed it ran clean on 2026-12-21 and landed on its CPU twin's energy to
all ten digits. Its shipped `sbd_job.sh` files carry the
`--adet_comm_size 2 --bdet_comm_size 2 --task_comm_size 2` that was missing.

Each run is committed with four exclusion patterns applied — the SBD
wavefunction dumps, the lowest-batch CI vectors and the upstream restart
payload, all solver state that nothing reads back. Together that takes **12 GB
across 966 files down to 47.9 MB in 824 files**, largest file 3.7 MB, so the
folders show what the driver actually produces rather than a summary of it. The
one artifact that could never be regenerated — the measured bitstring counts in
`count_dict.txt` — is kept in full. The two SCI folders need only the first of
the four patterns: `SCI_SBD` has no batch loop and no upstream restart payload,
so all of its bulk is `iter_*/matrixformwf.txt`.

---

## 5. Large-scale single point: Trp-cage

[`Trp-cage_Single_Point/`](Trp-cage_Single_Point/) demonstrates the workflow at
production scale — a full protein, fragmented into hundreds of clusters, with
quantum-sampled solvers on the larger fragments.

| Path | Contents |
|---|---|
| [`Latest_Implementation/`](Trp-cage_Single_Point/Latest_Implementation/) | Current code: `Folded_Conformer/` and `Unfolded_Conformer/`, 154 SQD fragments each |
| [`JCTC_2026/EWF-SQD_FCI_Data/`](Trp-cage_Single_Point/JCTC_2026/EWF-SQD_FCI_Data/) | EWF-(FCI,SQD) data as published |
| [`JCTC_2026/Reference_EWF-CCSD_Data/`](Trp-cage_Single_Point/JCTC_2026/Reference_EWF-CCSD_Data/) | EWF-CCSD reference from the same paper — per-cluster `fci_dump.txt`, `solver.py`, `solver_frag_*.out` |
| [`JCTC_2026_Reproduction/`](Trp-cage_Single_Point/JCTC_2026_Reproduction/) | The JCTC 2026 data reproduced from the stored files: scripts, per-cluster and per-fragment results, published and converged ΔE |

The physical target is the **relative energy of the folded and unfolded
conformers**, which is why both are provided: the quantity of interest is a
difference, and each conformer's absolute energy is only meaningful alongside
the other.

`Latest_Implementation/` and `JCTC_2026/` describe the same chemistry through
two generations of the code, so the published numbers serve as a regression
benchmark for the current implementation.

### Reference

> [**Molecular Quantum Computations on a Protein**](https://pubs.acs.org/jctcce/article/22/12/6041/5166449/Molecular-Quantum-Computations-on-a-Protein)
> *Journal of Chemical Theory and Computation* **2026**, *22* (12), 6041–6056.

That paper reports EWF-(FCI,SQD) relative energies for the two conformers and
additionally demonstrates **EWF-CCSD** calculations; the CCSD reference data is
reproduced here for completeness.

### Scope: which solvers this project targets

The research focus of this project is EWF simulations with **SCI**, **FCI**,
and **SQD** solvers — classical configuration-interaction methods and
quantum-centric sample-based diagonalization.

**CCSD is now also available** (`ewf.solver: CCSD`), in a supporting role
rather than as a research target. It serves two purposes the CI solvers cannot:
a cheap whole-system **reference energy** computed through the same code path
and the same fragmentation, and the **T1/D1 amplitude diagnostics**
(`run_task: t1_diagnostic`) that identify which clusters are multireference.
The diagnostic is defined on CCSD t₁ amplitudes; reaching them from a CI vector
means `T1 = c1/c0`, which degrades exactly when the reference weight is small —
that is, in precisely the multireference case the diagnostic exists to detect.

The `Reference_EWF-CCSD_Data/` here predates that solver and was produced with
standard [Vayesta](https://github.com/BoothGroup/Vayesta), which provides a CCSD
cluster solver directly; it remains a useful independent check.

The focus of this work remains configuration-interaction calculations and
quantum-centric SQD simulations; CCSD supports them rather than competing with
them.

---

## Output files: what is included, and what is not

These examples are meant to show **file formats and workflow structure**, not to
mirror a scratch directory byte for byte. Some intermediate files produced by
the SBD eigensolver and the SQD iterations run to hundreds of megabytes each,
and a single Trp-cage conformer would come to many gigabytes if everything were
kept. Those files are therefore omitted.

### Excluded by size

| File | What it is |
|---|---|
| `2pRDM.txt` | Two-particle reduced density matrix — tens of MB per fragment |
| `matrixformwf.txt` | SBD wavefunction dump — hundreds of MB each |
| `sci_vector_for_lowest_energy_batch.txt` | SCI coefficient vector of the best batch |
| `address_alpha_for_lowest_energy_batch.txt` | α-string addresses for that vector |
| `address_beta_for_lowest_energy_batch.txt` | β-string addresses for that vector |
| `extSQD_sci_vector_for_lowest_energy_batch.txt` | ext-SQD coefficient vector |
| `extSQD_address_alpha_for_lowest_energy_batch.txt` | ext-SQD α-string addresses |
| `extSQD_address_beta_for_lowest_energy_batch.txt` | ext-SQD β-string addresses |

Binary and checkpoint artifacts are excluded on the same grounds — `*.h5`,
`*.hdf5`, `*.chk`, `*.npy`, `*.npz` — along with raw scheduler logs
(`slurm-*.out`). The authoritative list is [`../.gitignore`](../.gitignore).

**Formats are still demonstrated.** `2pRDM.txt` is omitted, but
[`1pRDM.txt`](Geometry_Optimization_Runs/EWF-FCI_SCI/jobs_EWF/step_000/sci_sbd_scratch_000/rdm/1pRDM.txt)
**is included** throughout — same writer, same layout — so the density-matrix
output format can be read and parsed without downloading gigabytes.

### Quantum data is always included

Everything obtained from the quantum computer is kept, since it is the part
that cannot be recomputed:

| File | Contents |
|---|---|
| `count_dict.txt` | **Quantum samples** — the measured bitstring counts returned after executing the LUCJ circuit on hardware |
| `logical_circuit.qpy` | The LUCJ ansatz as a logical circuit, in Qiskit QPY format |
| `isa_circuit.qpy` | The same circuit transpiled to the target backend's ISA (native gates and physical qubit layout) |

In `JCTC_2026/` the samples are stored compressed as `count_dict.txt.xz`;
elsewhere they are plain `count_dict.txt`.

### Reproducing the omitted files

The excluded files are all *derived* quantities. Given what is provided —
the quantum samples, the circuits, the `fci_dump.txt` integrals, the
`config.yaml`, and the driver source shipped alongside each run — they can be
regenerated by re-running the corresponding solver step. Nothing needed to
reconstruct them has been removed; only the bulky outputs themselves.
