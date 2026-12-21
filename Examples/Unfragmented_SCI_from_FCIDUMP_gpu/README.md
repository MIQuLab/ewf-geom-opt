# Unfragmented SCI-SBD from a FCIDUMP

An unfragmented single-point energy on **ethane / STO-3G**, where the Hamiltonian
is not derived from a geometry but read from an existing **FCIDUMP**, and solved
with **SCI-SBD** — PySCF selected-CI growth with the external **SBD**
eigensolver doing every diagonalization.

This is the deterministic counterpart to
[`../Unfragmented_SQD_from_FCIDUMP_gpu/`](../Unfragmented_SQD_from_FCIDUMP_gpu/).
Same dump, same geometry, same reference energies, same SBD binary and the same
GPU footprint — but no quantum sampling anywhere in the loop. Where SQD
draws bitstrings and diagonalizes a *sampled* subspace, SCI-SBD *selects* its
determinants by amplitude and grows that space until it stops changing. Running
both on one Hamiltonian is how you separate the subspace-truncation error from
the sampling error.

| | |
|---|---|
| `run_mode` | `fcidump` |
| `run_task` | `energy` (the only task this mode supports — see below) |
| Solver | `SCI_SBD` on GPU (`proc_type: 1`, one GPU per SBD job, 8 support ranks) |
| Selection | `sci_select_cutoff: 1.0e-3`, `sbd_carryover_ratio: 0.5` |
| System | ethane, STO-3G, **16 orbitals / 18 electrons**, unfragmented |
| CI space | 1.31 × 10⁸ determinants (`C(16,9)²`) — the space selection draws from |
| Quantum hardware | **none** — no circuit, no shots, no IBM account |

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
| [`submit_slurm_CCF_gpu.sh`](submit_slurm_CCF_gpu.sh) | Driver submission script |
| [`run_provenance.txt`](run_provenance.txt) | Written by the submit script: which install, driver and SBD binaries actually ran |

**This folder carries no source.** The driver comes from an installed
`ewf-geom-opt` and is launched through its `ewf-geom-opt` console script, which
is what the submit script does. See
[Installation](../../Documentation/Installation.md).

---

## Why this example exists

The three other FCIDUMP folders here all run SQD. That makes them dependent on
something no repository can ship: **measured bitstring counts**. A sample cannot
be recomputed, so those examples can only ever be completed on a cluster with
quantum samples in hand.

SCI-SBD has no such dependency. Its determinant selection is a deterministic
function of the Hamiltonian and `sci_select_cutoff`, so this run is
**reproducible from the files in this folder alone** — given the SBD binary and
Slurm. That makes it the right example for three jobs the SQD folders cannot do:

1. **A regression test for the FCIDUMP path itself.** If the dump reader, the
   orbital-order diagnostic or the integral handoff breaks, this run changes and
   nothing random can be blamed.
2. **The control for the SQD examples.** Both solve the same Hamiltonian in a
   truncated subspace. The difference between their energies is the difference
   between *selecting* determinants and *sampling* them.
3. **A second SBD exercise with a different call shape.** SQD submits
   `n_batches` parallel SBD jobs per iteration; SCI-SBD submits one per growth
   cycle, then a final `--rdm 1` job. Both drive the same binary, so this is a
   cheap way to prove an SBD deployment works before spending QPU time.

---

## The geometry, and why this one

[`ethane.txt`](ethane.txt) is the final frame of
[`../Geometry_Optimization_Results/ethane/ewf_geomopt_optim_SCI-SBD_unfragmented.xyz`](../Geometry_Optimization_Results/ethane/ewf_geomopt_optim_SCI-SBD_unfragmented.xyz)
— the **unfragmented** SCI-SBD optimization (C–C = 1.5634 Å, reported
`Energy -78.4537718655 Ha`). The coordinates here are that frame verbatim.

That folder also holds two *fragmented* trajectories (`_SQD.xyz` and
`_SCI-SBD.xyz`). The unfragmented one is used deliberately: this example is an
unfragmented single point, so taking an unfragmented-optimized geometry means
the energy is not sitting on top of inherited fragmentation error from the
geometry as well. The fragmented EWF-SQD frame has C–C = 1.5454 Å — 0.018 Å
shorter — which is the fragmentation error in the geometry, and it would
propagate silently into any single point built on it.

**For this solver that frame is more than a geometry.** `-78.4537718655 Ha` is
itself an *unfragmented SCI-SBD* energy on this system, at this geometry, in
this basis — which is to say, the number this run is expected to reproduce. The
SQD examples have no such prior: nothing in the repository has solved their
Hamiltonian their way before. One caveat before treating it as a hard gate: the
`sci_select_cutoff` behind the published trajectory is **not recorded in this
repository**, and the selected-CI energy is a function of it. Agreement to a few
tenths of a mHa says the path is sound; an exact match would additionally mean
the cutoff happened to be the `1.0e-3` shipped here.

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
| **FCI (exact)** | **`-78.4553385641`** | `0` | **the answer SCI-SBD is converging toward** |
| *prior SCI-SBD* | *`-78.4537718655`* | *`+1.567`* | *not a reference — the number this run should reproduce (see above)* |

Correlation energy is `-0.1525459369` Ha. The FCI solve took 415 s over
1.31 × 10⁸ determinants, peaking around 22 GiB.

**Read the two bottom rows together.** FCI is the exact answer; the prior
SCI-SBD value is what *this method at some cutoff* achieved on the way to it.
A selected-CI energy is variational, so it must land **above** `-78.4553385641`
— a result below the FCI line is a bug, not a better answer, and is the single
most useful check on this run. The gap to FCI is the selection error, and it
shrinks as `sci_select_cutoff` tightens.

---

## Running it

```bash
sbatch submit_slurm_CCF_gpu.sh
```

`run_provenance.txt` is written first; check that its `install` line points
into site-packages and that the three SBD paths resolve before letting the job
submit anything. It records `solver`, `cutoff`, `rdm_sbd` and `warmstart` —
the knobs that determine this run's answer — in place of the SQD folders'
`engine` / `batching` / `seed`, which do not exist on this path.

Output lands in **`jobs_FCIDUMP/`** — the driver forces a mode-specific marker
into the workdir name, so an FCIDUMP run can never overwrite a `jobs_EWF/` or
`jobs_TRUEUNFRAG/` tree from the same base config.

### Before you run

| Check | Why |
|---|---|
| `sbd.sbd_exe_path_gpu`, `mpi_launcher`, `sbd.slurm.preamble` | Rendered from the CCF site definition; they are paths on *that* cluster |
| `sbd.slurm.sbatch.partition` | `merzk-a100` here |
| `sbd.slurm.sbatch.extra.exclude` | Ships as `m003` (the CCF node that fails `mpirun`). Set this to whichever node is faulty at your site |
| `sbd.sbd_adet_comm_size` × `bdet` × `task` | `2 × 2 × 2 = 8` must divide the 8 ranks — here it *equals* them, so SBD runs with `h_comm_size = 1`, which the `build_gpu_sep` binary requires |

Note the block is **`sbd:`**, not `sqd:`. Same SBD binary, same Slurm
machinery, different key — the solver reads its sub-job settings from the block
named for it, and a `sqd:` block here would be ignored in silence.

---

## What SCI-SBD does, cycle by cycle

Unlike SQD there is no sampling stage and no `count_dict.txt`. The loop is:

1. **Select.** PySCF grows the determinant list from the reference determinant,
   keeping what has amplitude above `sci_select_cutoff` (`1.0e-3`).
2. **Diagonalize.** The selected space is handed to **SBD** as a Slurm sub-job
   under `jobs_FCIDUMP/sci_sbd_scratch_000/iter_<NNN>/`, not to PySCF's own
   eigensolver. That is the whole point of `SCI_SBD` over plain `SCI`.
3. **Carry over.** `sbd_carryover_ratio: 0.5` keeps the dominant half of the
   converged vector as the seed for the next cycle's selection.
4. **Repeat** until the energy and the determinant list stop changing.
5. **Build the RDMs.** With `rdm_from_sbd: true` the 1- and 2-RDMs come from one
   final SBD `--rdm 1` job on the full allocation instead of PySCF's
   single-node `make_rdm12`. `rdm_warm_start: true` seeds that job from the
   converged wavefunction, so Davidson starts below tolerance and goes almost
   straight to the RDM build.

Each cycle leaves `iter_<NNN>/sbd_job.status`; `calculation.restart` (or
`--restart`) reuses every cycle whose status is `DONE`:

```bash
sbatch submit_slurm_CCF_gpu.sh --restart
```

**Restart needs no seed here.** The SQD folders must ship `sqd.seed` because an
upstream restart replays a *sampling* loop and can only rebuild the same
subspaces from a fixed RNG state. Selection is deterministic, so this path
re-derives the identical determinant list from the Hamiltonian every time.

`prune_scratch: none` ships deliberately: on a 16-orbital system the scratch is
small, and keeping every cycle's files is what makes the growth inspectable.
Raise it to `safe` or `aggressive` on a system where the wavefunction dumps
dominate — roughly 90% of this path's scratch is wavefunction dumps, so
`aggressive` is where the saving is.

---

## What the run prints

First the dump is read and checked — this block comes from the FCIDUMP reader,
so it is tagged `[fcidump]`:

```
[fcidump]   reference determinant (orbitals 0..8 doubly occupied):
[fcidump]     E_elec = -119.7532412581 Ha   E_total = -78.3027926271 Ha
[fcidump]   orbital order: aufbau for this Hamiltonian -- no single occupied/virtual
[fcidump]     swap lowers the reference determinant.
```

`E_total` there equals the RHF reference energy above to the last digit — a free
check that the dump was read correctly, and the first thing to look at if
anything downstream looks wrong.

Then the driver's own lines, tagged `[driver]`:

```
[driver] FCIDUMP calculation -- no geometry, no SCF
[driver] Solving with SCI_SBD (ewf.multi_solver is ignored: one system, not a per-fragment choice)
[driver] eigenvalue(H1,H2) = ... Ha   + ECORE 41.4504486310 Ha
[driver] FCIDUMP-SCI_SBD total energy (eigenvalue + ECORE): ... Ha
[driver] Tr(dm1) = 18.000000 (expected: nelec = 18)
[driver] correlation energy vs the reference determinant: ... Ha
```

`Tr(dm1)` is the one check available without a molecule: it must be the dump's
electron count. A value that is not 18 means the solver converged in the wrong
particle-number sector, and the energy is meaningless regardless of how
reasonable it looks.

There is **no batch-history table** here. `sqd.report_batches` is an SQD
feature: it exists because sampling makes the answer depend on which draw you
got, and the spread across batches is how you see that. Selection has no such
spread to report — one cycle produces one determinant list and one energy.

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

The one trap worth knowing, and it bites SCI-SBD harder than it bites FCI.
SCI-SBD — like SCI and SQD — starts selecting from the determinant occupying the
**first `NELEC/2` orbitals as listed in the file**. A dump of localized or
natural orbitals would not be in aufbau order, so selection would start from a
poor reference and the converged energy would be worse at the same cutoff. The
driver measures this and warns, naming the orbitals and the energy gain, rather
than silently reordering them. `FCI` and `FCI_SBD` span the complete space and
are unaffected. See
[`../../Documentation/Run_Modes_and_Tasks.md`](../../Documentation/Run_Modes_and_Tasks.md).

---

## Status: blocked by a driver bug, now fixed — not yet run

**This folder ships inputs and references only.** Its CPU twin,
[`../Unfragmented_SCI_from_FCIDUMP_cpu/`](../Unfragmented_SCI_from_FCIDUMP_cpu/),
ran successfully on 2026-12-20 and reproduced the published SCI-SBD energy to
1 × 10⁻¹⁰ Ha. **This GPU run was attempted the same day and died**, as did every
other `SCI_SBD` GPU job, with:

```
Elapsed time for makeQChamDiagTerms 0.006225 (sec)
=   EXIT CODE: 139
YOUR APPLICATION TERMINATED WITH THE EXIT STRING: Segmentation fault (signal 11)
```

That was **not** an environment problem and not a problem with this config. It
was a bug in `Source/external_sci.py`, fixed in commit `9c37004a`.

### What the bug was

There are two SBD command builders: `sqd_solver.py` for `SQD`, and
`external_sci.py` for `SCI_SBD` / `FCI_SBD`. Only the first passed the three
`--*_comm_size` flags on GPU; the second gated them on `proc_type == 0`, on the
belief — written in its own comment — that "the comm_size options are ignored in
GPU runs".

They are not ignored. Omitting them makes SBD fall back to `1/1/1`, so
`h_comm_size = nranks / 1 = 8`, and the `mem:separate` GPU build
(`build_gpu_sep`) segfaults for `h_comm_size > 1`. The two builders had silently
diverged, which is why **`SQD` on GPU succeeded while `SCI_SBD` on GPU died on
the same node, the same binary and the same 1-GPU/8-rank footprint** — the only
difference between the two command lines was those three flags.

The CPU path was unaffected (it always passed them), and older personal SBD
builds that are not `mem:separate` were unaffected too, which is why this stayed
hidden until the shared `build_gpu_sep` deployment.

### Before re-running

The config here is correct as shipped — `2 × 2 × 2 = 8` equals the rank count,
giving `h_comm_size = 1` — so it needs no change. What it needs is a driver that
includes the fix:

```bash
git pull && pip install . --no-deps
```

Then confirm the flags actually reach the command line:

```bash
grep -o -- '--adet_comm_size [0-9]*' jobs_FCIDUMP/sci_sbd_scratch_000/iter_001/sbd_job.sh
```

When it completes it should land on the CPU twin's `-78.4537718656 Ha` to within
the SBD tolerance, which is the check worth making: the two SBD builds are
independent implementations of the same eigensolve.

### To complete this example

After running on the cluster, copy back:

```
jobs_FCIDUMP/sci_sbd_scratch_000/fci_dump.txt             # integrals the SBD jobs read
jobs_FCIDUMP/sci_sbd_scratch_000/iter_*/sbd_solver_logfile.log
jobs_FCIDUMP/sci_sbd_scratch_000/iter_*/sbd_job.status
jobs_FCIDUMP/sci_sbd_scratch_000/iter_*/slurm.out
EWF-CI_Geom_Opt_HPC.log                                   # the driver log
run_provenance.txt                                        # which install and binaries ran
```

Leave out `iter_*/matrixformwf.txt` (the SBD wavefunction dumps — ignored by
name repo-wide, and ~90% of this path's scratch). Nothing else needs excluding:
this path writes no HDF5, so there is no silently-dropped binary to watch for.
