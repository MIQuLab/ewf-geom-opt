# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Entries describe what changed for someone *using* the driver — a new config
key, a changed default, a fixed failure mode — rather than the commits that
produced it. Dates are the date the work landed on `main`.

## [Unreleased]

## [0.2.0] - 2026-12-30

ext-SQD no longer needs PyCI, and SQD with ext-SQD now also runs on macOS;
clusters can be assigned solvers by determinant count; opt-in binary and
`.npy` SQD files; Slurm job-status fixes. Apart from the fixes listed below,
default settings compute the same results as 0.1.0.

### Added

- **`sqd.sbd_wf_format` / `sbd.sbd_wf_format: bin`** (default `txt`,
  unchanged): SBD writes its wavefunction dump as `matrixformwf.bin`, the
  amplitudes alone as float64, and the code rebuilds their string order from
  `AlphaDets.txt` / `BetaDets.txt`. Needs `sbd_shuffle: 0`. Read by both SQD
  engines, the restart checks, `SCI_SBD` and `FCI_SBD` (when it dumps the CI
  vector); `prune_scratch` keeps a directory's det files while it keeps its
  `.bin`. On one LSF cluster a 5,975 x 5,975 batch's dump took 9-20 s and
  0.29 GB as `.bin`; as text it is 3.04 GB and took 63-90 s on H100 hosts
  with SBD's current text writer (299-605 s with an older SBD that flushed
  every line).
- **`sqd.sbd_carryover`** (default `false`, unchanged; legacy engine only,
  `sqd.engine: upstream` is refused when the config is loaded): SBD selects
  the recovery loop's carryover itself (`--carryover_type 4`, the loop's own
  amplitude threshold) and logs the per-spin occupancies, so the loop reads
  each batch's energy, occupancies and carryover from SBD's log and files
  instead of its dump; the dump is read after the loop only, for the ext-SQD
  inputs. Needs `sbd_wf_format: bin`, `symmetrize_spin: true`,
  `sbd_shuffle: 0`, no `max_dim`, and SBD's main branch from 2026-12-24 or
  later. On one LSF cluster (one fragment, 10 x 3,000, 2 iterations, one
  draw per setting) the
  results agreed with the loop without it and the driver's time between the
  last batch and the summary went from 113 / 257 s to 17 / 9 s (iterations
  1 / 2).
- **`sqd.ext_files_format: npy`** (default `txt`, unchanged): the three
  best-batch files ext-SQD reads (`address_alpha/beta_for_lowest_energy_batch`,
  `sci_vector_for_lowest_energy_batch`, written by either engine) and the three
  `extSQD_*` / `plainSQD_*` files are written with `np.save` instead of
  `np.savetxt`, and a file of the other format under the same name is
  removed; ext-SQD and plain SQD read either format.
- **`ewf.multi_solver.criterion: ndet`** (default `norb`, unchanged): choose
  each cluster's solver from its full determinant count
  C(norb, n_α)·C(norb, n_β) against `ewf.multi_solver.ndet_threshold`
  (default 10⁷) instead of from its orbital count, which is blind to the
  filling — a 14-orbital, 4-electron cluster is 8,281 determinants yet
  `norb_threshold: 13` sends it to the approximate solver. The solve wave,
  the cluster-solve worker and `--task circuits` all apply the same rule,
  and the job script's assignment comment and the worker log state it.
- **`deadline_margin`** (scheduler block, default and minimum 3 h): a job
  whose resources set a time limit records it in its status, and a job still
  `RUNNING` past start + limit + the larger of the margin and its own limit
  is marked `FAILED lost ... OVERDUE`, from the status files alone, under
  both schedulers.
- **Slurm `liveness_interval`** (default 0, off): when set, the waits ask
  `squeue` (one call for all of the user's jobs) for jobs that ended without
  writing their status; at least 300 s apart per driver process, jittered,
  backed off after a failed query.
- **`sqd.ext_sqd_expansion`** (`qiskit`, the default, or `pyci`): the code
  that adds the single excitations of ext-SQD's dominant determinants.
  `pyci` keeps the original PyCI step for reproducing earlier runs; it needs
  the new optional `pyci` extra (`qc-pyci`, Linux only).

### Changed

- **ext-SQD no longer needs PyCI.** By default it adds the single excitations
  with qiskit-addon-sqd's `fermion.enlarge_batch_from_transitions` (the
  routine IBM's SBD examples use), so SQD with ext-SQD now also runs on
  macOS. On four archived ext-SQD runs made with PyCI (15 orbitals /
  18 electrons from the legacy, upstream and trim engines; 24 orbitals /
  16 electrons) it gives the same alpha and beta strings. The `sqd` extra no
  longer installs `qc-pyci`.

### Fixed

- Slurm jobs ended by a signal (time limit, `scancel`) wrote `DONE`; their
  scripts now trap the signals as LSF's do and write `FAILED <rc>`.
- Legacy SQD loop: an iteration directory left by an earlier run
  (`restart: false`) kept batches with a `DONE` status, which were skipped and
  their old results read; each iteration the loop runs now starts empty.
- `sbd.mpi_bind_to` / `sqd.mpi_bind_to` are honoured under Slurm when set
  (unset, nothing is added, as before); `none` avoids an Open MPI binding
  failure seen on one Slurm cluster.

## [0.1.0] - 2026-12-21

First packaged release. Before this, the driver ran only as a checkout of
`Source/` with the working directory set by hand; it is now an installable
distribution with console scripts, while the flat-file layout keeps working
unchanged.

The scientific results are unaffected. The acetone and Trp-cage examples
shipped here reproduce the published numbers, and both conclusions the paper
rests on were re-measured against the repackaged code:

| | published | re-run | absolute difference |
|---|---|---|---|
| Fragmentation error | +2.037e-03 Ha / 2.090e-02 Å | +1.992e-03 Ha / 2.087e-02 Å | **4.5e-05 Ha** / 3.0e-05 Å |
| SQD-vs-SCI solver comparison | +9.980e-05 Ha / 4.899e-04 Å | +1.057e-04 Ha / 4.403e-04 Å | **5.9e-06 Ha** / 5.0e-05 Å |

Those energy differences are **0.028 and 0.0037 kcal/mol** — 35× and 270×
below chemical accuracy — and the geometry differences are hundredths of a
milliångström. The re-run reproduces both conclusions.

Expressed as percentages the same numbers read 2.2% and 5.9%, but that is a
percentage *of an already-tiny difference*, and it is the expected behaviour
rather than a discrepancy to explain away: **SQD samples the quantum
distribution, so a re-run draws a new sample and carries stochastic variation
by construction.** Agreement at the microhartree level across an independent
re-sampling is the result worth reading here.

### Added

- **Pip-installable package.** `pyproject.toml` declares the distribution
  `ewf-geom-opt`, importable as `ewf_geom_opt`, without moving `Source/`. Both
  layouts work: an installed package and a flat checkout, bridged by
  `Source/__init__.py`.
- **Five console scripts**: `ewf-geom-opt`, `ewf-setup`, `ewf-hpc-setup`,
  `ewf-bulk-setup`, `ewf-jobs-check`. Each is a drop-in substitute for running
  the corresponding file from a checkout.
- **`Utilities/` packaged** as `ewf_geom_opt.utilities`, so an installed
  package alone can bootstrap a cluster.
- **Upstream SQD engine** (`sqd.engine: upstream`), running
  `qiskit-addon-sqd`'s own configuration-recovery loop beside the existing
  `legacy` engine, which remains the default. Supports batching
  (`sqd.batching: standard | trim`, the latter via `trim.TrimPolicy` from
  `qiskit-addon-sqd` 0.14.1), pins the Hartree–Fock determinant into every
  subspace to match the legacy engine, and supports restart as a
  fingerprint-verified replay.
- **`sqd.trim_norb_threshold`**, splitting one run's SQD clusters into a
  standard band and a TrimSQD band by orbital count.
- **Job-scheduler layer** (`job_scheduler`) separating the scheduler-specific
  part of a generated job script — resource header, job-id and task-count
  variables, submit command, transient-error rules — from the common body,
  with **Slurm and LSF back ends**. `ewf-jobs-check` diagnoses LSF runs as
  well as Slurm.
- **`prune_scratch`** extended to the `SCI_SBD` path and the upstream SQD
  engine through a shared `scratch_pruning` module, so `sqd.prune_scratch` and
  `sbd.prune_scratch` cannot drift apart. The upstream engine prunes in two
  stages, because a restart replays the loop and needs the per-batch
  wavefunctions until a loop-completion record exists.
- **GPU SBD `mem:separate` support** on nodes without HMM: the rank split is
  derived from `gpus_per_batch * cpus_per_gpu` rather than hardcoded, OMP
  threads are forced to ≥ 2, and `mpi_flavor` selects the launcher's argument
  style.
- **Opt-in out-of-memory retry** for ext-SQD, resubmitting a failed job on
  more GPUs; and resubmission of an SBD job after a transient scheduler
  failure.
- **Packaging smoke suite** (`tests/`, standard-library `unittest`) and a CI
  workflow running it on both install modes and on Python 3.10 and 3.14,
  including an SQD regression fixture built from the published JCTC campaign.
- **Examples**: four acetone geometry-optimization runs (`EWF-FCI_SQD`,
  `EWF-FCI_SQD_trimSQD`, `EWF-FCI_SCI`, `Unfragmented_SCI`), six unfragmented
  FCIDUMP examples covering SQD, TrimSQD and SCI-SBD on CPU and GPU, a
  reproduction of the JCTC 2026 Trp-cage data from the stored files, and a
  CCSD T1/D1 multireference diagnostic over all 303 Trp-cage clusters.
- **Documentation**: `Documentation/INSTALL_SBD.md` (building SBD, CPU and
  GPU), the two install profiles, how to clone without the archived Trp-cage
  campaign, and the split-import hazard the flat-mode bridge creates.
- This `CHANGELOG.md`.

### Changed

- `run_mode: fcidump` examples use `sqd.engine: upstream` rather than relying
  on the legacy-engine fallback.
- The shipped CCF inputs point at MIQuLab's **shared December 2026 SBD
  deployment** under `/mnt/isilon/w_ccls/merzklab/Softwares` instead of
  individual personal builds.
- `calculation_setup.py` asks whether a cluster's run folders use the
  installed package or flat `Source/` copies.
- The Trp-cage directories are named for **what they are and when they ran**
  (`GPU_SBD_Tight_Davidson_July_2026/`, `T1_Diagnostic_November_2026/`)
  rather than `Latest_Implementation/` and `t1-diagnostic-run/`, which stopped
  being accurate once the code moved on.

### Fixed

- **`SCI_SBD` on GPU failed with a `mem:separate` segfault**, because
  `external_sci.py` did not pass the SBD rank split that `sqd_solver.py`
  already passed. Both builders now always pass it on GPU.
- **`pip install -e .` could not resolve its dependencies.** PyPI's `pyci` is
  an unrelated CI server — the correct distribution is `qc-pyci` — and
  `vayesta` is not on PyPI at all, so it is no longer declared as a pip
  dependency and is installed from git.
- `.gitignore` patterns with trailing comments matched nothing.
- `sqd_solver` diagnostics were written to a logger that was never passed, so
  roughly two dozen messages never reached the log.
- Vayesta's argument parser intercepted the driver's own command line.
- CI could not check this repository out at all: `sparse-checkout` prunes the
  working tree but not the fetch, so every job downloaded all ~6.9 GB of a
  commit's blobs and `actions/checkout` failed with `early EOF` /
  `fetch-pack: invalid index-pack output`. The checkout steps now pass
  `filter: blob:none`.

### Removed

- `Examples/Geometry_Optimization_Runs/Legacy_Code/` (3068 files, 528 MB) and
  `Examples/Unfragmented_SQD_from_FCIDUMP_Legacy/`. The shipped examples are
  now the canonical reference; the comparisons those folders existed to
  support survive as recorded numbers in
  `Examples/Geometry_Optimization_Runs/README.md`.
- `Examples/Geometry_Optimization_Runs/compare_geomopt.py`, which existed only
  to diff against `Legacy_Code/` through a hardcoded path.

[Unreleased]: https://github.com/MIQuLab/ewf-geom-opt/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/MIQuLab/ewf-geom-opt/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/MIQuLab/ewf-geom-opt/releases/tag/v0.1.0
