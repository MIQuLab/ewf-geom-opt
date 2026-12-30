# Usage

### Job scheduler: Slurm or LSF (`job_scheduler`)

The driver, the SCI_SBD sub-jobs and the SQD sub-jobs submit their jobs through one scheduler layer ([`Source/scheduler.py`](../Source/scheduler.py)). The top-level key `job_scheduler` chooses the back end: `slurm` (the default, so configs without the key behave as before) or `lsf`. It also names the config blocks that hold the job resources and job settings: `slurm:` / `sbd.slurm:` / `sqd.slurm:`, or `lsf:` / `sbd.lsf:` / `sqd.lsf:`. Resource blocks are written in the chosen scheduler's own options and are not translated: a Slurm block holds `#SBATCH` keys (`sbatch:` in the sub-job blocks), an LSF block holds `bsub` options without the dash (`bsub:` in the sub-job blocks):

```yaml
job_scheduler: lsf
lsf:                       # DUMP and per-solver solve jobs
  dump:    {q: normal, n: 2, W: 30, R: "rusage[mem=100] span[hosts=1]"}
  SCI_SBD: {q: normal, n: 2, W: 480, R: "rusage[mem=170] span[hosts=1]"}
sbd:
  lsf:                     # each SBD sub-job
    preamble: |
      source /path/to/env.sh
    bsub: {q: normal, W: 30, R: "rusage[mem=16]", gpu: "gmodel=<LSF GPU model>"}
```

For the sub-jobs the code adds what follows from the parallel layout: `-n` (ranks × threads), `span[ptile=…]` (one host), `-gpu "num=<gpus>:mode=shared:j_exclusive=yes"` (the job's ranks share its GPUs, other jobs do not) and `select[hname!=…]` for hosts excluded by the bad-node retry; `sbd.mpi_flavor` / `sqd.mpi_flavor` (`openmpi` or `mpich`) chooses how `mpirun` passes environment variables (unset, a GPU build is taken as MPICH and a CPU build as Open MPI). With Open MPI under LSF the code also adds `--bind-to none` after `-np`: LSF gives these jobs no cpuset, and Open MPI's default binding put `mpirun -np 1` on core 0 of the host (separate jobs on one host would then share it; inferred, not tested), and on one LSF cluster one such job's time outside SBD's logged phases, mostly the wavefunction dump, went from 690 s to 404 s without the binding; `sbd.mpi_bind_to` / `sqd.mpi_bind_to` sets another `--bind-to` mode, and `''`, `null` or `false` pass none. Under Slurm nothing is added unless `mpi_bind_to` is set; on one Slurm cluster Open MPI's default binding made `mpirun` fail (CPU build), and `mpi_bind_to: none` (or `export OMPI_MCA_hwloc_base_binding_policy=none` in the preamble) avoids it. MPICH is unchanged. LSF memory requests follow the cluster's `RESOURCE_RESERVE_PER_TASK` (`bparams -a`): with `N`, LSF's default, `rusage[mem=]` is per host.

Under LSF, a GPU sub-job checks, before `mpirun`, that CUDA sees the GPUs it asked for (the SBD GPU build divides by the device count) and otherwise records its host and the reason in `mpirun_missing.node` and exits; the driver then resubmits on another host, at most `max_node_retries` times. These node checks are off for Slurm, where they have not been checked; `Slurm.node_checks` in `Source/scheduler.py` turns them on. Under LSF, an SBD sub-job of the SQD solver whose failure says nothing about its inputs (LSF `TERM_ADMIN`, or a UCX timeout abort without an out-of-memory message) is also resubmitted unchanged on another host, at most `transient_retries` times (default 2; in `sqd.lsf`). The job scripts trap the termination signals, so a job killed at its time limit or cancelled (`scancel`, `bkill`) writes `FAILED <rc>`: an untrapped signal made the EXIT trap write `DONE` (seen under both schedulers), and the driver then failed later with "SBD did not report an energy".

A job killed with SIGKILL (the kernel's out-of-memory killer, a failed node) never runs its EXIT trap, so its status file keeps saying `RUNNING`. Two checks find such a job:

- **Without any scheduler query** (both schedulers, on by default): when the job's resources set a time limit (`time` for Slurm, `W` for LSF), the job writes it into its status (`RUNNING <id> <start> limit=<s>`), and a job still `RUNNING` after start + limit + margin is marked `FAILED lost <id> OVERDUE`. The margin is the larger of `deadline_margin` (scheduler block, in seconds; default and minimum 3 hours, smaller values are raised) and the job's own limit: a 16-hour CPU job is left alone until 32 hours after its start. Nothing is cancelled: by then the scheduler has ended the job, and the driver stops waiting for it. The waits check this at most once a minute, from the status files alone. Without a time limit in the resources (the queue's default applies) there is no such check; `deadline_margin: null` turns it off. Raise the margin if the site lets jobs run well past their limit (Slurm `OverTimeLimit`) or limits are extended while jobs run.
- **By asking the scheduler**, at most every `liveness_interval` seconds (scheduler block). Under LSF this is `bjobs`, default 300 s. Under Slurm it is **off by default** (`liveness_interval: 0`), because on some sites the rate of `squeue` / `sacct` queries has destabilised the controller; when set, it is one `squeue -h -t all -u <user>` call per interval covering every job of the user, never more often than every 300 s per driver process (smaller values are raised, with a warning), with up to 20 % random delay added, and 2, 4 then 8 times the interval after a failed query. A job squeue no longer lists counts as ended only after two successive successful calls miss it. Either way, a job that has ended while its status still says `SUBMITTED` / `RUNNING` gets 60 s for a late write, then is marked `FAILED lost <state>`. A sub-job is resubmitted on another host when the end points at the host: under LSF any end, under Slurm `NODE_FAIL` / `BOOT_FAIL` (an out-of-memory or time-limit end is not the node's fault).

### HPC settings (`hpc_settings_setup.py`)

The Slurm/environment specifics of a cluster — SBD executable(s) and MPI launcher(s), how run folders reach the driver (an installed package or flat `Source/*.py` copies; see *Install layout* below), whether the scheduler uses `--account` / `--time` / `--partition` (and the values per job type), one or more GPU models (each with its own SBD build, `cpus_per_gpu`, and `--gpus-per-node` qualifier), and the CPU/GPU module-load + PATH-export environment — live in a per-cluster **`<name>_HPC_settings.yaml`** file. A cluster with LSF instead sets `job_scheduler: lsf` and an `lsf` block (queues and `-W` limits per job category, memory per host or slot and its unit, the SBD sub-job memory) and an LSF `gmodel` per GPU model; the generated configs then hold `lsf` blocks (see *Job scheduler* above), and the submission scripts are `submit_lsf_<name>_*.sh` (`bsub < submit_lsf_<name>_gpu.sh`). Generate one interactively (once per cluster) with [`Utilities/hpc_settings_setup.py`](../Utilities/hpc_settings_setup.py); it writes the settings file plus three matching submission scripts (`submit_slurm_<name>_cpu.sh`, `submit_slurm_<name>_gpu.sh` for GPU SBD, and `submit_slurm_<name>_gpu_hf.sh` for GPU SBD **and** GPU-accelerated HF). The time categories are `{main, dump, fci, parent, sbd}` and the partition categories are `{dump, fci, parent, gpu}`, where `parent` covers the SCI_SBD/SQD orchestrator jobs (and CPU-based child SBD jobs) and `gpu` covers all GPU work (GPU HF and GPU SBD). Two example definitions, [`Examples/HPC_Settings/CCF_HPC_settings.yaml`](../Examples/HPC_Settings/CCF_HPC_settings.yaml) and [`Examples/HPC_Settings/MSU_HPC_settings.yaml`](../Examples/HPC_Settings/MSU_HPC_settings.yaml), ship with the repo — usable as-is or as templates. `calculation_setup.py` and `bulk_calculations_setup.py` discover the `*_HPC_settings.yaml` files in the working directory (falling back to the shipped examples if the working directory has none) and ask which cluster to target; if none are found anywhere they print a message asking you to generate one first.

#### Install layout (`install`)

A run folder reaches the driver in one of two ways, and the `install` block records which one this cluster's runs use, so the generated submit script invokes the driver that is actually there:

```yaml
install:
  mode: package              # package (pip install) | source (Source/*.py)
  env_prefix: ''             # the env holding ewf-geom-opt (package mode)
```

* **`mode: package`** — `pip install ewf-geom-opt`; the run folder holds only inputs and the driver is the `ewf-geom-opt` console script. This is the recommended layout and the default.
* **`mode: source`** — `cp Source/*.py` into each run folder and invoke `python EWF-CI_Geom_Opt_HPC.py`. Still supported, and what every archived campaign used.

In package mode, set **`env_prefix`** to the conda/venv prefix that holds the command (the directory whose `bin/` contains `ewf-geom-opt`). A console script is installed into the same `bin/` as the interpreter that owns it, so one answer pins both the driver *and* `python_executable` — which is why `env_prefix` **derives** `python_executable` as `<env_prefix>/bin/python`, overriding any value set beside it. Both then being absolute, no `conda activate` is needed in the submit script or in the per-fragment sub-jobs.

Leaving `env_prefix` empty keeps the older behaviour: the console script is emitted unqualified, and the environment must already be active when the job starts — the generated script carries a commented `conda activate` for you to complete.

`ewf-hpc-setup` asks this per cluster; `ewf-setup` shows the cluster's answer and lets a single run folder override it, since the same cluster hosts both layouts. (`ewf-bulk-setup` uses the cluster's answer as-is.)

### Generating a config (`calculation_setup.py`)

`config.yaml` spans many options across run tasks, run modes, solvers, the CPU/GPU SBD eigensolver, the SQD quantum-sampling source, and Slurm resources — most of them irrelevant to any single run. [`Source/calculation_setup.py`](../Source/calculation_setup.py) is an interactive generator that asks a handful of questions about the run — first the **run task** (geometry optimization / gradient / energy-only / quantum-circuit size analysis; see [Run tasks](Run_Modes_and_Tasks.md#run-tasks)), then which **HPC settings** to target (discovered from the working directory; see above) and whether this run folder uses that cluster's **install layout** (see *Install layout* above), whether to use **GPU-accelerated HF** and **density fitting** (see *Hartree–Fock acceleration*), the geometry optimizer (geomeTRIC / Sella / PyBerny), the run mode, the geometry file, whether to use per-fragment multi-solver, and which external eigensolver to use (**none / SCI-SBD / SQD**) on **CPU or GPU** (and, for a GPU run on a site with more than one GPU model, which model) — and writes a **focused** `config.yaml` containing only the blocks relevant to that run, with the cluster-specific Slurm/env lines filled in from the chosen HPC settings. (The `circuits` task takes a shortened path: after the run task, the HPC settings, and the HF-acceleration questions it asks only for the geometry and multi-solver choice.) Lines you still need to fill in (geometry, basis, resources) are flagged with `<-- UPDATE`.

Run it **from the folder the calculation will live in** — it discovers `*_HPC_settings.yaml` in the current directory and writes `config.yaml` there:

```bash
cd my_run_folder
ewf-setup                     # installed package (see Installation)
python calculation_setup.py   # or, with the source copied into the run folder
```

If it reports that no `*_HPC_settings.yaml` was found, define your cluster first with `ewf-hpc-setup` (or `python Utilities/hpc_settings_setup.py` from a checkout) — see *HPC settings* above. It writes the settings file and the submit scripts into the same folder, where `ewf-setup` then finds them.

The result is a short, readable template rather than the full option set — the recommended starting point for a new calculation. The reference below documents the individual options it produces.

### Bulk setup (`bulk_calculations_setup.py`)

To run the **same settings across many geometries**, [`Utilities/bulk_calculations_setup.py`](../Utilities/bulk_calculations_setup.py) asks the same setup questions as `calculation_setup.py` once (it reuses `calculation_setup.build_config` from `Source/`, so the configs are identical), preceded by three extra questions: the **input-geometries folder**, the **run-code template folder**, and the **output folder name**. It does *not* ask for a geometry file name — each input geometry is paired with its own run folder. For every geometry file it creates `<output>/<geometry_stem>/`, copies the template's contents in, copies the geometry file in, and writes a `config.yaml` whose `calculation.geometry_file` points at that geometry. See [`Utilities/README.md`](../Utilities/README.md) for details.

The output folder name you give it is resolved against the current directory (an absolute path works too), so run it where the generated run folders should land:

```bash
ewf-bulk-setup                        # installed package
python Utilities/bulk_calculations_setup.py   # or from a checkout
```

Each generated `config.yaml` is a template (fill in `basis`/charge/spin, Slurm resources, and any executable paths per run folder before submitting).

### Configuration

All settings live in the run's `config.yaml`, generated by `calculation_setup.py` — complete examples in [`Examples/Geometry_Optimization_Runs/`](../Examples/Geometry_Optimization_Runs/):

```yaml
ewf:
  bath_threshold: 1.0e-5      # bath truncation threshold
  solver: SCI                 # FCI, SCI, CCSD, SCI_SBD, or SQD cluster solver (single-solver mode)
  sci_select_cutoff: 1.0e-3   # determinant-selection cutoff for SCI / SCI_SBD (ignored by FCI / SQD)
  assembly: rdm_t_lambda      # density-assembly route (see table above)

  multi_solver:               # per-fragment solver selection (see below)
    enabled: true
    norb_threshold: 13        # cluster-size cutoff (total active orbitals)
    high_accuracy_solver: FCI # used when norb <  norb_threshold
    approximate_solver: SCI   # used when norb >= norb_threshold  (FCI / SCI / SCI_SBD / SQD)
    # criterion: norb         # or ndet: compare the determinant count instead
    # ndet_threshold: 10000000  # cutoff for criterion: ndet

calculation:
  run_task: geomopt           # geomopt | gradient | energy | circuits (see Run tasks)
  run_mode: ewf               # ewf | unfragmented_EWF_limit | true_unfragmented | fcidump (see Run modes)
  geometry_file: geometry.txt
  basis: sto-3g
  # fcidump_file: system.fcidump   # run_mode: fcidump ONLY -- the whole Hamiltonian is
  #                                # read from this file, so geometry_file / basis /
  #                                # charge / spin / symmetry and the hf: block below
  #                                # are all omitted (nothing reads them).  Energy only.
  ...

hf:                           # Hartree–Fock acceleration (both optional; default false)
  gpu: false                  # run the initial SCF on GPU via gpu4pyscf
  density_fit: false          # RHF(mol).density_fit(); DF propagates into the Vayesta MP2 bath

slurm:                        # Slurm resources: dump wave + PER-SOLVER solve blocks
  dump: { ... }               # integral/cluster dump wave
  FCI:  { ... }               # solve job for FCI fragments      (light)
  SCI:  { ... }               # solve job for SCI fragments      (light)
  SCI_SBD: { ... }            # solve job for SCI_SBD fragments  (outer orchestrator; more RAM)
  SQD: { ... }                # solve job for SQD fragments      (outer orchestrator; more RAM)

sbd:                          # only used when a cluster solver is SCI_SBD (see below)
  ...

sqd:                          # only used when a cluster solver is SQD (see below)
  ...

geomopt:
  enabled: true
  optimizer: sella            # sella | geometric | berny (see Optimizer backend)
  sella:                      # only the selected backend's block is read
    fmax:  0.1                # eV / Angstrom (max-force convergence)
    steps: 25                 # max optimizer steps
    order: 0                  # 0 = minimisation, 1 = saddle
    internal: true            # use internal coordinates
```

### Hartree–Fock acceleration (`hf`)

The reference RHF that seeds every fragment can optionally be sped up. Both knobs are independent and default to `false` (the classic CPU, four-index-ERI SCF); answer **yes** to both in `calculation_setup.py` for a GPU + density-fitted HF.

- **`density_fit`** — builds `scf.RHF(mol).density_fit()`. Vayesta detects the density-fitted mean field (`mf.with_df`) and **automatically** builds the MP2 / BNO bath from three-index Cholesky-decomposed integrals (CDERIs) instead of the full four-index ERIs, which is the main cost saver for larger clusters. Density fitting introduces a small, well-controlled approximation to the HF (and hence bath) energy; it works on CPU and needs no extra package.
- **`gpu`** — runs the initial SCF on an NVIDIA GPU via [`gpu4pyscf`](https://github.com/pyscf/gpu4pyscf). The converged result is handed back to Vayesta as an ordinary **CPU** mean field (the embedding itself runs on the host), so this only accelerates the SCF step. Requires `gpu4pyscf` on the compute node; the driver raises a clear error if it is selected without it.

Independently of these two options, **every driver SCF also caches the converged AO integrals** — overlap, core Hamiltonian, Fock, and effective potential — as `.npy` files in `hf_npy/` next to `hf.chk`. On restart (or in each DUMP worker) the reused mean field pins these arrays, so the host skips rebuilding them — the `veff` / Fock build is the expensive part for large systems, and it is the data the chkfile does *not* store (see [Restarting an interrupted run](Running.md#restarting-an-interrupted-run)).

### Per-fragment solver selection (`multi_solver`)

Different fragments produce EWF clusters of widely differing sizes, and the optimal cluster solver depends on that size: Selected-CI (SCI) keeps large clusters tractable by truncating the determinant space, whereas full CI (FCI) delivers the exact cluster solution but scales exponentially with the cluster dimension. The `ewf.multi_solver` block lets a single run mix both, choosing the solver **per fragment** from the number of orbitals in that fragment's EWF cluster (`norb` = occupied + virtual active orbitals, the total cluster dimension):

```
norb <  norb_threshold   →   high_accuracy_solver   (default FCI)
norb >= norb_threshold   →   approximate_solver     (default SCI)
```

With the defaults (`norb_threshold: 13`, `high_accuracy_solver: FCI`, `approximate_solver: SCI`), clusters with fewer than 13 active orbitals are small enough to be solved exactly with FCI, while clusters with 13 or more fall back to the cheaper truncated SCI solver. Each solver field accepts `FCI`, `SCI`, `SCI_SBD`, or `SQD` (see below), and SCI / SCI_SBD clusters continue to use `sci_select_cutoff` (the `SQD` solver ignores it and is configured through the dedicated `sqd:` block). The decision is made per cluster *after* its dimension is known (in the cluster-solve worker), and the solver used is recorded per fragment in the `rdm_<i>.h5` output and echoed in the driver's per-cluster energy log.

**Counting determinants instead of orbitals (`criterion: ndet`).** The orbital count is blind to how the orbitals are filled: a cluster of 14 orbitals holding 4 electrons has only C(14,2)² = 8,281 determinants, yet `norb_threshold: 13` routes it to the approximate solver, while clusters of similar orbital count can differ by four orders of magnitude in determinant count. Setting `criterion: ndet` compares the full determinant count C(norb, n_α)·C(norb, n_β), which is what dense FCI and SBD actually store, against `ndet_threshold` (default 10⁷) instead:

```
ndet <  ndet_threshold   →   high_accuracy_solver
ndet >= ndet_threshold   →   approximate_solver
```

`criterion` defaults to `norb`, so existing configs are unaffected, and any other value is refused when the config is loaded. Under either criterion the rule's reason is written to the solve-wave job script's `# multi-solver assignment` comment and the worker's log (`cluster ndet 8,281 < 10,000,000 (norb 14, nelec (2,2)) -> FCI`), and `--task circuits` builds circuits for exactly the clusters the rule sends to the approximate solver.

Set `multi_solver.enabled: false` to disable size-based dispatch entirely; the driver then falls back to single-solver mode and applies `ewf.solver` to every fragment, exactly as before. Existing configs without a `multi_solver` block default to this behavior, so they are unaffected.

### `SCI_SBD`: SCI growth with the SBD eigensolver

In addition to FCI and SCI, any solver role (`ewf.solver`, or either `multi_solver` role) may be set to **`SCI_SBD`** — PySCF's Selected-CI subspace growth with the external [Selected-Basis-Diagonalization (SBD)](https://github.com/r-ccs-cms/sbd/blob/main) binary as the per-cycle eigensolver. It keeps PySCF's determinant-growth machinery (`kernel_float_space` → `enlarge_space`) and replaces **only** the per-iteration diagonalization with the SBD MPI binary, via `external_sci.ExternalEigSelectedCI` (bundled in `Source/`). It is intended for large clusters whose `na × nb` selected space is too big for stock Davidson but tractable for SBD's MPI-distributed tensor-product-basis engine — e.g. `approximate_solver: SCI_SBD` for the clusters above `norb_threshold`. The name carries the **subspace-growth scheme** (SCI) explicitly, so future workflows that pair the SBD eigensolver with a *different* growth strategy can coexist under their own `*_SBD` names.

The SBD eigensolver runs on either **CPU or GPU**, selected by `sbd.proc_type` (`0` = CPU, `1` = GPU). The per-cycle MPI launch layout — rank counts, GPU binding, and the launcher's environment-passing flags — is derived automatically for the chosen backend, so switching between CPU and GPU is a one-line config change.

**Scratch pruning (`sbd.prune_scratch`).** The counterpart of `sqd.prune_scratch`, with the same three levels and the same Tier-1 file list (both read `Source/scratch_pruning.py`, so they cannot drift apart). Measured on one acetone-sized fragment — `norb` 23, four SCI cycles — this path leaves **39.2 MB** of scratch per cluster *per geometry step*: four cycle directories at 7.2 MB each, a `rdm/` directory at 9.2 MB, the FCIDUMP at 200 KB and the warm-start wavefunction at 1.0 MB. About **90% of that is `matrixformwf.txt` dumps**, so `safe` — which removes only the regenerated determinant inputs and the SBD outputs nothing reads back — recovers ~0.25%, exactly as on the SQD engines. `aggressive` is where the saving is: it additionally deletes the wavefunction dump of every cycle **but the latest**, and the `1pRDM.txt` / `2pRDM.txt` texts once `sbd_wrapper.get_rdm1_and_rdm2` has parsed them into memory.

Tier 2 needs no completion record here, unlike the upstream SQD engine, because this path has no mid-solve restart to protect: `_sbd_iter` is an in-process counter, each cycle's SBD job is resubmitted unconditionally rather than skipped when its status file says `DONE`, and a restarted fragment therefore re-runs its growth loop from cycle 1. Nothing ever re-reads an earlier cycle's directory, so a cycle's wavefunction is dead as soon as `_matrixform_to_dense` has turned it into a CI vector. Pruning per cycle rather than at the end also bounds peak disk usage by *one* cycle's dump instead of letting it grow with the cycle count.

Kept at every level: the SBD log, the job status, `slurm.out` / `slurm.err`, the reduced `resource_peak.json`, the FCIDUMP (re-read by every later cycle *and* by the final RDM job), the `sci_converged_wf*` binary the RDM job warm-starts from, and the latest cycle's wavefunction. The last is affordable at one file and stays interpretable after its determinant lists are gone, because SBD writes each line of `matrixformwf.txt` self-describing (`<coeff> # <ia>: <alpha_bits> <ib>: <beta_bits>`). A `matrixformwf.bin` (`sbd.sbd_wf_format: bin`) is not, so a cycle's determinant lists are kept for as long as its `.bin` is. The FCIDUMP and the warm-start binary live at the scratch root and none of the pruners ever descends into it — that is the mechanism, not a coincidence, and a test plants Tier-1-named decoys at the root to keep it so.

Independently of the knob, the final `--rdm 1` job **no longer asks SBD for a wavefunction dump at all**. It never read one: `_matrixform_to_dense` is only ever called on a cycle directory or on `FCI_SBD`'s own work directory, never on `rdm/`, yet `--dump_matrix_form_wf` was being passed by default — so every fragment wrote 7.1 MB (on an acetone-sized cluster, scaling with the converged space) that nothing opened. Not writing it beats pruning it afterwards, and it saves the write as well as the space. This applies at `prune_scratch: none` too.

`FCI_SBD` reads the same knob for its single work directory, with one difference: when `need_civec` is set it keeps its wavefunction dump even at `aggressive`, since in a complete determinant space that file is the returned CI vector's only on-disk form.

SBD is an external binary driven through files, and it submits **one Slurm job per SCI growth cycle** (resources from the `sbd.slurm` block), blocking until each finishes. This nests inside the per-fragment `solve` job, whose own resources come from the per-solver `slurm.SCI_SBD` block — that outer job only orchestrates/waits (few tasks) but needs enough RAM to drive the sub-jobs, while the heavy compute is sized separately via `sbd.slurm`. Selecting `SCI_SBD` therefore **requires** an `sbd:` block in `config.yaml` (executable paths, `proc_type`, performance options, and the per-cycle `sbd.slurm` resources) plus Slurm and the compiled SBD binary; the driver raises a clear error if `SCI_SBD` is selected without it. The SBD-specific options, file-transfer mechanics, and correctness notes (e.g. `ecore` bookkeeping, alpha/beta column orientation) are documented in [`SBD repository`](https://github.com/r-ccs-cms/sbd/blob/main/README.md).

### `SQD`: Sample-based Quantum Diagonalization

Any solver role (`ewf.solver`, or either `multi_solver` role) may also be set to **`SQD`** — [Sample-based Quantum Diagonalization](https://github.com/Qiskit/qiskit-addon-sqd) implemented on top of the same SBD eigensolver as `SCI_SBD`. Where `SCI_SBD` grows its determinant subspace classically (PySCF's `enlarge_space`), `SQD` instead **seeds and grows the subspace from quantum samples** — bitstrings collected from a hardware-efficient LUCJ ansatz on an IBM Quantum backend (or supplied as a pre-collected `count_dict.txt`) — and recovers electron-conserving configurations from them through an iterative configuration-recovery loop. It is intended for clusters whose CI subspace structure is poorly captured by single-reference SCI growth but well-represented by a quantum-sampled trial state.

The driver implementation lives in [`Source/sqd_solver.py`](../Source/sqd_solver.py) (orchestration), [`Source/sqd_quantum_sampling.py`](../Source/sqd_quantum_sampling.py) (sample source), and [`Source/zigzag_layout.py`](../Source/zigzag_layout.py) (heavy-hex qubit placement). For each `SQD` cluster the solver runs a two-stage workflow:

1. **SQD configuration-recovery loop** — over `sqd.iterations` cycles, sub-sample the bitstring counts into `sqd.n_batches` independent batches (Hamming-symmetric post-selection + electron-number recovery), submit **one SBD Slurm sub-job per batch in parallel** to diagonalize each batch's subspace, then carry the high-weight determinants across all batches forward to the next iteration. The loop terminates on energy / orbital-occupancy convergence (`sqd.energy_tol`, `sqd.occupancies_tol`) or after `sqd.iterations` cycles.
2. **ext-SQD finalization** — the recovered subspace is augmented with the single excitations of each surviving determinant (`sqd.ext_sqd_dprime_cutoff` filters by amplitude; `sqd.ext_sqd_expansion`, below, chooses the code that adds them), and a final SBD Slurm job runs with `--rdm 1` to produce the per-fragment 1- and 2-RDMs consumed by the assembly routes (`rdm_t`, `rdm_t_lambda`, `ci_vayesta`, `ci_revised`, `democratic`, `projected_lambda`) — i.e. `SQD` is supported by every density-assembly route. Stage 2 can be turned off with `sqd.ext_sqd: false` — see below.

**What the run log tells you.** Each batch's Slurm job id is reported as it is submitted, along with its working directory, so a wave that stops moving can be traced with `squeue -j <id>` without digging through the scratch (with `job_scheduler: lsf`, the LSF job id, and `bjobs <id>`); bad-node retries, the restart re-parse notice and the "cleared a partial iteration" notice are reported the same way. Expect roughly `sqd.n_batches × sqd.iterations` such lines per fragment. The *detailed* per-batch energy/dimension block is separate and stays behind `sqd.report_batches`, which is off for the fragmented run modes, since a protein single point has hundreds of fragments times batches times iterations of them.

**Plain SQD vs ext-SQD (`sqd.ext_sqd`).** `true` (the default, and the published route) runs stage 2 as described. `false` asks for **plain SQD**: no dominant-configuration selection, no single-excitation expansion, and the answer taken from the configuration-recovery loop's own best subspace. What that costs depends on what the assembly route wants:

| | assembly reads RDMs (`rdm_t`, `rdm_t_lambda`, `projected_lambda`, `democratic`) | assembly reads CI coefficients (`ci_vayesta`, `ci_revised`) |
|---|---|---|
| `ext_sqd: true` | augmented subspace, one SBD job with `--rdm 1` | augmented subspace, one SBD job with `--rdm 0` |
| `ext_sqd: false` | loop's own subspace, one SBD job with `--rdm 1` | loop's own subspace, **no SBD job at all** |

The bottom-right cell is free: the loop's best batch already holds the energy, the amplitudes and both determinant lists for exactly that subspace, so there is nothing left to solve. The bottom-left cell still needs a job because the loop runs `--rdm 0` throughout, so no RDMs exist for its subspace.

The two routes write to **different** directories — `ext_sqd_iter/` and `plain_sqd_final/` — and their root artefacts carry different prefixes (`extSQD_` / `plainSQD_`). That is deliberate: they solve different subspaces, and restart decides whether to reuse a finished job from its status and output files alone, so a shared directory would let a restart with the flag flipped return a result for a subspace it was never asked to solve. An unrecognised value for `sqd.ext_sqd` is a **hard error** rather than a fallback, for the same reason `batching: trim` with `engine: legacy` is: silently running the augmented route for someone who asked for plain SQD would publish ext-SQD numbers under a plain-SQD label.

**Which code adds the single excitations (`sqd.ext_sqd_expansion`).** `qiskit` (the default) uses qiskit-addon-sqd's `fermion.enlarge_batch_from_transitions`, the routine IBM's SBD examples use, applied with every same-spin hop `a†_p a_q` to each spin's dominant strings. A determinant's single excitation changes one spin's string and keeps the other, and SBD solves the product of the unique alpha and beta strings, so this gives the same subspace as expanding each determinant. `pyci` uses [PyCI](https://github.com/theochem/PyCI) (`fullci_wfn.add_excited_dets(1, …)`), as the original ext-SQD did; it needs the optional `pyci` extra and Linux ([Installation](Installation.md#optional-pyci-for-ext-sqd-sqdext_sqd_expansion-pyci)). On four archived MIQuLab ext-SQD runs (15 orbitals / 18 electrons from the legacy, upstream and trim engines, 591–991 strings per spin; 24 orbitals / 16 electrons, 1,497 per spin) the default reproduced PyCI's alpha and beta strings exactly. It processes the strings 256 at a time; at 52 orbitals, 2,000 random strings expanded to 1.35 million in about a second, with a peak memory below 0.7 GB.

Combined with `sqd.batching`, these are two orthogonal knobs giving four methods: plain SQD, SQD + ext-SQD (the published route), TrimSQD, and TrimSQD + ext-SQD.

**When the ext-SQD job runs out of GPU memory (`sqd.ext_sqd_oom_gpus_per_batch`).** The augmented subspace of stage 2 can need more GPU memory than any batch of stage 1, so a layout that fits every batch can still fail there. With `sqd.ext_sqd_oom_gpus_per_batch: <n>` set, `n` greater than `sqd.gpus_per_batch`, and a GPU build (`proc_type: 1`), an ext-SQD job whose `sbd_solver_logfile.log` shows a CUDA memory failure (`out of memory`, `cudaErrorMemoryAllocation`, or `CUDA: Error in cuMemcpy`) is resubmitted with `n` GPUs, then with twice as many while it keeps failing that way, up to `sqd.ext_sqd_oom_max_gpus` (default: `n`, i.e. one retry). The GPU counts tried are `n`, `2n`, `4n`, …, so a maximum between two of them is not itself tried; and the GPUs of the job are requested on one node, as for every SBD job, so the maximum should not be more than one node's GPUs. The last out-of-memory failure is raised as before. On a retry the ranks per GPU are `sqd.ext_sqd_oom_cpus_per_gpu` if set, otherwise the job's rank count divided by the new GPU count (rounded down, at least 1), so the rank count is kept when the GPU count divides it. Each retried attempt leaves its log as `sbd_solver_logfile.<gpus>gpu.log` (the last attempt's log stays `sbd_solver_logfile.log`, and a log from an earlier run is moved to `sbd_solver_logfile.log.earlier`; a later run overwrites these). A rerun with `restart: true` starts again from `sqd.gpus_per_batch`. Unset (the default), with `n` not greater than `sqd.gpus_per_batch` or greater than `sqd.ext_sqd_oom_max_gpus` (both print a note), or with a CPU build, the job is submitted once, as before; any other failure is raised as before. Only the ext-SQD job retries; the batches of stage 1 do not.

**Which loop runs the batching (`sqd.engine`, `sqd.batching`).** Stage 1 above can be driven by either of two engines, selected per run. They produce the same on-disk handover to stage 2, so ext-SQD is unaffected by the choice:

| `sqd.engine` | stage-1 loop | `sqd.batching` |
|---|---|---|
| `legacy` (**default**) | the in-tree loop in `Source/sqd_solver.py`, which produced the published results | `standard` only |
| `upstream` | [`qiskit-addon-sqd`](https://github.com/Qiskit/qiskit-addon-sqd)'s `diagonalize_fermionic_hamiltonian`, with the SBD Slurm fan-out injected as its `sci_solver` | `standard` or `trim` |

`sqd.batching` picks the per-iteration schedule:

- **`standard`** (default) — subsample `n_batches` independent batches, diagonalize each, report the lowest. This is upstream's `StandardPolicy` and matches the legacy loop.
- **`trim`** — **TrimSQD**: diagonalize every batch, keep the highest-weight CI strings of each, merge them, and run *one further* diagonalization over the merged subspace. That merged result is what the iteration reports and what seeds the next one. Costs `n_batches + 1` diagonalizations per iteration instead of `n_batches`, so hold the other knobs fixed when comparing against `standard`. Tuned by an optional `sqd.trim` block (`trim_ratio`, `carryover_threshold`, `carryover_ratio`, `max_strings_per_trim`, `max_carryover`), passed straight to upstream's `TrimPolicy`.

Because the ext-SQD finalization is a post-step rather than part of the loop, the two axes are orthogonal — so **SQD + ext-SQD** and **TrimSQD + ext-SQD** are both just a config choice:

```yaml
sqd:
  engine: upstream      # legacy (default) | upstream
  batching: trim        # standard (default) | trim  -- trim needs engine: upstream
  trim:
    trim_ratio: 0.1
    carryover_ratio: 0.1
  carryover_threshold: 1.0e-4   # forwarded into TrimPolicy when batching: trim
  seed: 20261130        # REQUIRED for engine: upstream with restart (see below)
```

**Per-cluster TrimSQD (`sqd.trim_norb_threshold`).** `sqd.batching` applies to every SQD cluster in the run. To split the SQD clusters themselves — the larger ones on TrimSQD, the smaller ones on the standard schedule — set a size threshold instead:

```yaml
ewf:
  multi_solver:
    enabled: true
    norb_threshold: 13        # below this -> FCI
    high_accuracy_solver: FCI
    approximate_solver: SQD
sqd:
  engine: upstream
  batching: standard          # the baseline the threshold promotes FROM
  trim_norb_threshold: 20     # SQD clusters with norb >= 20 run TrimSQD
```

That gives **three solver layers in one run**: FCI below 13, SQD from 13 to 19, TrimSQD at 20 and above. `Examples/Geometry_Optimization_Runs/EWF-FCI_SQD_trimSQD/` is a worked example on acetone, whose clusters (norb 23, 16, 16, 16 and 8×6) split 1 / 3 / 6.

Each cluster's run log says which schedule it got and why:

```
[SQD] engine: upstream  batching: trim  (norb=23 >= sqd.trim_norb_threshold=20)
[SQD] engine: upstream  batching: standard  (norb=16 < sqd.trim_norb_threshold=20)
```

Restart is safe across the split without any extra care: the loop-completion fingerprint already hashes the *resolved* batching and the cluster's `norb`, so a cluster cannot match a record written under the other schedule. Two combinations are refused outright rather than resolved silently — `trim_norb_threshold` together with `batching: trim` (the baseline it promotes from would already be `trim`, so the threshold could only be a mistake), and `trim_norb_threshold` with `engine: legacy`, which is rejected on the config rather than on the first large cluster hours into a run.

Three caveats. `batching: trim` with `engine: legacy` is a **hard error** rather than a silent fallback, since the legacy loop implements only the standard schedule and quietly ignoring the request would label plain SQD numbers as TrimSQD. `carryover_threshold` is upstream's `StandardPolicy` setting, so upstream refuses it alongside a policy — the driver forwards it *into* `TrimPolicy` instead, and an explicit `sqd.trim.carryover_threshold` wins. And **`engine: upstream` requires `sqd.seed` whenever `calculation.restart` is on** — see below.

**Restart with `engine: upstream` (`sqd.seed` required).** The legacy engine resumes because it owns the loop and persists its own per-iteration state. Upstream owns the loop and offers no resume hook, so restart here is **replay**: the loop runs again and the batches that already finished are served from disk instead of resubmitted. That reconstructs the same subspaces only if the subsampling is reproducible, so the driver **refuses to restart without `sqd.seed`** rather than risk reusing batches computed for different determinants.

Two safeguards make this sound rather than hopeful:

- Each `sci_solver` call writes a `subspace_fingerprint.json` into its `upstream_call_<NNNN>/` directory, recording a digest of the determinants it asked for. On a replay the fingerprint is **verified** before anything is reused, and a mismatch is a hard error naming the call that diverged — because the batch submitter skips any batch whose status reads `DONE` *without inspecting its contents*, so an unverified reuse would produce a confident, wrong energy.
- A run with restart **off** deletes any existing `upstream_call_*` directory before submitting, so a fresh run never silently inherits a previous attempt.

In practice: set `sqd.seed`, and a resumed run picks up at the first incomplete batch. Edit the seed, the sampling input or the solver between runs and the replay is refused, not silently wrong. The ext-SQD finalisation has always been separately resumable and is unaffected.

Like `SCI_SBD`, the SBD sub-jobs run on either **CPU or GPU** (`sqd.proc_type`, with the same `gpus_per_batch` / `cpus_per_gpu` / `cpus_per_batch` knobs and per-cycle `sqd.slurm.sbatch` resources), and the per-cycle MPI launch layout is derived automatically from the chosen backend.

The **quantum-sampling source** is selected by the `sqd:` block:

- `sqd.count_dict_path` (single path) or `sqd.per_fragment_samples: {0: ..., 1: ...}` (per-fragment mapping) — reuses a pre-collected `count_dict.txt`. Can be used for production runs where the same quantum sample drives many geometry steps. This corresponds to a significant approximation which is useful for debugging or single point gradient calculation, but not recommended for actual geometry optimization production.
- `sqd.sample_on_the_fly: true` (plus `sqd.qiskit_backend`, `sqd.default_shots`, `sqd.n_reps`, `sqd.thresh_two_q`, `sqd.thresh_meas`) — every cluster solve runs a fresh LUCJ ansatz + Qiskit `SamplerV2` job on the IBM backend, using the heavy-hex zigzag layout selected by `zigzag_layout.get_zigzag_physical_layout`. Requires `qiskit-ibm-runtime`, `ffsim`, and the IBM account to be configured in the worker's environment.

Selecting `SQD` therefore **requires** an `sqd:` block in `config.yaml` (SBD-binary paths and performance options *and* either a pre-collected sample source or live-sampling credentials, plus the per-batch `sqd.slurm` resources) and the compiled SBD binary; the driver raises a clear error if `SQD` is selected without one. On disk, each cluster's SQD scratch is laid out as `sqd_scratch_<frag>/{fci_dump.txt, count_dict.txt, circuit_metadata.json, logical_circuit.qpy, isa_circuit.qpy, iter_<cycle>/{iteration_summary.json, batch_<b>/{sbd_job.sh, sbd_job.status, slurm.out, slurm.err, matrixformwf.txt (or .bin, see `sbd_wf_format`)}}, ext_sqd_iter/{...same files... + 1pRDM.txt, 2pRDM.txt}}` — the same `sbd_job.{sh,status}` artifact naming as `SCI_SBD`, so the diagnostic tool below discovers and explains SQD failures the same way. Alongside the sampled `count_dict.txt`, each fragment keeps its quantum circuit: `circuit_metadata.json` (qubit count, ISA gate histogram, circuit / two-qubit depth) plus the circuits themselves as QPY — `logical_circuit.qpy` (the logical LUCJ ansatz) and `isa_circuit.qpy` (the transpiled, backend-native circuit that runs); reload either with `qiskit.qpy.load`.

**Per-iteration record and scratch pruning (`sqd.prune_scratch`).** Every recovery iteration writes a durable `iter_<cycle>/iteration_summary.json` — each batch's energy and subspace dimension, which batch was lowest, and that batch's orbital occupancies — so the lowest-energy batch of each iteration is recorded persistently (a restart never overwrites it, unlike the run log) and per-iteration analysis survives without re-reading the wavefunctions. Because that summary makes most per-batch files redundant, `sqd.prune_scratch` trims the iteration scratch to save disk: `none` keeps everything (default); `safe` deletes the regenerated determinant inputs (`AlphaDets.txt` / `BetaDets.txt`), the `sbd_job.sh`, and SBD outputs the workflow never reads (`davidson_energy.txt`, `occ_a.txt`, `occ_b.txt`, `carryover.bin`); `aggressive` additionally keeps only the **lowest-energy** batch's wavefunction dump per iteration and deletes the others'. The dump is `matrixformwf.txt` by default; with `sqd.sbd_wf_format: bin` (or `sbd.sbd_wf_format` for `SCI_SBD`, and for `FCI_SBD` when it dumps the CI vector) SBD writes `matrixformwf.bin`, the amplitudes alone as float64 at full precision, and the code rebuilds their string order from `AlphaDets.txt` / `BetaDets.txt` (unique strings sorted as binary integers, SBD's order with `sbd_shuffle: 0`, which `bin` requires); pruning then keeps a batch's det files for as long as it keeps its `.bin`. Both `sqd.engine` values read either dump. On one LSF cluster one 5,975 x 5,975 batch's dump took 9-20 s and 0.29 GB as `.bin`; as text it is 3.04 GB and took 63-90 s on H100 hosts with SBD's current text writer (299-605 s with an older SBD that flushed every line). With `sqd.sbd_carryover: true` (legacy engine only, `sqd.engine: upstream` raises; needs `sbd_wf_format: bin`, `symmetrize_spin: true`, `sbd_shuffle: 0`, no `max_dim`, and an SBD build with `--carryover_type 4` and the `density_alpha` / `density_beta` log lines, both in SBD's main branch since 2026-12-24) SBD selects the loop's carryover itself, by the loop's own rule (every string in a configuration with |amplitude| >= `carryover_threshold`), and the loop reads each batch's energy, occupancies and carryover from SBD's log and files instead of its dump; the dump of the last iteration's best batch is still read once, after the loop, for the ext-SQD inputs, and so is the overall best batch's when it is another one and the loop's best subspace is returned without a final SBD job (`ext_sqd: false` without RDMs). On one LSF cluster (one fragment, 10 batches x 3,000, 2 iterations, one draw per setting) energies, det files, occupancies (6.1e-15) and ext-SQD inputs and energy (1e-13 Ha) agreed with the loop without it, and the driver's time between the last batch and the summary went from 113 / 257 s to 17 / 9 s (iterations 1 / 2). `sqd.ext_files_format: npy` (default `txt`) writes the three best-batch files ext-SQD reads at the SQD root (both engines) and the three `extSQD_*` / `plainSQD_*` files as `.npy` (`np.save`, full precision) instead of `.txt` (`np.savetxt`), and removes a file of the other format left under the same name; ext-SQD and plain SQD read either. `slurm.out` / `slurm.err`, `sbd_solver_logfile.log`, and `sbd_job.status` are always kept, and pruning always runs *after* the summary is written, so workflow-level restart remains fully functional (it rebuilds loop state from the summaries plus each iteration's best-batch wavefunction).

Under **`sqd.engine: upstream`** the same knob applies to each `upstream_call_<NNNN>/` directory, but it has to prune in **two stages**, because restart for that engine is a *replay* of qiskit-addon-sqd's loop: on every replayed call the solver must hand back a full result — amplitudes included — for **every** subspace, served from those directories. So while the loop is still running, only Tier 1 is removed (after each call); the per-batch `matrixformwf.txt` files (or `matrixformwf.bin` with their `AlphaDets.txt` / `BetaDets.txt`) stay, because a restart would still need them. Tier 1 alone recovers very little — measured on a real run, a batch directory is ~7.4 MB of `matrixformwf.txt` against ~18 KB of everything Tier 1 removes, so ~0.25% against the ~67% the legacy engine achieves with three batches.

Tier 2 is unlocked by the **loop-completion record**. When the loop finishes, the engine writes the result it would otherwise have had to replay for — the best subspace's amplitudes and determinant strings, the per-iteration history, and a SHA-256 fingerprint of the resolved loop parameters plus the contents of the FCIDUMP and the count dictionary — into `upstream_loop_best.npz` and `upstream_loop_complete.json` inside the cluster's SQD work directory. A later restart that matches that fingerprint returns the recorded result and never re-enters the loop, which is both faster and the reason the per-batch wavefunctions become disposable; `aggressive` then deletes them all. The record is written arrays-first with the JSON as the commit marker (via a `.partial` file and an atomic rename), so a crash mid-write leaves no record rather than a half-believable one, and the pruning step **refuses** to run unless a complete record is present — the ordering is enforced in code, not just intended. A fingerprint mismatch (the geometry moved, a parameter changed) is reported as stale and the run refuses rather than guessing; a from-scratch run discards any previous record first, so a run that dies mid-loop can never have an earlier run's answer handed back in its place.

Practical consequence: with `aggressive` under `engine: upstream`, scratch usage grows through a cluster's loop and then drops sharply when it completes, instead of shrinking progressively. A job killed mid-loop keeps its scratch and remains replayable.

### Throttling the solve wave for large systems (`slurm.max_concurrent_solve`)

An `SCI_SBD` or `SQD` solve job is itself a Slurm job that submits and then blocks on its own nested SBD sub-jobs. By default the driver submits **all** per-fragment solve jobs at once, so with many fragments (hundreds) the running parents can occupy the whole per-user Slurm job / GPU budget while waiting for children that then can never be scheduled — a deadlock in which the SBD inputs are written but the SBD jobs sit queued indefinitely. `slurm.max_concurrent_solve` caps how many solve jobs are kept in flight at once, leaving headroom for their sub-jobs: `0` (the default) means unlimited (submit everything, the historical behavior), and a positive value throttles submission, releasing the next fragment only as running ones finish. Only the solve wave is throttled — the DUMP wave spawns no child jobs. Size it so that `max_concurrent_solve × n_batches` stays under your per-user concurrent-job / GPU limit (for example, with `sqd.n_batches: 4` and a 64-job cap, use `16`). It is honored on restart too, so an interrupted large run can be resumed under a throttle without re-running completed fragments.

### Optimizer backend (`geomopt.optimizer`)

The optimization step itself — the rule that turns each `(E, gradient)` into the next trial geometry — is provided by an external optimizer, selected with `geomopt.optimizer`. The EWF energy/gradient evaluation is identical for all three; only the geometry-stepping algorithm changes, so the choice is a one-line edit:

| `geomopt.optimizer` | Backend | Options block | Notes |
|---|---|---|---|
| **`sella`** (default) | [Sella](https://github.com/zadorlab/sella) | `geomopt.sella` | ASE-based; `fmax` (eV/Å) and `steps` drive `Sella.run(...)`, remaining keys go to `sella.Sella(...)` (e.g. `internal`, `order`). |
| **`geometric`** | [geomeTRIC](https://geometric.readthedocs.io/) | `geomopt.geometric` | Internal-coordinate optimizer; keys forwarded verbatim to `geometric.optimize.run_optimizer` (`maxiter`, `coordsys`, `convergence_set`, individual `convergence_*` overrides, …). |
| **`berny`** | [PyBerny](https://github.com/jhrmnn/pyberny) | `geomopt.berny` | Keys forwarded verbatim to `berny.Berny` (`maxsteps`, `gradientmax`, `gradientrms`, `stepmax`, `steprms`, `trust`); thresholds are in atomic units. |

Only the block matching the selected optimizer is read; the others are ignored. Each backend is imported lazily, so only the optimizer you select needs to be installed (`pip install sella ase`, `pip install geometric`, or `pip install pyberny`). All three write the running trajectory to the same `<prefix>_optim.xyz` multi-XYZ file and the same per-step `step_NNN/` layout. Configs without an `optimizer` key default to `sella`.

> The interactive [`Source/calculation_setup.py`](../Source/calculation_setup.py) asks for the optimizer up front and emits only the relevant block.

