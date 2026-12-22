# JCTC 2026 reproduction: the published Trp-cage EWF-(FCI,SQD) data from the stored files

This folder reproduces the published EWF-(FCI,SQD) data of [`../JCTC_2026/`](../JCTC_2026/) from the files
stored there. The cluster integrals and the mean field, which the stored data do not keep, are rebuilt with the
repository's own driver ([`Source/`](../../../Source/)) from the conformer's `config.yaml` and structure file in
[`../GPU_SBD_Tight_Davidson_July_2026/`](../GPU_SBD_Tight_Davidson_July_2026/). It gives two values of the conformer relative energy:

| | ΔE (unfolded − folded), partitioned cumulant | how |
|---|---|---|
| **Published, reproduced** | **55.4320 kcal/mol** (from the stored `sum_ene.log` totals: 55.4320; paper: 55.43) | integrals read at 6 significant digits; each ext-SQD Davidson stopped where the published run stopped |
| **Converged** | **55.60 kcal/mol** | every cluster converged at the published tolerance (1e-4), full-precision integrals |

With 6-digit integrals and every cluster converged, ΔE is 55.57 kcal/mol (CLUST_0104 at full precision in both
converged values). All values use the published assembly route (partitioned cumulant, as `sum_ene.py`).

These values were reproduced by running the scripts below from a clean clone: the cluster rebuild and the CCSD
check; the ext-SQD runs of all 304 SQD clusters converged at full precision, of the 303 other than CLUST_0104
converged at 6 digits, and of the 32 stopped clusters at the published step count; and the assembly. The
partitioned-cumulant totals equal those in [`data/logs/`](data/logs/) to all printed digits, and every fragment's
contributions equal those in [`data/`](data/) to 1.1e-11 Ha (partitioned cumulant) and 9.1e-11 Ha (democratic
partitioning).

## Why the two values differ

The authors state that the published runs used SBD built from r-ccs-cms/sbd `f0b85ad` (2025-09-05). Two things
that build does explain the difference:

1. **Integrals at 6 significant digits.** `f0b85ad` passes the FCIDUMP to every MPI rank as text written at
   the default stream precision, and every rank rebuilds the integrals from that text
   (`include/sbd/framework/fcidump.h`, `serializeFCIDump`). SBD fixed this in `63c1c79` (2026-01-17). With
   every cluster converged, the rounding lowers ΔE by 0.03 kcal/mol (55.57 against 55.60).
2. **Davidson stopped before convergence in 32 of the 304 SQD clusters.** `f0b85ad` stops the Davidson,
   printing nothing, when the elapsed time plus the mean step time would exceed `max_time`, fixed at
   86,400 s in that version. For CLUST_0104 (folded) the stored value is our 6-digit run's fourth Davidson step
   (to 1.5e-9 Ha; residual 0.066, against the tolerance 1e-4, after 4 of the 40 steps the options allow), and
   the stored "Time of ext-SQD step" is 123,320 s; in `f0b85ad`'s source the time check is the only exit that
   stops a Davidson at an unconverged step before the 40th. For the other 31 the time check is consistent with
   the stored "Time of ext-SQD step" (all above 93,000 s), but not confirmed, since three converged clusters
   also took more than 93,000 s. Converging these 32 (CLUST_0104 at full precision) moves ΔE from 55.43 to
   55.57.

`f0b85ad` itself, built from its sample Makefile and run on CLUST_0104 with the stored full-precision
`fci_dump.txt`, prints the same first Davidson step as our 6-digit run, residual included
([`data/logs/f0b85ad_clust0104_step0.log`](data/logs/f0b85ad_clust0104_step0.log),
[`data/logs/clust0104_6digit_4steps.log`](data/logs/clust0104_6digit_4steps.log)): it rounds the integrals
and starts from HF (−200.7314570960 Ha, the HF determinant energy with 6-digit integrals; −200.7312746087 at
full precision).

## What is reproduced

With 6-digit integrals:
- the SQD energy of every stored batch, to 7.9e-10 Ha; d′ and the augmented-subspace size, for all 304;
- every published ext-SQD energy is one of our Davidson iterates (the 303 other than CLUST_0104 to 1.1e-9 Ha,
  CLUST_0104 to 1.5e-9): for 272 the converged one, for the 32 in [`data/stop_steps.csv`](data/stop_steps.csv)
  an earlier one.

With the stops emulated as well (the 32 clusters rerun for the published number of steps):
- their ext-SQD energies agree with the stored ones to 1.5e-8 Ha;
- the partitioned-cumulant totals agree with `sum_ene.log` to 3.0e-7 Ha (folded) and 2.7e-7 Ha (unfolded),
  and ΔE (PC) is 55.4320 kcal/mol;
- the democratic-partitioning totals agree to 2.9e-5 Ha (folded) and 2.6e-5 Ha (unfolded); the cause of the
  remainder has not been determined.

The fragment partition is the published one: CCSD on every rebuilt cluster reproduces the stored E(CCSD) in
[`../JCTC_2026/Reference_EWF-CCSD_Data/`](../JCTC_2026/Reference_EWF-CCSD_Data/) to 1.94e-7 Ha, and every SQD
cluster's integrals agree with its stored `fci_dump.txt` up to orbital signs, to 1.7e-6 (one-body) and 1.4e-7
(two-body).

Caveats of the converged value:
- With full-precision integrals, d′ and the augmented subspace of three clusters differ from the published ones
  (folded 118: d′ 265 → 267, 102,961 → 103,601; folded 186: 2,391 → 2,389, 401,982 → 401,714; unfolded 15:
  1,033 → 1,035, 86,069 → 86,101), from the 6-digit coefficients at the d′ cutoff.
- It is converged at the published tolerance (1e-4), not at the tighter one of `GPU_SBD_Tight_Davidson_July_2026/`
  (1e-5), and it uses the published SQD batches and spaces, not the latest run's.

## Data

- [`data/stop_steps.csv`](data/stop_steps.csv): the 32 clusters whose published Davidson stopped early, with
  the number of steps and the step of our 6-digit run that the stored value equals (an uninterrupted run for 31
  of them; for CLUST_0104 its 4-step run). 11 of them are tied between step 0.9 and its restart repeat 1.0, which
  carry the same vector; they are run with 10 steps.
- [`data/cluster_ext_sqd_energies.csv`](data/cluster_ext_sqd_energies.csv): per SQD cluster, the stored
  ext-SQD energy, the reproduced published one, and the converged ones with 6-digit (not run for CLUST_0104) and
  full-precision integrals.
- [`data/fragment_contributions_folded.csv`](data/fragment_contributions_folded.csv),
  [`data/fragment_contributions_unfolded.csv`](data/fragment_contributions_unfolded.csv): per fragment, the
  partitioned-cumulant terms e1 and e2 and the democratic-partitioning energy e_dp, for the three values (the
  full-precision unfolded run has no e_dp).
- [`data/logs/`](data/logs/): the assembly logs behind each value (`published_*`, `converged_6digit_*`,
  `converged_full_*`), and the two CLUST_0104 SBD logs cited above.

## How to run

The scripts are in [`scripts/`](scripts/); each one's header documents every option. They run SBD and the
DUMP workers through launcher prefixes you supply, so they need no particular scheduler. Below, `W` is a work
folder and `SBD_GPU` / `SBD_CPU` are SBD `diag` executables (GPU and CPU builds). Run from `scripts/`.

**1. Rebuild the clusters** (HF and `cluster_NNN.h5` per fragment, with the repository's own driver), per
conformer:

    python rebuild_clusters.py folded $W/folded/rebuild --hf gpu --hf-only        # on a GPU node
    python rebuild_clusters.py folded $W/folded/rebuild --hf-from $W/folded/rebuild/jobs_EWF \
        [--launcher "PREFIX" --parallel N]                                         # 303 DUMP workers
    python ccsd_check.py folded $W/folded/rebuild/jobs_EWF --tol 2e-7              # against the stored E(CCSD)

Without `--launcher` the DUMP workers run one after another in this process (8-22 min and up to 230 GB each);
with it, each runs as `PREFIX python Source/EWF-CI_Geom_Opt_HPC.py --mode dump --frag-idx i`, so `PREFIX` must
block until the fragment is done and pass its output through (e.g. `srun -n 1 -c 8`).

**2. SQD and ext-SQD per SQD cluster** (`run_cluster.sh`, one cluster per call; 151 folded and 153 unfolded
clusters, the `CLUST_NNNN` folders under `../JCTC_2026/EWF-SQD_FCI_Data/<conformer>/SOLVR_SQD/`):

    # published value: 6-digit integrals, converged; and the 32 clusters of data/stop_steps.csv at their step count
    SBD_DIAG=$SBD_GPU PUBEXT_ROUND_FCIDUMP=1 PUBEXT_MAX_TIME=540000 ./run_cluster.sh folded 43 $W/r6
    SBD_DIAG=$SBD_GPU PUBEXT_ROUND_FCIDUMP=1 PUBEXT_STOP_AFTER_STEPS=12 ./run_cluster.sh folded 43 $W/stop
    # converged value: full-precision integrals
    SBD_DIAG=$SBD_GPU PUBEXT_MAX_TIME=540000 ./run_cluster.sh folded 43 $W/full

Folded CLUST_0104 (18,556 strings per spin) needs the CPU build for step 3: run steps 1-2 on a GPU into another
work root, then step 3 on CPU from there, with the same `PUBEXT_ROUND_FCIDUMP` in both, e.g. for the published
value

    SBD_DIAG=$SBD_GPU PUBEXT_ROUND_FCIDUMP=1 PUBEXT_DETS_ONLY=1 ./run_cluster.sh folded 104 $W/stop_dets
    SBD_DIAG=$SBD_CPU SBD_LAUNCHER="mpirun -np 16 --bind-to none -x OMP_NUM_THREADS=4" PUBEXT_ROUND_FCIDUMP=1 \
        PUBEXT_STOP_AFTER_STEPS=4 PUBEXT_FROM_DETS=$W/stop_dets/folded/104 ./run_cluster.sh folded 104 $W/stop

and for the converged value the same without `PUBEXT_ROUND_FCIDUMP=1` and with `PUBEXT_MAX_TIME=540000`
instead of `PUBEXT_STOP_AFTER_STEPS=4` (into `$W/full_dets` and `$W/full`). Each run writes `check.txt` (SQD
energy, d′, augmented size and ext-SQD energy against the stored logs) and fails on an unconverged or wrongly
stopped Davidson.

**3. Assemble** the fragment contributions and totals (FCI fragments are solved here), and ΔE:

    # published value: the 6-digit converged runs, with the 32 stopped clusters taken from $W/stop
    python assemble.py fragments folded $W/folded/rebuild/config.yaml $W/r6/folded out_published_folded.csv \
        --override 043=$W/stop/folded/043 ...  # one --override per folded row of data/stop_steps.csv, 104 included
    python assemble.py delta out_published_folded.totals.json out_published_unfolded.totals.json

For the converged value (55.60) use `$W/full/<conformer>`; for 55.57 use `$W/r6/<conformer>` with
`--override 104=$W/full/folded/104` for folded. Folded needs `--pub-tol 3e-3` in both, since its converged
CLUST_0104 lies 2.2e-3 Ha below the stored, stopped value. `step_match.py` rederives the stop steps of the 31
clusters other than CLUST_0104 from the converged 6-digit work root.

## Requirements

- SBD: a build that has `--savename`/`--loadname` and `--max_time` and the full-precision FCIDUMP broadcast
  (from `63c1c79`); the results here used `ee9d33e`. CLUST_0104 needs the CPU build for step 3: a 1-GPU run
  aborts in the RDM step; its converged run used 16 MPI ranks × 4 threads and about 1.1 TB of memory.
- Python 3.13; PySCF `e47d1279` (GitHub master); Vayesta `1bdce330` (GitHub master); gpu4pyscf-cuda12x 1.8.1
  for the HF on GPU, which the shipped results used (a CPU HF gives a different `hf.chk`; the results have not
  been checked with it).
- Cost of the shipped runs: cluster rebuild about 43-44 job-hours per conformer (303 DUMP workers, 8 cores and
  up to 230 GB each); ext-SQD 16-17 GPU-hours per conformer and mode (1 GPU per cluster); CLUST_0104 step 3
  about 10-12 h converged and 6.2 h for 4 steps on 64 cores; assembly a few minutes.
