# Trp-cage Single-Point Energies

Two generations of this code applied to the same system, so the effect of the
implementation change can be measured rather than asserted.

**Each directory is a snapshot, dated by its folder name.** None of them tracks
the current `Source/`; they record what ran when it ran.

| Directory | When | Contents |
|---|---|---|
| [`JCTC_2026/`](JCTC_2026/) | published | EWF-(FCI,SQD) data as it appears in [*JCTC* **2026**, *22* (12), 6041–6056](https://pubs.acs.org/jctcce/article/22/12/6041/5166449/Molecular-Quantum-Computations-on-a-Protein), plus EWF-CCSD reference data |
| [`GPU_SBD_Tight_Davidson_July_2026/`](GPU_SBD_Tight_Davidson_July_2026/) | 2026-07-31 | Re-run of both conformers: GPU SBD, Davidson at `1e-5`, HF determinant pinned into every subspace |
| [`T1_Diagnostic_November_2026/`](T1_Diagnostic_November_2026/) | 2026-11-03 | **Which clusters are multireference** — CCSD on all 303 clusters of both conformers, giving per-cluster T1/D1 diagnostics and an EWF-CCSD reference energy |
| [`JCTC_2026_Reproduction/`](JCTC_2026_Reproduction/) | 2026-12-10 | **The JCTC 2026 data reproduced from the stored files** — scripts, per-cluster and per-fragment results, and the published and converged values of ΔE |

`JCTC_2026/` and `GPU_SBD_Tight_Davidson_July_2026/` cover the **folded** and
**unfolded** Trp-cage conformers, fragmented into 303 clusters, with the largest
clusters solved by ext-SQD and the rest classically. The system, the basis and
the fragmentation are identical between them; the solver settings are not — see
below.

[`T1_Diagnostic_November_2026/`](T1_Diagnostic_November_2026/) uses the **same fragmentation
again** — same basis, same `bath_threshold` — but solves every cluster with
CCSD. It answers a different question: not what the energy is, but **which
clusters a single-reference solver should not be trusted on**, which is the
prerequisite for interpreting the SCI/SQD numbers the other two directories
report. It also yields an EWF-CCSD reference energy as a by-product. See its
[README](T1_Diagnostic_November_2026/README.md).

---

## What changed between the published run and the July 2026 re-run

Five things differ, not one. They are read off the two runs' own configs — the
published side from all 304 per-cluster `config.yaml` files under
`JCTC_2026/EWF-SQD_FCI_Data/`, which agree unanimously on every row below.

| | published | July 2026 re-run |
|---|---|---|
| SBD processor | **CPU** (`cpus_per_batch: 24`–`48`) | **GPU** (`proc_type: 1`, 1 GPU + 4 CPU ranks per batch) |
| Davidson tolerance | **`1e-4`** — the binary's default, set by no config key | **`1e-5`**, set explicitly |
| HF determinant | **not pinned** — the option did not exist | **pinned into every subspace** (`add_hf_string: true`) |
| Sampling | **3000 samples; 10 batches** | **2000 samples; 4 batches** |
| Energy assembly | **partitioned cumulant** (as `sum_ene.py`) | **`cluster_energy`** |
| SBD binary | three *different* personal builds across the 304 clusters | one build, `…/Zhen/sbd-main/apps/test/diag` |

**1. CPU → GPU, which is what bought the tighter Davidson.** The published runs
were slow enough that the diagonalization had to stop at a loose threshold to
fit 303 clusters into a practical budget. A loose threshold leaves each cluster
energy slightly *above* where it should be. On GPU the same Davidson costs
little enough to run to `1e-5`, so each cluster converges lower and closer to
its CCSD reference — and the gain is concentrated in the **large clusters**,
exactly where a loose threshold hurt most.

**2. The HF determinant is pinned into every subspace.** `add_hf_string: true`
seeds each SQD batch with the Hartree–Fock determinant before the sampled
configurations are added, so no subspace can miss it. The published code had no
such option: a batch that happened not to sample the HF string diagonalized a
subspace without the single most important determinant in it. This matters most
where sampling is thinnest, which is again the large clusters, so its effect and
the tolerance effect are **confounded** in the comparison below — neither this
README nor the data separates them.

**3. The sampling is thinner, not richer.** Samples per batch went from
**3000 to 2000** and the number of batches from **10 to 4**. Each batch is
diagonalized separately, so these do not multiply into one subspace: the right
reading is that every diagonalization now sees a third fewer samples, and there
are fewer independent attempts at it per iteration. By either measure the
re-run had *less* to work with — and the energies still came out lower. Pinning
HF and converging the Davidson evidently bought more than the samples they
replaced. This also means the comparison is *not* a clean eigensolver-only
experiment.

**4. The energy assembly route differs.** The published ΔE is a partitioned
cumulant; the re-run reports `assembly: cluster_energy`. That is a different
way of turning the same per-cluster solutions into a total, so part of the ΔE
shift in the table further down is assembly, not solver. `JCTC_2026_Reproduction/`
holds both routes on the published data and finds them within 9.1e-11 Ha of each
other *there*, but that does not license transferring the equivalence to the
re-run's own clusters.

**5. The published runs used three different SBD builds** across their 304
clusters (`shajana/…`, `k0095864/…`, `shajanak/…`), the re-run one. Both
predate MIQuLab's shared December 2026 deployment, so **neither is reproducible
from the current shared binary** — see
[`../../Documentation/INSTALL_SBD.md`](../../Documentation/INSTALL_SBD.md).

What did *not* change: the geometry, the basis (`sto-3g`), the fragmentation
(303 clusters, `bath_threshold: 1e-5`), the multi-solver split
(`norb_threshold: 13`), and the SQD loop's own convergence criteria
(`iterations: 5`, `energy_tol: 1e-8`, `occupancies_tol: 1e-5`,
`carryover_threshold: 1e-4`, `dprime_cutoff: 1e-5`).

---

## Per-cluster agreement with CCSD

The figures below plot, for every cluster, how far its ext-SQD energy sits from
the CCSD reference for that same cluster:

```
ΔE_tot−frag  =  (E_ext-SQD  −  E_CCSD)  ×  627.509474      [kcal/mol]
```

Clusters are grouped by size (number of molecular orbitals); each point is the
**mean** over all clusters of that size and the error bar is the **standard
deviation** within the group. **Lower is better** — a positive ΔE means the SQD
energy has not come all the way down to CCSD.

- **Red, dashed** — published results (*JCTC* **2026**, *22* (12), 6041–6056)
- **Blue, solid** — `GPU_SBD_Tight_Davidson_July_2026/`, legended *GPU SBD, tight Davidson (July 2026)*

Both curves are ext-SQD data and share the same published per-cluster CCSD
reference, so the *reference* is held fixed. The two runs themselves differ in
all five respects listed above, so the gap between the curves is **not** an
eigensolver-only measurement — tolerance, the pinned HF determinant and the
thinner sampling all contribute, and the data here does not separate
them.

Both figures are regenerated from the tracked data by
[`JCTC_2026_Reproduction/scripts/plot_deltaE_vs_MO.py`](JCTC_2026_Reproduction/scripts/plot_deltaE_vs_MO.py)
(`--check` prints the grouped table and writes nothing). Each point averages
only the clusters that **both** runs solved with ext-SQD — 151 of the folded
and 153 of the unfolded, out of the 154 the re-run sent to SQD — so the two
curves rest on an identical cluster set at every size.

### Folded conformer — the more stable one

![Folded Trp-cage: ΔE vs molecular orbitals](../../Documentation/Images/trpcage_folded_deltaE_vs_MO_avg.png)

*(vector version: [`trpcage_folded_deltaE_vs_MO_avg.pdf`](../../Documentation/Images/trpcage_folded_deltaE_vs_MO_avg.pdf))*

| Cluster size (MO) | 26 | 27 | 28 | 29 | **30** | **31** | **32** | **33** |
|---|---|---|---|---|---|---|---|---|
| Published (red) | −1.71 | 0.12 | 1.77 | 2.65 | **7.60** | **25.24** | **37.49** | **23.37** |
| July 2026 (blue) | −1.59 | 0.07 | 1.05 | 1.45 | **3.85** | **2.59** | **20.73** | **20.33** |

### Unfolded conformer — the less stable one

![Unfolded Trp-cage: ΔE vs molecular orbitals](../../Documentation/Images/trpcage_unfolded_deltaE_vs_MO_avg.png)

*(vector version: [`trpcage_unfolded_deltaE_vs_MO_avg.pdf`](../../Documentation/Images/trpcage_unfolded_deltaE_vs_MO_avg.pdf))*

| Cluster size (MO) | 23 | 25 | 27 | 28 | 29 | **30** | **31** | **32** | **33** |
|---|---|---|---|---|---|---|---|---|---|
| Published (red) | −1.94 | −1.61 | 2.53 | 0.98 | 2.85 | **10.33** | **20.00** | **31.25** | **29.16** |
| July 2026 (blue) | −1.86 | −1.55 | 2.90 | 0.58 | 1.50 | **3.31** | **8.81** | **17.03** | **26.44** |

### How to read them

Both conformers show the same pattern. Below roughly **28 orbitals** the two
curves lie on top of each other — small clusters converge tightly even with a
loose threshold, so there was nothing to improve. Above that the curves separate
sharply, and the blue curve sits well below the red one throughout: at 30
orbitals the deviation from CCSD drops from 7.60 to 3.85 kcal/mol (folded) and
from 10.33 to 3.31 kcal/mol (unfolded).

The **spread narrows** as well, not only the mean — the folded MO=33 group goes
from 23.37 ± 14.17 to 20.33 ± 11.07 kcal/mol. The large-cluster results became
more reproducible, which is the practical meaning of "more robust"; a tighter
Davidson is the most likely cause, but pinning HF would narrow the spread too,
since it removes the batch-to-batch luck of whether the HF string was sampled.

---

## Conformer relative energy

The quantity of physical interest is how much less stable the unfolded conformer
is than the folded one. An unfragmented **DLPNO-CCSD** calculation provides the
reference:

| Method | ΔE (unfolded − folded) | Error vs reference |
|---|---|---|
| **DLPNO-CCSD, unfragmented** (reference) | **52.05 kcal/mol** | — |
| EWF-(FCI,SQD), published | 55.43 kcal/mol | **+3.38** |
| EWF-(FCI,SQD), July 2026 re-run | **52.89 kcal/mol** | **+0.84** |

The error against the unfragmented reference falls from **3.38 to 0.84
kcal/mol** — a fourfold reduction that brings the fragmented calculation to
**within 1 kcal/mol** of the unfragmented result.

This follows from the per-cluster improvement above. The published run
overshot the large-cluster energies in *both* conformers, but not by equal
amounts, so the error did not cancel in the difference. Converging each cluster
properly removes most of that imbalance.

---

## Published and converged values of the JCTC 2026 data

[`JCTC_2026_Reproduction/`](JCTC_2026_Reproduction/) reproduces the published EWF-(FCI,SQD) data from the
files stored in [`JCTC_2026/`](JCTC_2026/) and gives two values of ΔE (partitioned cumulant, the published
assembly route):

| | ΔE (unfolded − folded) |
|---|---|
| Published, reproduced: integrals at 6 significant digits, each Davidson stopped where the published run stopped | 55.4320 kcal/mol |
| Converged: every cluster converged at the published tolerance (1e-4), full-precision integrals | 55.60 kcal/mol |

The difference comes from the SBD build of the published runs (`f0b85ad`, as the authors state): it read the
integrals at 6 significant digits, and in 32 of the 304 SQD clusters its Davidson stopped before convergence
(for CLUST_0104 by its fixed 86,400 s time limit, the only exit in its source that stops an unconverged Davidson
early; the other 31 are consistent with it, not confirmed). See the folder's README.

How this relates to the comparison above: at the published tolerance (1e-4), 272 of the 304 published ext-SQD
runs had converged, and converging the other 32 changes ΔE from 55.43 to 55.57 kcal/mol (6-digit integrals,
CLUST_0104 at full precision). `GPU_SBD_Tight_Davidson_July_2026/` differs from the published runs in all five
respects listed at the top of this README — Davidson tolerance, the pinned HF determinant, thinner sampling
(2000 per batch over 4 batches, against 3000 over 10), its own SQD runs and subspaces, and its assembly route;
how much of the change from 55.43 to 52.89 comes from each has not been determined.

---

## Reproducing the comparison

Everything needed is in this directory. The per-cluster energies are recorded in
each run's driver log under `[driver] Per-cluster energies (heff + eris):`, one
line per cluster in fragment-index order:

```
                   N  E_cluster = -118.3623729597 Ha  [SQD, norb=17]
```

The solver tag distinguishes ext-SQD clusters from classically solved ones, and
`norb` gives the cluster size used to group the points. Each conformer's
assembled total energy — the basis of the relative energy above — comes from the
`[driver] EWF-FCI/SQD energy:` line, which is independent of the per-cluster
analysis.

See [`../README.md`](../README.md) for which large intermediate files are
omitted from these example directories and how to regenerate them.
