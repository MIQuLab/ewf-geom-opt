# SQD regression fixture

This is order-zero prerequisite #2 from
`Code_for_SQD_incorporation/MIQuLab_Modernization.md` §5: *"Build the
regression fixture from published JCTC per-cluster energies."* It exists so
that migrating the SQD route onto upstream's `diagonalize_fermionic_hamiltonian`
— and eventually unpinning `qiskit-addon-sqd` — cannot silently change
published numbers.

| file | what it is |
|---|---|
| [`extract_sqd_reference.py`](extract_sqd_reference.py) | regenerates the statistical reference from the archived campaign |
| `sqd_reference.json` | 304 clusters of published settings and results, ~670 KB, committed |
| [`make_sqd_golden.py`](make_sqd_golden.py) | records / verifies the seeded snapshot of the upstream sampling boundary |
| `sqd_golden.json` | that snapshot, taken against `qiskit-addon-sqd==0.14.1`, committed |
| [`../test_sqd_regression.py`](../test_sqd_regression.py) | the tests that consume both |
| `ext_sqd_pyci_reference.json` | four archived ext-SQD runs made with PyCI (dominant determinants in, PyCI's unique alpha / beta strings out), ~80 KB; consumed by [`../test_ext_sqd_expansion.py`](../test_ext_sqd_expansion.py) |

```bash
python tests/fixtures/extract_sqd_reference.py     # rebuild the reference
python tests/fixtures/make_sqd_golden.py           # retake the snapshot
python tests/fixtures/make_sqd_golden.py --check    # verify it, write nothing
```

The `--check` form is what answers "is it safe to bump `qiskit-addon-sqd`?"

## What the published data turned out to be

A useful surprise: **the published campaign already ran
`diagonalize_fermionic_hamiltonian`.** Each archived cluster carries a
`fermion_local.py` — a 1111-line local fork of upstream's `fermion.py` — and
`run-sqd.py` calls it directly. The fork differs from upstream in exactly three
ways:

1. it takes a `counts` dict instead of a `BitArray`, because all the LUCJ data
   was saved as counts;
2. `sci_solver` is **commented out** and replaced by Slurm submission of each
   batch to SBD through `solver.py`;
3. it gains `workflow_path`, `memory_mb`, `partition`, `ntasks`,
   `submission_delay`, `monitor_delay` for that submission.

Item A is therefore smaller than the plan assumed. It is not "adopt a new
upstream function"; it is "replace a local fork of that function with the
upstream one, reinstating `sci_solver` as the seam that reaches SBD." §5a
already verified the `sci_solver` signature is what the wrapper needs.

Coverage is complete: all **304** SQD-solved clusters (151 folded, 153
unfolded, `norb` 15–33, `nelec` 8–17 per spin) have their `config.yaml`,
`fci_dump.txt`, `count_dict.txt.xz`, `run-sqd.log` and `ext-SQD-run.log`
archived. Nothing is missing, so every cluster is in principle re-runnable.

## The constraint that shapes everything below

**The published runs passed no seed.** `fermion_local.py` declares
`seed: int | np.random.Generator | None = None` and does
`rng = np.random.default_rng(seed)`; `run-sqd.py` never passes one. So batch
subsampling drew from OS entropy, and:

> the published per-batch energies and subspace dimensions are **not
> reproducible bit-for-bit, by construction** — not by us, and not by the
> original authors.

That rules out the obvious fixture ("re-run and compare to 15 digits"). It is
not a flaw in the archive; it is a property of the runs. Three consequences:

1. **Comparisons against published numbers must be statistical.** The reference
   therefore carries the *spread* of the ten batches within each cluster's final
   iteration, which measures the method's own stochastic width and is the floor
   on how tightly any re-run can be expected to agree. Across the 304 clusters
   that within-iteration range is **1.0 kcal/mol at the median and 323 kcal/mol
   at the worst**. A tolerance has to be per-cluster, derived from that column;
   a single global tolerance is meaningless here.

2. **New runs should be seeded.** Today's `sqd_solver.py` already has the knob
   the published runs lacked — `sqd.seed`, wired to
   `np.random.default_rng(seed)` at `Source/sqd_solver.py:1290` and passed into
   `postselect_and_subsample` / `recover_configurations` as `rand_seed`. Setting
   it makes our pipeline deterministic, which is what lets a *future* golden
   reference be compared exactly.

3. **The exact-comparison fixture has to be characterisation, not
   reproduction.** Pick clusters, fix a seed, record what pinned
   `qiskit-addon-sqd==0.14.1` produces, and compare future versions to *that*.
   The published numbers then serve as the physics check (does the energy land
   in the right place?) while the golden snapshot serves as the regression check
   (did upstream's sampling behaviour change?). They are two different jobs and
   should not be conflated. **This is now built — see below.**

## The golden snapshot

`sqd_golden.json`, taken against `qiskit-addon-sqd==0.14.1`.

An earlier draft of this file said the snapshot would need a CCF run. **That
was wrong, and the mistake is worth recording.** The expensive part of SQD is
diagonalising the selected subspace, which does need SBD and GPUs — but the
part *upstream owns* is the **selection**: post-selection by Hamming weight,
configuration recovery, and subsampling. That is pure NumPy. So the boundary
where an upstream bump can silently change our results is fully reproducible on
a laptop, in seconds, as long as the RNG is seeded.

What it pins, per cluster and per batch, as the determinant sets' SHA-256:

| stage | path through `_select_ci_strings` |
|---|---|
| `iter1` | `current_occupancies is None` → `postselect_by_hamming_right_and_left` → `subsample` |
| `recovery` | every later iteration → `recover_configurations` → `subsample` |

The snapshot calls `sqd_solver._select_ci_strings` itself rather than
re-implementing the sequence, so what is pinned is **our usage** of upstream —
including the carryover, spin-symmetrisation and `max_dim` truncation we wrap
around it.

The `recovery` path needs average orbital occupancies, which in a real run come
from the previous iteration's eigenvector and so from SBD. The snapshot derives
them **deterministically** from the post-selected samples instead
(probability-weighted mean occupancy per orbital). They are not any run's
physical occupancies and do not need to be: the job is to pin upstream's
recovery behaviour against a *fixed* input, and a fixed synthetic input does
that exactly as well as a fixed physical one.

Two clusters are used, both the smallest in the campaign (`norb=15`, ~4.0 MB
count dictionaries, ~860k unique bitstrings each): Unfolded CLUST_0151 and
Folded CLUST_0087. `samples_per_batch=250` and `num_batches=3`, far below the
published 3000/10 on purpose — the point is to pin behaviour, not to reproduce
a production subspace.

**NumPy is part of the contract too.** The selection depends on NumPy's random
stream, not only on upstream's code, so the snapshot records the default bit
generator (`PCG64`) and a test asserts it. A NumPy change of default would move
these hashes with `qiskit-addon-sqd` untouched, and that has to be
distinguishable from an upstream regression.

### How to use it when bumping the dependency

```bash
pip install "qiskit-addon-sqd==<new version>"
python tests/fixtures/make_sqd_golden.py --check
```

Clean exit means the selection is unchanged and the bump is safe as far as
determinant choice goes. A non-zero exit lists exactly which cluster, stage and
batch moved. If the change is intended, retake the snapshot and say in the
commit message which upstream change caused it.

## What the tests assert today

Everything in `test_sqd_regression.py` runs with no qiskit, no SBD, no GPU and
no cluster, in under a second:

- **Reference integrity** — 304 clusters, both conformers, every cluster has a
  final ext-SQD energy, and every cluster's `fci_dump.txt` and
  `count_dict.txt.xz` are still on disk, so the fixture stays re-runnable.
- **Published invariants** — two properties that held exactly across the whole
  campaign and so are safe to pin:
  - the loop's minimum energy is **non-increasing** across iterations
    (0 violations in 304 clusters), as a growing subspace requires;
  - every reported subspace dimension is a **perfect square** (3040 of 3040),
    since the dimension is `n_alpha_strs × n_beta_strs` with equal counts.
- **Config-schema drift** — every physical knob the published runs used is
  still expressible in today's `sqd` config block. This is the guard that
  catches *our* refactors rather than upstream's: `dprime_cutoff` has already
  been renamed to `ext_sqd_dprime_cutoff`, and the plan proposes removing
  `carryover_threshold`. If that happens, this test fails and the reference
  records what the published runs needed.

## What the tests cannot assert yet

The numerical re-run. It needs `qiskit-addon-sqd`, the SBD binary, Slurm and
GPUs, and the clusters are not small: `samples_per_batch=3000` gives subspace
dimensions of 36–48 million, so even the smallest cluster here is far past
anything that diagonalises on a laptop. `TestRerun` is skipped unless
`EWF_SQD_FIXTURE_RERUN=1` and the dependencies are importable, and is the
placeholder for that work.

**Recommended next step for that tier:** choose two or three of the smallest
clusters, re-run them on CCF with `sqd.seed` fixed and `qiskit-addon-sqd`
pinned, and commit the result as a golden snapshot alongside this reference.
That is what actually unpins the dependency: once a bump can be checked against
a seeded golden in CI-adjacent time, tracking upstream stops being a gamble.

## One observation worth recording

For **17 of 304** clusters the final ext-SQD energy sits slightly *above* the
lowest energy the iteration loop reached, by up to 7.6e-5 Ha (0.048 kcal/mol).
This is expected rather than wrong: the augmented subspace is grown from one
batch's determinants (`address_for_lowest_energy_batch.txt` holds that
determinant list), so it need not contain the batch that happened to give the
global minimum, and no variational argument spans the two. The reference stores
the delta per cluster as `ext_sqd_minus_loop_min_ha` so the distribution stays
visible; the median is −16.7 mHa, i.e. ext-SQD normally improves things
substantially.
