# EWF-Based Geometry Optimization

Deployment of **geometry optimization driven by Embedded Wave Function (EWF) analytic nuclear gradients**, built on [Vayesta](https://github.com/BoothGroup/Vayesta)-style quantum embedding with FCI / Selected-CI / SCI-SBD / **SQD** (Sample-based Quantum Diagonalization) cluster solvers, [PySCF](https://pyscf.org/) integrals, and a choice of geometry optimizer — [geomeTRIC](https://geometric.readthedocs.io/), [PyBerny](https://github.com/jhrmnn/pyberny), or [Sella](https://github.com/zadorlab/sella). The workflow distributes per-fragment cluster solves over Slurm on an HPC cluster and assembles a global density-matrix whose analytic gradient feeds each optimization step.

The same machinery also drives **large-scale single-point energy calculations**. This is demonstrated here on the **Trp-cage protein**, in both its folded and unfolded conformers, fragmented into 303 clusters with the largest treated by sample-based quantum diagonalization — see [`Examples/Trp-cage_Single_Point/`](Examples/Trp-cage_Single_Point/).

![Applications of the EWF workflow: fragmentation, analytic nuclear gradients, and a protein-scale single-point calculation](Documentation/Images/applications_representation.png)

*Left — a benzidine molecule with translucent colored spheres marking the EWF fragments. Center — the same molecule with red arrows showing nuclear gradients driving the optimization. Right — the Trp-cage protein used for the large-scale single-point demonstration.*

- **This work** — Kaliakin, D.; Shajan, A.; Liang, F.; Li, Z.; Merz, K. M., Jr. *Quantum-Centric Geometry Optimization with Wave-Function-Based Embedding*. [arXiv:2607.16410](https://arxiv.org/abs/2607.16410)
- **Trp-cage single-point simulations** — *Molecular Quantum Computations on a Protein*. [*J. Chem. Theory Comput.* **2026**, *22* (12), 6041–6056](https://pubs.acs.org/jctcce/article/22/12/6041/5166449/Molecular-Quantum-Computations-on-a-Protein)

---

## Related project

This repository is a **sister project** to
[**quantum-fragment-methods**](https://github.com/qiskit-community/quantum-fragment-methods)
in the [Qiskit Community](https://github.com/qiskit-community) organization. Both
develop EWF-SQD — fragment-based quantum embedding with sample-based quantum
diagonalization — with deliberately complementary aims:

| Project | Focus |
|---|---|
| **This project** | Novel, frontier functionality for EWF-SQD: analytic nuclear gradients, geometry optimization, and new density-assembly routes — capability that is still experimental and being established |
| [**quantum-fragment-methods**](https://github.com/qiskit-community/quantum-fragment-methods) | Integrating EWF-SQD into the Qiskit software ecosystem: closer alignment with [`qiskit-addon-sqd`](https://github.com/qiskit/qiskit-addon-sqd), a stable and user-friendly interface, and a containerized deployment |

Methods are explored here and hardened there. If you want a supported, packaged
EWF-SQD implementation to *use*, start with **quantum-fragment-methods**. If you
are interested in the research frontier of the method — gradients, geometry
optimization, new ways of assembling the global density — this is the right
place.

---

## Getting started

```bash
# The compiled stack from conda-forge, on a Python that still has wheels.
# pyscf is sdist-only on PyPI and h5py has no wheel past cp314, so letting
# pip build them needs HDF5/BLAS headers and usually fails on a cluster.
conda create -n ewf -c conda-forge python=3.12 \
    numpy scipy h5py pyscf pyyaml cvxpy threadpoolctl \
    c-compiler cxx-compiler fortran-compiler cmake openblas
conda activate ewf

# Vayesta next: not on PyPI and not on conda-forge, so it is compiled from
# the repository (scikit-build-core -- hence the compilers above)
pip install git+https://github.com/BoothGroup/Vayesta.git

# -b packaging is required until that branch merges: pyproject.toml is not on
# main, so a default clone fails with "does not appear to be a Python project"
git clone -b packaging https://github.com/MIQuLab/ewf-geom-opt.git
cd ewf-geom-opt

# pick ONE, by which cluster solvers you intend to run:
pip install -e ".[sella]"          # classical: FCI / SCI / SCI_SBD / FCI_SBD
pip install -e ".[sella,sqd]"      # quantum-centric: the above + the SQD solver

mkdir my_run && cd my_run
ewf-hpc-setup                      # once per cluster: describes your site, writes submit scripts
ewf-setup                          # interactive: writes a focused config.yaml here
ewf-geom-opt --config config.yaml
```

Check it worked before going further — each of these fails *late and expensively* otherwise:

```bash
python -c "import sys; print(sys.version)"                        # 3.10-3.13
python -c "import h5py, pyscf; print('binaries OK')"
python -c "import vayesta; print('vayesta', vayesta.__version__)"
python -c "import pyci; print(pyci.fullci_wfn)"                   # only with [sqd]
ewf-geom-opt --help | head -3
```

### Which extras

| install | cluster solvers you can run |
|---|---|
| `".[sella]"` | `FCI`, `SCI`, `SCI_SBD`, `FCI_SBD`, `CCSD` |
| `".[sella,sqd]"` | all of the above **+ `SQD`** |

The `sqd` extra is what pulls in Qiskit, `qiskit-ibm-runtime`, `qiskit-addon-sqd` (pinned), `ffsim`, `rustworkx` and `qc-pyci`.

`sella` is the default geometry optimizer; swap it for `geometric` or `berny` if you set `geomopt.optimizer` to one of those.

**The `SCI_SBD`, `FCI_SBD` and `SQD` solvers all additionally need the external SBD eigensolver**, a separate C++/MPI build that is not a Python package — neither extra provides it. From a pip install alone, the solvers that run are `FCI`, `SCI` and `CCSD`.

### Three things that bite

**Vayesta is a prerequisite, not a dependency.** No `vayesta` distribution exists on PyPI *or* conda-forge, so naming it in `pyproject.toml` only made `pip install` fail with `No matching distribution found for vayesta`. It is built from its repository, as above, which is why the conda line installs compilers. The driver imports it at module scope, so it is needed for *every* run mode — without it even `ewf-geom-opt --help` fails.

**Use Python 3.10–3.13.** `pyproject.toml` says 3.10+, but the binary dependencies set the real ceiling: `h5py` has no wheel past cp314, `qc-pyci` none past cp313, and `pyscf` ships no wheels at all. On a newer interpreter pip silently switches to building them from source and dies with `error: libhdf5.so: cannot open shared object file`. Taking them from conda-forge, as above, avoids this entirely.

**`qc-pyci`, not `pyci`.** The `sqd` extra needs theochem's PyCI, published as `qc-pyci`. PyPI's `pyci` is an unrelated package (a CI server); both import as `pyci`, so an environment carrying the wrong one shadows the right one and ext-SQD fails only after the whole SQD loop has run. If you are upgrading an older environment, `pip uninstall -y pyci` first.

> **⚠️ On macOS, `qc-pyci` installs successfully and then cannot be imported.** It ships no macOS wheels, and its sdist contains a *prebuilt Linux `_pyci.so`* instead of compiling its C++ — so pip happily repackages an ELF binary into a `macosx_arm64` wheel and `import pyci` dies with `slice is not valid mach-o file`. Building from the repository does not help (its `setup.py` compiles nothing), and the real `make` build fails against libc++. **ext-SQD is Linux-only.** On macOS set `sqd.ext_sqd: false`; PyCI is imported lazily, so everything else — plain SQD, all classical solvers, the test suite — works without it. [Details](Documentation/Installation.md#-macos-qc-pyci-cannot-be-made-to-work-so-ext-sqd-is-linux-only).

### Cloning without the 6.4 GB Trp-cage archive

A full clone is **~6.9 GB**, of which `Examples/Trp-cage_Single_Point/` is **6.4 GB** — the archived miniprotein campaign. If you are not re-running Trp-cage, skip it and you are down to **~470 MB** of files plus ~370 MB under `.git/` (**~840 MB on disk**):

```bash
git clone -b packaging --filter=blob:none --sparse \
    https://github.com/MIQuLab/ewf-geom-opt.git
cd ewf-geom-opt
git sparse-checkout set --no-cone '/*' '!/Examples/Trp-cage_Single_Point/'
```

You still get `Source/`, `Utilities/`, `tests/`, `Documentation/`, `Examples/HPC_Settings/` and the whole of `Examples/Geometry_Optimization_Runs/` (acetone), so `pip install -e .` and every acetone example work normally. Add `--depth 1` if you do not need history. To bring Trp-cage back later, `git sparse-checkout disable`.

> **`-b packaging` is required for now.** `pyproject.toml` lives on the `packaging` branch and the default branch is still `main`, so a clone without `-b` checks out `main` — which has no `pyproject.toml`, and `pip install -e .` then fails with *"does not appear to be a Python project"*. Already cloned without it? `git checkout packaging` in place is enough; the sparse configuration carries over. Drop the flag once `packaging` is merged.

### Without installing at all

Copying `Source/*.py` into the run folder and calling `python EWF-CI_Geom_Opt_HPC.py --config config.yaml` remains supported, and is how every campaign under [`Examples/`](Examples/) was run. The dependencies are the same; only the console scripts are missing. See [Installation](Documentation/Installation.md).

---

## Repository layout

| Path | Contents |
|---|---|
| [`Source/`](Source/) | Driver, gradient code, Λ-relaxation module, cluster solvers, HPC-settings loader, interactive config generator |
| [`Examples/`](Examples/) | Example outputs and config files |
| [`Utilities/`](Utilities/) | Standalone analysis tools — Slurm / LSF job diagnostics, geometry comparison, fragmentation-effect analysis (each documented in [`Utilities/README.md`](Utilities/README.md)) |
| [`tests/`](tests/) | Packaging smoke suite — standard-library `unittest`, no framework needed: `python -m unittest discover -s tests` |
| [`Documentation/`](Documentation/) | Full documentation, split by topic (see *Documentation* below) |
| [`Documentation/Images/`](Documentation/Images/) | Centralized image folder — every figure referenced from any README in this repository lives here |
| [`CHANGELOG.md`](CHANGELOG.md) | Release notes: what changed for users of the driver, newest first |

### Source files

| File | Role |
|---|---|
| `EWF-CI_Geom_Opt_HPC.py` | Main driver: run-mode dispatch, fragment construction, Slurm orchestration, RDM assembly dispatch, optimizer backends (geomeTRIC / PyBerny / Sella) |
| `fcidump_input.py` | `run_mode: fcidump`: reads an existing FCIDUMP as the whole Hamiltonian (no geometry, no AO basis, no SCF), refuses open-shell / unrestricted dumps, and reports whether the dump's orbital order is the aufbau order that `SCI` / `SCI_SBD` / `SQD` start selecting from |
| `embedding_lagrangian.py` | `rdm_t_lambda` assembly: global effective amplitudes + Λ (Z-vector) relaxed density |
| `isolated_casci_gradient.py` | Analytic gradients: the EWF gradient `build_ewf_grad` (integral derivatives + CPHF orbital response) and the full-system CASCI gradient `build_grad` |
| `external_sci.py` | `SCI_SBD` solver: PySCF Selected-CI growth with the external SBD eigensolver (CPU or GPU), driven through files and per-cycle Slurm sub-jobs |
| `cluster_ccsd.py` | `CCSD` cluster solver (semicanonical cluster orbitals, in-process) and the T1 / D1 amplitude diagnostics behind `run_task: t1_diagnostic` |
| `sqd_solver.py` | `SQD` solver: sample-based quantum diagonalization — quantum-sampled bitstrings drive an iterative SBD subspace-recovery loop (one Slurm job per parallel batch) followed by a final ext-SQD SBD job with PyCI single-excitation augmentation |
| `sqd_quantum_sampling.py` | Quantum-sampling source for `SQD`: either reuses a pre-collected `count_dict.txt` or runs an LUCJ ansatz on an IBM Quantum backend via Qiskit IBM Runtime + ffsim |
| `zigzag_layout.py` | Heavy-hex zigzag physical-qubit layout selector used by the LUCJ ansatz when `SQD` samples on the fly |
| `sbd_wrapper.py` | Parser for the external SBD solver's output — energies, timings, Davidson iteration counts |
| `scratch_pruning.py` | Shared `prune_scratch` vocabulary for every SBD-backed solver: the three levels and the list of files no code path reads back, so `sqd.prune_scratch` and `sbd.prune_scratch` cannot drift apart |
| `hpc_settings.py` | HPC site definitions: loads and normalizes a `<name>_HPC_settings.yaml`, and renders the chosen settings into the `config.yaml` Slurm blocks and `submit_slurm_*` scripts |
| `scheduler.py` | Job-scheduler back ends: the resource header, job-id and task-count environment variables, submit command and transient-error retry rules that differ between Slurm and LSF, kept apart from the scheduler-independent body of every generated job script |
| `resource_probe.py` | Optional peak GPU and host memory sampler attached to every submitted job (DUMP/solve, SBD, SQD); on by default, disabled with `resource_probe: false` |
| `calculation_setup.py` | Interactive generator for a focused `config.yaml` (see [Usage → Generating a config](Documentation/Usage.md#generating-a-config-calculation_setuppy)) |
| `__init__.py` | Makes `Source/` importable as the `ewf_geom_opt` package while keeping the flat-file, copy-into-the-run-folder mode working — and documents why not to mix the two import styles in one process |
| `_cli.py` | Console-script bridge: the driver's filename contains a hyphen, so it cannot be an entry point directly |

---

## Documentation

Full documentation lives in [`Documentation/`](Documentation/):

| Document | Contents |
|---|---|
| [Installation](Documentation/Installation.md) | Installing the package and its extras, plus core and optional dependencies — optimizer backends, GPU-accelerated HF, the external SBD eigensolver, SQD quantum sampling |
| [Theory](Documentation/Theory.md) | The EWF energy, its analytic nuclear gradient, and the density-response term |
| [Density-assembly routes](Documentation/Density_Assembly_Routes.md) | The routes that turn per-fragment solutions into one global density, and how they differ |
| [Run modes and tasks](Documentation/Run_Modes_and_Tasks.md) | What `run_mode` and `run_task` select |
| [Usage](Documentation/Usage.md) | Generating a `config.yaml`, the full option reference, solver and Slurm settings |
| [Running](Documentation/Running.md) | Launching the workflow, worker modes, and restarting an interrupted run |

---

## Examples

**[`Examples/`](Examples/)** — HPC site configurations, a geometry optimization worked end to end on acetone under three solver strategies, the optimized geometries for all 12 molecules of the geometry-optimization paper, and the Trp-cage single-point study. Each area is described in [`Examples/README.md`](Examples/README.md).

---

## Utilities

Standalone helper tools live in [`Utilities/`](Utilities/); each is documented in full in **[`Utilities/README.md`](Utilities/README.md)**.

| Tool | Purpose |
|---|---|
| [`slurm_jobs_check.py`](Utilities/slurm_jobs_check.py) | Post-mortem diagnostic for the workflow's multi-layer Slurm jobs (DUMP / SOLVE / SBD sub-jobs): resolves each JobID, runs `seff`, and explains failures — especially out-of-memory — pointing at the exact config knob to raise. Under LSF it reads the LSF report in each `.out` file instead, and `bjobs` / `bhist` for jobs without one. |
| [`geom_compare.py`](Utilities/geom_compare.py) | Kabsch-aligned RMSD / max-deviation comparison of optimized geometries against a reference structure. |
| [`fragmentation_effect_analysis.py`](Utilities/fragmentation_effect_analysis.py) | Batch comparison of fragmented (EWF) vs. unfragmented optimized geometries across many molecules, emitting an ACS-style LaTeX table + a structure-overlay figure. |
| [`quantum_sampling_effect_analysis.py`](Utilities/quantum_sampling_effect_analysis.py) | Same framework, SQD counterpart: batch comparison of EWF SQD vs. EWF SCI optimized geometries, emitting the same LaTeX table + structure-overlay figure. |
| [`circuit_data_analysis.py`](Utilities/circuit_data_analysis.py) | Collects LUCJ circuit sizes (qubits / 2-qubit depth / CNOT count) for the smallest and largest SQD-treated EWF cluster per molecule, across one or more folders of molecule subfolders; emits a LaTeX table + PDF. |
| [`bulk_calculations_setup.py`](Utilities/bulk_calculations_setup.py) | Interactive **bulk** setup: one ready-to-run folder (code template + geometry + `config.yaml`) per geometry in an input folder, from a single set of answers (reuses `Source/calculation_setup.py`). |

See **[`Utilities/README.md`](Utilities/README.md)** for requirements, usage, options, and output formats.

## Citing this project
If you use the `ewf-geom-opt` in your research, please use the following to cite the appropriate references:

### Software Citation

```bibtex
@software{ewf-geom-opt,
  author    = {Kaliakin, Danil and Shajan, Akhil and Liang, Fangchun and
               Li, Zhen and Merz, Jr., Kenneth M.},
  title     = {{ewf-geom-opt}: {EWF}-Based Geometry Optimization with {SQD} Solver},
  version   = {0.1.0},
  year      = {2026},
  url       = {https://github.com/MIQuLab/ewf-geom-opt}
}
```

### Paper Citation

This software is based on the methodology described by the developers in:

```bibtex
@article{kaliakin2026ewf-geom-opt,
  title   = {{Quantum-Centric Geometry Optimization with Wave-Function-Based Embedding}},
  author  = {Kaliakin, Danil and Shajan, Akhil and Liang, Fangchun and
             Li, Zhen and Merz, Jr., Kenneth M.},
  journal = {arXiv preprint arXiv:2607.16410},
  year    = {2026},
  url     = {https://arxiv.org/abs/2607.16410}
}
```
