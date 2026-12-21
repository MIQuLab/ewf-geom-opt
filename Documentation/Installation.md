# Installation and requirements

The driver has a small **core** that is always needed, plus **optional** components you install only for the features you use — most notably, **you only need the geometry optimizer you intend to run, not all three**.

## Installing

There are two supported ways to get the code, and they can coexist on the same machine.

### 1. `pip install` (preferred)

```bash
# 1. The compiled stack from conda-forge, on a Python that still has wheels.
#    Do NOT let pip build these: pyscf is sdist-only on PyPI, and h5py has no
#    wheel past cp314, so pip compiles them and needs HDF5/BLAS headers.
conda create -n ewf -c conda-forge python=3.12 \
    numpy scipy h5py pyscf pyyaml cvxpy threadpoolctl \
    c-compiler cxx-compiler fortran-compiler cmake openblas
conda activate ewf

# 2. Vayesta -- not on PyPI and not on conda-forge, so it is built from the
#    repository.  It is a scikit-build-core project: the compilers above are
#    what it needs.  Step 1 already satisfies its Python dependencies, so
#    this compiles only Vayesta itself.
pip install git+https://github.com/BoothGroup/Vayesta.git

# 3. This package.  -b packaging is required until that branch merges:
#    pyproject.toml is not on main, so a default clone fails with
#    "does not appear to be a Python project".
git clone -b packaging https://github.com/MIQuLab/ewf-geom-opt.git
cd ewf-geom-opt
pip install -e ".[sella]"            # or ".[sella,sqd]" -- see "Which extras" below
```

> **Supported Python: 3.10–3.13 in practice.** `pyproject.toml` says 3.10+,
> but the binary dependencies set a real ceiling and they fail *late*, during
> a source build, rather than at resolution:
>
> | | newest CPython with a Linux wheel |
> |---|---|
> | `h5py` | **3.14** — on 3.15 pip builds it and needs `libhdf5` (`error: libhdf5.so: cannot open shared object file`) |
> | `qc-pyci` (the `sqd` extra) | **3.13** — above that pip uses the sdist, which does not compile anything: it just repackages the Linux `_pyci.so` it ships, so it works on Linux x86-64 and nowhere else ([details](#-macos-qc-pyci-cannot-be-made-to-work-so-ext-sqd-is-linux-only)) |
> | `pyscf` | *no wheels at any version* — always a source build from PyPI |
>
> Taking numpy, scipy, h5py and pyscf from **conda-forge** sidesteps all of
> this, which is why step 1 above does. On a 3.15 interpreter, `pip install
> h5py`, `pip install vayesta` and `pip install -e ".[sqd,sella]"` all fail
> with the same `libhdf5.so` error, because each one ends up building h5py.
> Installing them in a different order does not help.

#### Already created the environment without the compilers?

A very common near-miss is an environment made like this:

```bash
conda create -n ewf-pkg -c conda-forge python=3.12 numpy scipy h5py pyscf pyyaml
```

That is the hard half, and it is correct — h5py and pyscf are the ones that
hurt to build. Nothing needs recreating; add the rest in place:

```bash
conda activate ewf-pkg
conda install -c conda-forge c-compiler cxx-compiler fortran-compiler cmake \
    openblas cvxpy threadpoolctl
pip install git+https://github.com/BoothGroup/Vayesta.git
pip install -e ".[sella]"             # or ".[sella,sqd]"
```

The compilers are for **Vayesta**, which is a scikit-build-core project built
from source; it has no wheel and no conda-forge package. `pip install` alone
fails on a bare environment with a CMake or compiler error, which reads like a
Vayesta bug but is a missing toolchain. Installing it *after* step 1 means pip
sees numpy, scipy, h5py and pyscf already satisfied and compiles only Vayesta
itself — install it before them and pip pulls its own copies from PyPI,
putting you back in the source-build trap.

#### Verifying the install

Five checks, in the order things break:

```bash
python -c "import sys; print(sys.version)"                    # expect 3.10-3.13
python -c "import h5py, pyscf; print('binaries OK')"           # the conda-forge half
python -c "import vayesta; print('vayesta', vayesta.__version__)"
python -c "import pyci; print(pyci.fullci_wfn)"                # only with [sqd]
ewf-geom-opt --help | head -3
```

The last line is the real test: the driver imports Vayesta, PySCF and h5py at
module scope, so if `--help` prints, the core stack is sound. Note it is *not*
enough on its own — it passes with the wrong PyCI installed, and that failure
surfaces only in the ext-SQD stage of a real run.

#### Cloning without the Trp-cage archive

A full clone is **~7.7 GB** of tracked content. One directory accounts for
**6.7 GB** of it: `Examples/Trp-cage_Single_Point/`, the archived miniprotein
campaign (`JCTC_2026/` 3.6 GB and `GPU_SBD_Tight_Davidson_July_2026/` 3.1 GB,
measured). Everything else in the repository — all the source, the tests, and
the four complete acetone geometry-optimization runs with the six
FCIDUMP examples — comes to about **960 MB** of checked-out files, measured;
budget roughly twice that on disk once git objects under `.git/` are counted.

If you are not re-running Trp-cage, leave it out:

```bash
git clone -b packaging --filter=blob:none --sparse \
    https://github.com/MIQuLab/ewf-geom-opt.git
cd ewf-geom-opt
git sparse-checkout set --no-cone '/*' '!/Examples/Trp-cage_Single_Point/'
```

- `-b packaging` is **required for now.** The packaging work — `pyproject.toml`
  included — lives on the `packaging` branch, and the repository's default
  branch is still `main`. Clone without `-b` and you get `main`, where there is
  no `pyproject.toml` at all, so `pip install -e .` fails with
  `does not appear to be a Python project: neither 'setup.py' nor
  'pyproject.toml' found`. If you already cloned without it, no need to start
  over — `git checkout packaging` in the existing clone is enough, and the
  sparse configuration carries over. Drop `-b packaging` once it is merged.
- `--filter=blob:none` makes it a *partial* clone: file contents are fetched
  on demand rather than up front, so the excluded 6.7 GB is never downloaded.
  GitHub supports this; some other hosts and `file://` paths do not, and git
  prints `filtering not recognized by server` and falls back to a full fetch.
- `--sparse` starts with only the top-level files checked out; the
  `sparse-checkout set` line then adds everything back *except* Trp-cage.
  `--no-cone` is what allows the `!` exclusion pattern.
- Add `--depth 1` if you do not need the history either.

What you keep: `Source/`, `Utilities/`, `tests/`, `Documentation/`,
`Examples/HPC_Settings/`, `Examples/Unfragmented_SQD_from_FCIDUMP_*/` and the
whole of `Examples/Geometry_Optimization_Runs/`, so every acetone example in
[`Examples/Geometry_Optimization_Runs/README.md`](../Examples/Geometry_Optimization_Runs/README.md)
still runs. `pip install -e .` is unaffected: it reads `pyproject.toml`,
`Source/` and `Utilities/`, none of which are sparse-excluded.

To get Trp-cage back later, `git sparse-checkout disable` (and `git fetch
--refetch` if you also used `--depth 1`).

#### Which extras

```bash
pip install -e ".[sella]"            # classical cluster solvers
pip install -e ".[sella,sqd]"        # quantum-centric: adds the SQD solver
```

| install | cluster solvers | needs an IBM Quantum account |
|---|---|---|
| `".[sella]"` | `FCI`, `SCI`, `SCI_SBD`, `FCI_SBD`, `CCSD` | no |
| `".[sella,sqd]"` | the above **+ `SQD`** | yes, when `sqd.sample_on_the_fly: true` |

Take `".[sella]"` for SCI/SBD-driven geometry optimization, and
`".[sella,sqd]"` for the quantum-centric workflow. The `sqd` extra is purely
additive — it does not change how the classical solvers behave — so
installing it when unsure costs only download size.

**Neither extra installs the SBD eigensolver.** `SCI_SBD`, `FCI_SBD` and
`SQD` all shell out to it, and it is a separate C++/MPI build with no Python
packaging; see
[External SBD eigensolver](#external-sbd-eigensolver-only-for-the-sci_sbd--fci_sbd--sqd-solvers)
below. From a pip install alone, the solvers that run are `FCI`, `SCI` and
`CCSD`.

> **Why Vayesta is a separate step.** There is no `vayesta` distribution on
> PyPI. It is therefore *not* listed in `pyproject.toml`'s `dependencies`,
> because listing it would make `pip install -e .` fail here with
> `No matching distribution found for vayesta` — pip cannot install something
> no index carries. Install it from the
> [BoothGroup repository](https://github.com/BoothGroup/Vayesta) first and
> `pip install -e .` resolves cleanly. Sites that build Vayesta against a
> particular BLAS should keep doing so; this project does not pin it.
>
> Vayesta is needed for **every** run, not only `run_mode: ewf`: the driver
> imports it at module scope, so without it even `ewf-geom-opt --help`
> fails with `ModuleNotFoundError: No module named 'vayesta'`. It is a
> prerequisite, not an extra — the only reason it is not in `dependencies`
> is that pip has nowhere to fetch it from.

The project installs as the importable package **`ewf_geom_opt`** and provides five console scripts, each a drop-in substitute for running the same file from a checkout:

| command | equivalent to | what it does |
|---|---|---|
| `ewf-geom-opt --config config.yaml` | `python EWF-CI_Geom_Opt_HPC.py --config config.yaml` | run the workflow |
| `ewf-setup` | `python Source/calculation_setup.py` | generate a focused `config.yaml` |
| `ewf-hpc-setup` | `python Utilities/hpc_settings_setup.py` | define a cluster — **step one at a new site** |
| `ewf-bulk-setup` | `python Utilities/bulk_calculations_setup.py` | one run folder per geometry |
| `ewf-jobs-check` | `python Utilities/slurm_jobs_check.py` | post-mortem Slurm / LSF diagnostics |

Run `ewf-hpc-setup` and `ewf-setup` **in the folder the calculation will live in** — both read and write the current directory, which is where the settings file, the submit scripts and `config.yaml` belong.

Optional feature sets are installed as **extras**, matching the sections below:

```bash
pip install -e ".[sella]"            # Sella + ASE geometry optimizer
pip install -e ".[sqd]"              # SQD quantum sampling stack
pip install -e ".[sqd,sella]"        # both
pip install -e ".[geometric]"        # geomeTRIC optimizer
pip install -e ".[berny]"            # PyBerny optimizer
```

`gpu4pyscf` is deliberately **not** an extra: the correct wheel depends on your local CUDA toolkit (`gpu4pyscf-cuda12x` and similar), so it cannot be pinned here. Install it yourself if you set `hf.gpu: true`.

> **Note on the `sqd` extra.** `qiskit-addon-sqd` is **pinned to an exact version** rather than tracked, because the SQD route's numerical output depends on it and the published results must stay reproducible. Bump it deliberately, not incidentally.

The directories on disk keep their names while the packages import under new ones — `Source/` as `ewf_geom_opt` and `Utilities/` as `ewf_geom_opt.utilities`; `pyproject.toml` maps each. The names differ on purpose, and nothing moved: see [`Source/__init__.py`](../Source/__init__.py) and [`Utilities/__init__.py`](../Utilities/__init__.py).

> **Editable (`-e`) is recommended, but a plain wheel works.** A wheel carries the Python modules of `Source/` and `Utilities/` and nothing else — no [`Examples/`](../Examples/). So the shipped-presets fallback in `calculation_setup.py`, which resolves `Examples/HPC_Settings/` relative to the source tree, finds nothing, and `ewf-setup` asks you to define your own site with `ewf-hpc-setup` first. That is one extra step, and it is the step you should be taking anyway: the presets describe the CCF and MSU clusters, not yours. With `pip install -e .` the repository *is* the install, so the example site definitions and the archived campaigns stay reachable.

### 2. Copy the source next to your run (still supported)

Every archived campaign under [`Examples/`](../Examples/) was run this way, and it remains supported so those runs stay reproducible from their own copied source:

```bash
cp Source/*.py my_run_folder/
cd my_run_folder
python EWF-CI_Geom_Opt_HPC.py --config config.yaml
```

No installation is required for this mode. The modules find each other by placing their own directory on `sys.path`.

> **Do not mix the two import styles in one process.** Because the same file is reachable as both `ewf_geom_opt.external_sci` and `external_sci`, importing it both ways creates two separate module objects that do **not** share module-level state. Scripts and run folders use bare names; notebooks, tests and other library consumers should use `from ewf_geom_opt import ...` throughout. The same applies to `ewf_geom_opt.utilities`, whose tools also import each other by bare name. The reasoning and a reproduction are in [`Source/__init__.py`](../Source/__init__.py).

---

### Checking the install

[`tests/`](../tests/) holds a smoke suite for the packaging itself — that the distribution contains every module, that all five console scripts resolve, and that the import bridge behaves as documented. It needs no test framework (standard-library `unittest`) and runs in about a second:

```bash
python -m unittest discover -s tests -v
```

Modules needing an optional dependency are skipped rather than failed when it is absent, so the suite is useful even in a light environment. It deliberately runs **no calculation** — that needs PySCF and Vayesta and belongs to a campaign. The same suite runs in CI on both install modes and on both ends of the supported Python range ([`.github/workflows/packaging.yml`](../.github/workflows/packaging.yml)).

---

## Dependencies

The sections below list the dependencies themselves, so that they can also be installed by hand — which the copy-the-source mode requires. Each one names the extra that covers it.

### Core (always required)

*Covered by `pip install -e .` — **except Vayesta**, which pip cannot fetch*

- **Python 3** (3.10 or newer)
- [**NumPy**](https://numpy.org/) and [**SciPy**](https://scipy.org/)
- [**PySCF**](https://pyscf.org/) — integrals, RHF, Selected-CI, and analytic gradients
- [**Vayesta**](https://github.com/BoothGroup/Vayesta) — EWF embedding / IAO fragmentation. **Install this one yourself**, from the repository: it is not on PyPI, so it is not in `dependencies` and `pip install -e .` will not bring it.
- [**h5py**](https://www.h5py.org/) — per-fragment cluster / RDM HDF5 dumps
- [**PyYAML**](https://pyyaml.org/) — reading `config.yaml`

```bash
# Prefer conda-forge for the compiled four -- pyscf has no PyPI wheels at any
# version and h5py none past cp314, so pip builds them and needs HDF5/BLAS
# headers.  This is the single most common install failure.
conda install -c conda-forge numpy scipy h5py pyscf pyyaml
pip install git+https://github.com/BoothGroup/Vayesta.git   # not on PyPI

# pip-only is fine on a Python that still has wheels (3.10-3.13) and where
# libhdf5 development headers are present:
pip install numpy scipy pyscf h5py pyyaml
```

### Geometry optimizer backend (install only the one you use)

*Covered by the `sella` / `geometric` / `berny` extras*

The optimizer is imported **lazily**, only when its backend is selected via `geomopt.optimizer` — so an installation that only ever uses one optimizer does **not** need the others (and single-point `gradient` / `energy` / `circuits` tasks need none of them):

| `geomopt.optimizer` | Package |
|---|---|
| `sella` (default) | [Sella](https://github.com/zadorlab/sella) (+ [ASE](https://wiki.fysik.dtu.dk/ase/)) — `pip install sella ase`, or `-e ".[sella]"` |
| `geometric` | [geomeTRIC](https://geometric.readthedocs.io/) — `pip install geometric`, or `-e ".[geometric]"` |
| `berny` | [PyBerny](https://github.com/jhrmnn/pyberny) — `pip install pyberny`, or `-e ".[berny]"` |

### GPU-accelerated HF (optional, only for `hf.gpu: true`)

*Not covered by any extra — install the wheel matching your CUDA toolkit*

- [**gpu4pyscf**](https://github.com/pyscf/gpu4pyscf) — runs the reference SCF on an NVIDIA GPU. Install the build matching your CUDA toolkit, e.g. `pip install gpu4pyscf-cuda12x`. Not needed for the default CPU SCF; density fitting (`hf.density_fit: true`) is independent and works on CPU without it. See [Configuration → Hartree–Fock acceleration](Usage.md#hartreefock-acceleration-hf).

### External SBD eigensolver (only for the `SCI_SBD` / `FCI_SBD` / `SQD` solvers)

*Not covered by any extra — not a Python package*

- The **SBD** binary — a separate C++/MPI build (MPI + OpenMP + BLAS/LAPACK); see [`SBD repository`](https://github.com/r-ccs-cms/sbd). Not needed for the `FCI`, `SCI` or `CCSD` solvers, nor for the `circuits` task.
- An **MPI launcher** (`mpirun`) reachable from the compute nodes.

> **Building it:** [`INSTALL_SBD.md`](INSTALL_SBD.md) is a step-by-step recipe
> for both the CPU and the GPU build, verified on CCF in December 2026. Read it
> before building a GPU copy in particular: the GPU build needs `nvc++`, an
> explicit CUDA version, `mem:separate` and a non-CUDA-aware-MPI flag, and it
> fails in several non-obvious ways without them. It also lists the
> `config.yaml` keys each build needs, and the shared paths to use instead if
> you only want to *use* the MIQuLab build on CCF rather than make your own.

### SQD quantum sampling (only for the `SQD` solver with on-the-fly sampling)

*Covered by the `sqd` extra*

Needed only when `sqd.sample_on_the_fly` is true (drawing fresh samples from an IBM backend); not needed when a pre-collected `count_dict.txt` is supplied:

- [Qiskit](https://www.ibm.com/quantum/qiskit) + [`qiskit-ibm-runtime`](https://github.com/Qiskit/qiskit-ibm-runtime) + [`qiskit-addon-sqd`](https://github.com/Qiskit/qiskit-addon-sqd)
- [`ffsim`](https://github.com/qiskit-community/ffsim), [`rustworkx`](https://www.rustworkx.org/), and [`qc-pyci`](https://github.com/theochem/PyCI)
- a configured **IBM Quantum** account (for live sampling / circuit transpilation)

```bash
pip install qiskit qiskit-ibm-runtime "qiskit-addon-sqd==0.14.1" ffsim rustworkx qc-pyci
```

> **`qc-pyci`, not `pyci`.** theochem's PyCI is published under the
> distribution name `qc-pyci` and imported as `pyci`. PyPI's `pyci` is an
> unrelated package (a CI server) that installs without complaint, so the
> error appears much later, as `AttributeError: module 'pyci' has no
> attribute 'fullci_wfn'` in the ext-SQD stage — after the whole SQD loop has
> been paid for. Upgrading an older environment? `pip uninstall -y pyci` first:
> both occupy the same import name, so the wrong one shadows the right one.

The `qiskit-addon-sqd` version is pinned for the reason given [above](#1-pip-install-preferred); `pip install -e ".[sqd]"` applies the same pin.

#### ⚠️ macOS: `qc-pyci` cannot be made to work, so ext-SQD is Linux-only

`qc-pyci` publishes manylinux / musllinux wheels for CPython 3.10–3.13 and
**no macOS wheels at all**. On macOS the install nevertheless *appears to
succeed*, which is the trap. Three things were tried; all three fail:

| what you try | what happens |
|---|---|
| `pip install qc-pyci` | **Installs cleanly**, then `import pyci` raises `ImportError: dlopen(.../_pyci.so): tried: ... (slice is not valid mach-o file)` |
| `pip install git+https://github.com/theochem/PyCI.git` | **Installs cleanly**, then `import pyci` raises `ModuleNotFoundError: No module named 'pyci._pyci'` |
| `make` in a PyCI checkout (the real build) | Fails to compile — two independent errors, below |

The first row is the one that wastes an afternoon. PyCI's `setup.py` declares
`has_ext_modules() == True` but never compiles anything — the extension is
built by a separate `make`, and the PyPI sdist was packed **after** that make
ran on Linux, so it carries a prebuilt `pyci/_pyci.so`. `file` on the object
installed inside the macOS wheel confirms it: `ELF 64-bit LSB shared object,
x86-64`. pip repackages that Linux binary, tags the wheel
`...-cp312-cp312-macosx_11_0_arm64.whl`, and reports success. Nothing is wrong
with your toolchain; Apple clang was never invoked.

Building from the repository instead compiles nothing either (same `setup.py`),
which is why row two installs a wheel with no extension module in it.

Running `make` by hand does attempt the real compile, and that is where the
actual blocker shows up — PyCI's C++ assumes Linux and libstdc++:

1. `pyci/include/pyci.h` declares `typedef std::pair<ulong, ulong> Hash;` and
   passes `&h.first` to SpookyHash's `uint64 *`. On Linux LP64 `uint64_t` *is*
   `unsigned long`, so these agree; on macOS `uint64_t` is `unsigned long
   long`, so they do not, and the build stops at `onespinwfn.cpp`. This line
   is identical in every release from v1.0.0 to v1.0.3.
2. Patching that typedef gets further and then hits libc++, whose
   `std::sort` / `partial_sort` reject PyCI's `sort_with_arg` proxy iterator
   (`does not provide a subscript operator`, `no matching function for call to
   '__sort3'`). libstdc++ accepts it; libc++ does not.

The second one is not a one-line fix, so **there is no macOS path**. What to
do instead:

- **Run ext-SQD on Linux** — the cluster, a container, or WSL. This is the
  normal case anyway: ext-SQD submits SBD/MPI jobs, which already require the
  cluster.
- **On macOS, set `sqd.ext_sqd: false`.** Everything else works. PyCI is
  imported lazily, only inside the augmentation branch, so a macOS machine
  runs plain SQD, every classical solver, the whole test suite and
  `ewf-geom-opt --help` with a broken or absent PyCI. If you forget, the
  driver says so plainly rather than crashing obscurely:
  `ext-SQD requires the 'PyCI' package ... Set sqd.ext_sqd: false to run
  plain SQD, which needs no PyCI.`

**Linux x86-64 users are unaffected** — the wheel is used on 3.10–3.13, and
even above that the shipped ELF matches the platform, so the sdist path works
by accident. Everywhere, this is the one dependency where "it installed fine"
proves nothing. Check it:

```bash
python -c "import pyci; print(pyci.fullci_wfn)"
```

### Utilities

The standalone tools in [`Utilities/`](../Utilities/) have **their own dependencies** (e.g. Matplotlib / PyMOL / tectonic for the geometry-comparison figures and PDFs), documented separately in [`Utilities/README.md`](../Utilities/README.md).

---

