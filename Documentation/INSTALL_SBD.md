# Installing your own SBD (CPU + GPU) for MIQuLab on CCF

This guide builds a private copy of SBD that works on the `merzk-a100` GPU nodes and on the CPU partitions, and that MIQuLab (`ewf-geom-opt`) can call. It follows the setup already verified on these nodes (December 2026).

If you only want to **use** the shared build, skip to [Using SBD from MIQuLab](#7-using-sbd-from-miqulab) and use the shared paths instead of your own.

## Why the build looks the way it does

The `merzk-a100` nodes have NVIDIA driver 525.60.13 (CUDA 12.0 at most) and a RHEL 8 kernel (4.18). That rules out several defaults:

| Setting | Value | Reason |
| --- | --- | --- |
| GPU compiler | `nvc++` from `nvidia/hpc_sdk/2025/25.9` | SBD's CMake uses `nvc++`-only flags (`-cuda`, `-gpu=`) |
| CUDA version | `-gpu=cuda12.9` | NVHPC 25.9 defaults to CUDA 13.0, which the 525 driver cannot run |
| GPU architecture | `-DSBD_GPU_ARCH=cc80` | A100 |
| Memory mode | `-Dsbd_memory_mode=separate` | The default `mem:unified` needs HMM (newer driver + kernel 6.1.24+) |
| MPI | `-DSBD_NON_CUDA_AWARE_MPI=ON` | conda's MPICH is not CUDA-aware |
| CUDA compat libraries | never | The 525 driver is not a supported forward-compat branch |
| OpenMP threads (GPU run) | 2 or more per rank | The GPU build aborts with `OMP_NUM_THREADS=1` |
| Rank split (GPU run) | `adet * bdet * task` = number of ranks | SBD's default split segfaults on this GPU build |

## 0. Choose your paths

Pick an install location **before** you start: conda environments cannot be moved after creation, and SBD records the library path at build time. Use a real path (not one that only works through a symlink in your home directory).

```bash
export T=$(readlink -f <your install folder>)   # e.g. a folder in your beegfs or isilon space
export SBDENV=$T/sbd-env                         # conda env with MPICH, OpenBLAS, compilers (or your ewf env's path, see step 1)
export SBD=$T/sbd                                # SBD source and builds
export SHARED=/mnt/isilon/w_ccls/merzklab/Softwares   # the verified shared install (source + tests)
mkdir -p $T
```

Set these again in every new terminal.

## 1. Create the conda environment

Any conda works (your own Miniforge is fine). You can either put SBD's dependencies into your existing `ewf` environment or give them an environment of their own. For a personal install either works; the shared install in `$SHARED` uses a separate environment only so that it does not depend on anyone's `ewf`.

- **Same environment:** set `SBDENV` to your `ewf` environment's path (`conda env list` shows it) and install the packages below into it with `conda install -p $SBDENV ...` instead of `conda create`. The pinned versions are the ones the verified `ewf` environment already had, so they should not conflict.
- **Separate environment:** create it with `-p <path>`, not `-n <name>`. A `~/.condarc` with `envs_dirs` silently redirects `-n` environments elsewhere.

Pinned versions (the verified set):

```bash
conda create -y -p $SBDENV -c conda-forge \
  "mpich=5.0.2" \
  "openblas=0.3.34" "libopenblas=0.3.34" \
  "libblas=3.11.0=*openblas" "liblapack=3.11.0=*openblas" \
  "c-compiler=2.0.0" "cxx-compiler=2.0.0" \
  "cmake=4.5.1"
```

Check it:

```bash
ls $SBDENV/bin/{mpirun,mpicc,mpicxx}
$SBDENV/bin/mpicxx -show | awk '{print $1}'      # expect x86_64-conda-linux-gnu-c++
ls $SBDENV/bin/ | grep -E "conda-linux-gnu-(gcc|c\+\+)$"
```

If the compiler names differ, use the names you see in steps 3 and 4.

Do **not** `conda activate` this environment for the builds below. Use a clean shell and put its `bin` and `lib` on the paths explicitly, as shown.

## 2. Get the SBD source

Copy the verified source from the shared install (without its build folders, whose CMake caches hold other paths):

```bash
rsync -a --exclude 'build*' $SHARED/sbd/ $SBD/
```

You can also clone the upstream repository instead:

```bash
git clone https://github.com/r-ccs-cms/sbd.git $SBD
```

Upstream may be a newer version than the verified shared copy, so its build options or results can differ from this guide (for example CMake options, the memory-mode setting, or the `diag` command-line flags). If you run into any difficulties with it, let me know.

## 3. Build the CPU version (login node)

```bash
conda deactivate; conda deactivate               # until no (env) is shown
module purge
module load slurm/slurm/23.11.10 boost/1.85.0
unset CPATH CPATH_modshare MPI_HOME MPI_RUN LD_RUN_PATH LD_RUN_PATH_modshare CC CXX
export PATH="$SBDENV/bin:$PATH"
export LD_LIBRARY_PATH="$SBDENV/lib:$LD_LIBRARY_PATH"

mkdir -p $SBD/build_cpu && cd $SBD/build_cpu
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$SBDENV" \
  -DCMAKE_C_COMPILER="$SBDENV/bin/x86_64-conda-linux-gnu-gcc" \
  -DCMAKE_CXX_COMPILER="$SBDENV/bin/x86_64-conda-linux-gnu-c++" \
  -DMPI_C_COMPILER="$SBDENV/bin/mpicc" \
  -DMPI_CXX_COMPILER="$SBDENV/bin/mpicxx" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,$SBDENV/lib" \
  -DSBD_GPU_BACKEND=none
make -j 8
```

Check that it finds its libraries without any environment set:

```bash
CPUDIAG=$SBD/build_cpu/apps/chemistry_tpb_selected_basis_diagonalization/diag
readelf -d $CPUDIAG | grep -iE "rpath|runpath"                            # contains $SBDENV/lib
env -u LD_LIBRARY_PATH ldd $CPUDIAG | grep -iE "mpi|blas|lapack|not found"  # all from $SBDENV/lib
```

## 4. Build the GPU version (on a GPU node)

```bash
srun -p merzk-a100 -n 1 --cpus-per-task=16 --gpus=1 --mem=64G --time=01:30:00 --pty bash
conda deactivate; conda deactivate
module purge
module load slurm/slurm/23.11.10 nvidia/hpc_sdk/2025/25.9 boost/1.85.0
unset CPATH CPATH_modshare MPI_HOME MPI_RUN LD_RUN_PATH LD_RUN_PATH_modshare CC CXX
# set T, SBDENV, SBD again (step 0), then:
export PATH="$SBDENV/bin:$PATH"
export LD_LIBRARY_PATH="$SBDENV/lib:$LD_LIBRARY_PATH"
which nvc++                                                  # .../hpc_sdk/2025/25.9/.../nvc++
echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep compat         # must print nothing
```

Configure:

```bash
mkdir -p $SBD/build_gpu_sep && cd $SBD/build_gpu_sep
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$SBDENV" \
  -DCMAKE_CXX_COMPILER=nvc++ \
  -DCMAKE_CXX_FLAGS="-I$SBDENV/include -gpu=cuda12.9" \
  -DCMAKE_EXE_LINKER_FLAGS="-gpu=cuda12.9 -L$SBDENV/lib -Wl,-rpath,$SBDENV/lib -lmpicxx -lmpi" \
  -DSBD_GPU_BACKEND=thrust \
  -DSBD_GPU_ARCH=cc80 \
  -DSBD_NON_CUDA_AWARE_MPI=ON \
  -Dsbd_memory_mode=separate
```

Before building, confirm the memory mode. It must say `mem:separate`; if it says `mem:unified`, stop and recheck the cmake line.

```bash
grep -o 'gpu=cc80,[^ ]*' apps/chemistry_tpb_selected_basis_diagonalization/CMakeFiles/tpb_diag.dir/flags.make
```

Build and check:

```bash
make -j 8
GPUDIAG=$SBD/build_gpu_sep/apps/chemistry_tpb_selected_basis_diagonalization/diag
readelf -d $GPUDIAG | grep -iE "rpath|runpath"         # contains $SBDENV/lib
ldd $GPUDIAG | grep -iE "mpi|blas|not found"           # mpi/blas from $SBDENV/lib, no "not found"
```

The GPU binary still needs `module load nvidia/hpc_sdk/2025/25.9` at run time (it provides `libcudanvhpc` and `libcudart.so.12`).

## 5. Test the build

`$SHARED/sbd-test` holds a template test script and the small test system. As shipped, `test_sbd_mpi.sh` points at the **shared** MPI (`SBDENV`) and the **shared** SBD (`SBD`), so it tests the shared install. To test your own build, copy it and change three lines:

```bash
mkdir -p ~/sbd-test && cp $SHARED/sbd-test/{test_sbd_mpi.sh,fcidump.txt,1e-3-alpha.txt} ~/sbd-test/
cd ~/sbd-test
# In test_sbd_mpi.sh, set:
#   export SBDENV="<your $SBDENV>"     # your MPI + libraries
#   SBD=<your $SBD>                     # your SBD source/build folder
#   TESTDIR=$HOME/sbd-test              # where the test files are
```

Run it on a GPU node, with no conda environment active:

```bash
srun -p merzk-a100 -n 1 --cpus-per-task=16 --gpus=1 --mem=64G --time=01:00:00 --pty bash
conda deactivate; conda deactivate
bash ~/sbd-test/test_sbd_mpi.sh
```

Expected output, from the verified shared build. Timings will vary, and energies may differ in the last two or three digits:

```text
EXE  NP  OMP  a/b/t        EXIT   TIME_s    ENERGY                 NOTE
----------------------------------------------------------------------------------------------------
CPU  1   2    default      0      2.2       -78.06081692317909     ok
GPU  1   2    default      0      1.6       -78.06081692317908     ok
GPU  1   1    default      1      1.6       -                      Error: omp_get_max_threads() == 1; host-side work needs Open
CPU  2   2    default      0      1.8       -78.06081692317909     ok
GPU  2   2    default      139    1.8       -                      SEGFAULT
CPU  4   2    default      0      1.7       -78.06081692317909     ok
GPU  4   2    default      139    2.1       -                      SEGFAULT
CPU  8   2    default      0      2.0       -78.06081692317913     ok
GPU  8   2    default      139    2.7       -                      SEGFAULT
CPU  2   2    2/1/1        0      1.9       -78.06081692317909     ok
GPU  2   2    2/1/1        0      2.0       -78.06081692317909     ok
CPU  2   2    1/2/1        0      1.9       -78.06081692317908     ok
GPU  2   2    1/2/1        0      2.0       -78.06081692317913     ok
CPU  2   2    1/1/2        0      2.1       -78.06081692317917     ok
GPU  2   2    1/1/2        0      1.9       -78.06081692317913     ok
GPU  1   8    default      0      1.7       -78.06081692317912     ok
GPU  1   16   default      0      1.7       -78.06081692317906     ok
CPU  8   2    2/2/2        0      1.9       -78.06081692317909     ok
GPU  8   2    2/2/2        0      3.5       -78.06081692317906     ok
CPU  8   2    4/2/1        0      2.0       -78.06081692317908     ok
GPU  8   2    4/2/1        0      3.8       -78.0608169231791      ok
```

Two kinds of failure in this table are expected and mean the build is fine:

- **GPU with 1 OpenMP thread** (`EXIT 1`, `omp_get_max_threads() == 1`): the GPU build refuses to run with a single thread per rank, because its host-side work needs at least 2. This row checks that the guard works; in MIQuLab, set `sbd_omp_threads` to 2 or more.
- **GPU with 2, 4 or 8 ranks and the default split** (`EXIT 139`, `SEGFAULT`): with no `--adet/--bdet/--task_comm_size`, SBD uses a split that crashes the `mem:separate` GPU build. The same rank counts pass with an explicit split, and MIQuLab now always passes one on GPU — from **both** solver paths. This is the single most likely cause of an `EXIT 139` in a real run, not just in this table: see the note below.

Every other row must show `ok` with an energy of -78.0608169231790x. Any other failure means something in the build or environment is wrong; see Troubleshooting.

## 6. Get the MIQuLab changes

MIQuLab needs the GPU-SBD changes in `Source/sqd_solver.py` **and `Source/external_sci.py`** (both must always pass a rank split on GPU) and `Source/calculation_setup.py` (GPU threads >= 2, `mpi_flavor` hint, GPU comm-size lines). All of them are on `main`.

> **`external_sci.py` was fixed later than `sqd_solver.py`, and the gap had teeth.** There are two SBD command builders — `sqd_solver.py` for `SQD`, `external_sci.py` for `SCI_SBD` and `FCI_SBD` — and only the first originally passed the split on GPU. The second gated it on `proc_type == 0`, on the belief that "the comm_size options are ignored in GPU runs". They are not ignored: omitting them makes SBD fall back to `1/1/1`, so `h_comm_size = nranks`, and `build_gpu_sep` segfaults.
>
> The symptom was that **`SQD` GPU runs succeeded while every `SCI_SBD` GPU run died**, on the same node, the same binary and the same footprint — which looks like a broken environment and is not. If you are on a version without the `external_sci.py` fix, any GPU `SCI_SBD` or `FCI_SBD` job fails with signal 11 right after `makeQChamDiagTerms`, reported by Slurm as `FAILED 139`. The CPU path is unaffected, and older personal SBD builds that are not `mem:separate` are unaffected too, which is why this stayed hidden until the shared `build_gpu_sep` deployment.

If you run `ewf-geom-opt` from an editable install (`pip install -e .`), the code in the repository's `Source/` is what runs. The copies of `sqd_solver.py` etc. inside `Examples/` folders are only used when you run `python EWF-CI_Geom_Opt_HPC.py` from that folder.

## 7. Using SBD from MIQuLab

Settings in the `sqd:` (or `sbd:`) block of `config.yaml`, or in `CCF_HPC_settings.yaml` via `ewf-hpc-setup`:

| Key | Value |
| --- | --- |
| `sbd_exe_path_cpu` | `<SBD>/build_cpu/apps/chemistry_tpb_selected_basis_diagonalization/diag` |
| `sbd_exe_path_gpu` | `<SBD>/build_gpu_sep/apps/chemistry_tpb_selected_basis_diagonalization/diag` |
| `mpi_launcher` | `<SBDENV>/bin/mpirun` |
| `mpi_flavor` | `mpich` (spelled *flavor*) |
| `sbd_omp_threads` (GPU) | `2` |
| `sbd_adet_comm_size` / `sbd_bdet_comm_size` / `sbd_task_comm_size` (GPU) | product = `gpus_per_batch * cpus_per_gpu`, e.g. `2/2/2` or `4/2/1` for 8 ranks |
| `slurm.sbatch.mem` (GPU) | `120G` (four batches fit on one node) |
| `slurm.sbatch.mem` (CPU) | sized to the problem, e.g. `80G` (G, not M) |

GPU sub-job preamble:

```yaml
    preamble: |
      module purge
      module load slurm/slurm/23.11.10 nvidia/hpc_sdk/2025/25.9 boost/1.85.0
      unset CPATH CPATH_modshare MPI_HOME MPI_RUN LD_RUN_PATH LD_RUN_PATH_modshare
      export SBDENV="<your SBDENV>"
      export PATH="$SBDENV/bin:$PATH"
      export LD_LIBRARY_PATH="$SBDENV/lib:$LD_LIBRARY_PATH"
      export HYDRA_LAUNCHER=fork   # each batch runs on one node; do not launch through srun
      # no cuda12.3 module, no .../cuda/*/compat paths
```

**Multi-GPU runs need an SBD built after 2026-12-26.** `diag` picks its device from
`OMPI_COMM_WORLD_LOCAL_RANK` or `SLURM_LOCALID`, and under `mpi_flavor: mpich` with
`HYDRA_LAUNCHER=fork` neither is per rank: Slurm sets `SLURM_LOCALID=0` in the batch step and
every forked rank inherits it, so all ranks land on GPU 0. Nothing in the output says so — the
energies are right and there is no warning — but measured on `merzk-a100`, two ranks sharing one
A100 ran **10x slower** than one rank on its own (7.7 s against 0.79 s on water 1e-3, 4 roots),
and four ranks on two GPUs were just as slow. Any split with more than one rank, `2/2/2` and
`4/2/1` included, is affected.

The SBD fix reads Hydra's own `MPI_LOCALRANKID` first. If you are running an older binary and
cannot rebuild yet, wrap the launch instead:

```bash
cat > wrap.sh <<'EOF'
#!/bin/bash
export SLURM_LOCALID="${MPI_LOCALRANKID:-${PMI_LOCAL_RANK:-0}}"
exec "$@"
EOF
chmod +x wrap.sh
mpirun -n <nranks> ./wrap.sh <path to diag> ...
```

Either way, keep one rank per GPU. Sharing a GPU between ranks costs far more than the ~2x a
fair time-share would suggest, because without CUDA MPS the processes context-switch at every
kernel launch, and SBD's kernels are small.

CPU sub-job preamble:

```yaml
    preamble: |
      module purge
      module load slurm/slurm/23.11.10 boost/1.85.0
      unset CPATH CPATH_modshare MPI_HOME MPI_RUN LD_RUN_PATH LD_RUN_PATH_modshare
      export SBDENV="<your SBDENV>"
      export PATH="$SBDENV/bin:$PATH"
      export LD_LIBRARY_PATH="$SBDENV/lib:$LD_LIBRARY_PATH"
      # add export HYDRA_LAUNCHER=fork only if all cpus_per_batch ranks fit on one node
```

The driver job's submit script may also put `$SBDENV` on `PATH` and `LD_LIBRARY_PATH`: the SBD environment contains no `python` or `ewf-geom-opt`, so the driver still runs from your `ewf` environment. Just make sure that environment is active (or its `bin` is on `PATH`) so `ewf-geom-opt` is found.

To check what MIQuLab actually ran:

```bash
grep -rh --include="*.sh" "mpirun.*diag" jobs*/ | head -1
```

## Troubleshooting

| Error | Cause | Fix |
| --- | --- | --- |
| `x86_64-conda-linux-gnu-c++: unrecognized command-line option '-cuda'` | GPU build picked conda's g++ | `-DCMAKE_CXX_COMPILER=nvc++`, `unset CC CXX` |
| `CUDA driver version is insufficient for CUDA runtime version` | Built against CUDA 13.0 | Add `-gpu=cuda12.9` to compile and link flags |
| `unsupported display driver / cuda driver combination` | A `.../cuda/*/compat` path in `LD_LIBRARY_PATH` | Remove it |
| `compiled with -gpu=unified, but this platform does not support Unified Memory` | Unified-memory build | Rebuild with `-Dsbd_memory_mode=separate` |
| `omp_get_max_threads() == 1` | `sbd_omp_threads: 1` | Set it to 2 |
| `Segmentation fault` right after `makeQChamDiagTerms`, 2+ ranks | No comm sizes in the command | Set the three comm sizes; use patched `sqd_solver.py` **and `external_sci.py`** |
| `FAILED 139` from `SCI_SBD`/`FCI_SBD` on GPU while `SQD` on GPU works | `external_sci.py` predates the GPU rank-split fix, so it emits no comm sizes | Update `ewf-geom-opt`; check the job's `sbd_job.sh` for `--adet_comm_size` |
| `comm-size product ... must EQUAL nranks` | GPU split does not give `h_comm_size = 1` | Make `adet*bdet*task == gpus_per_batch * cpus_per_gpu` (e.g. `2/2/2` for 8 ranks) — and re-check it after changing the footprint |
| `execvp error on file srun` | Hydra tried to launch through srun | `export HYDRA_LAUNCHER=fork` in the GPU preamble |
| Multi-GPU job is ~10x slower than one rank, energies correct, no error | Every rank pinned to GPU 0: MPICH sets no per-rank local-rank variable and Slurm's inherited `SLURM_LOCALID` is 0 | Rebuild SBD (reads `MPI_LOCALRANKID`) or use the `wrap.sh` above |
| `CUDA startup: multiple visible devices require OMPI_COMM_WORLD_LOCAL_RANK, MPI_LOCALRANKID or SLURM_LOCALID` | Launcher exported no local rank at all | Launch through `mpirun`/`srun`, not a bare process, or use `wrap.sh` |
| `unrecognized argument x` | OpenMPI-style `-x` sent to MPICH | `mpi_flavor: mpich` |
| Open MPI `mpirun` fails at start-up under Slurm with a binding error (CPU build) | Open MPI's default process binding | `sbd.mpi_bind_to: none` / `sqd.mpi_bind_to: none`, or `export OMPI_MCA_hwloc_base_binding_policy=none` in the preamble |
| Driver waits forever, a job's status file says `RUNNING` but the job is gone from the queue | Job killed with SIGKILL (out of memory, node failure) before its EXIT trap | Set a time limit in the job resources (the driver then marks it `FAILED lost ... OVERDUE` after limit + the larger of `deadline_margin`, at least 3 h, and the limit), or under Slurm opt in to `liveness_interval` (at least 300 s) |
| `control_cb ... assert (!closed) failed` plus `oom_kill` in `slurm.err` | Out of memory | Raise `mem` |
| `error while loading shared libraries: libmpi...` | Binary built without rpath | Rebuild with `-Wl,-rpath,$SBDENV/lib` |
| `conda create -n ...` lands in the wrong folder | `envs_dirs` in `~/.condarc` | Use `-p <full path>` |
