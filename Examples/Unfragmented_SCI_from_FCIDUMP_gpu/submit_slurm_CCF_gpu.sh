#!/bin/sh

#SBATCH --job-name=fcidump_sci_gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=100G          # <-- UPDATE to your node size
#SBATCH --partition=xtreme

# Slurm would otherwise export this job's cpus-per-task into every child
# job's environment, overriding the -c that job asks for.
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

module purge
module load slurm/slurm/23.11.10 nvidia/hpc_sdk/2025/25.9 boost/1.85.0
unset CPATH CPATH_modshare MPI_HOME MPI_RUN LD_RUN_PATH LD_RUN_PATH_modshare
export SBDENV="/mnt/isilon/w_ccls/merzklab/Softwares/miniforge3/envs/sbd"
export PATH="$SBDENV/bin:$PATH"
export LD_LIBRARY_PATH="$SBDENV/lib:$LD_LIBRARY_PATH"
export HYDRA_LAUNCHER=fork

# Unbuffered output: a console script takes no -u.
export PYTHONUNBUFFERED=1

# --- the environment ewf-geom-opt is installed into -------------------------
# <-- UPDATE both lines to your own conda installation and environment name.
# The driver IS the installed package here, so this environment has to be
# active before `ewf-geom-opt` resolves -- and before the provenance block
# below, which calls `python`.  Relying on sbatch inheriting an activated
# login shell works until someone submits from a fresh one.
. /home/kaliakd/isilon/Danil/Software/Executables/miniforge3/etc/profile.d/conda.sh
conda activate ewf-pkg

# Record what actually ran.  The `install` line is the one that matters: it
# must show a path under site-packages.  A path inside the repository means an
# EDITABLE install, which tests nothing about packaging -- the driver would
# then be the working-tree file, not the installed one.  The SBD lines matter
# just as much here, because the whole point of this example is the December
# 2026 shared build: `ls -l` proves the binaries this job will call exist and
# are the shared ones, before any sub-job is submitted.
{
  echo "host      : $(hostname)"
  echo "date      : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "job       : ${SLURM_JOB_ID:-none}"
  echo "cwd       : $(pwd)"
  echo "python    : $(command -v python) $(python -c 'import sys;print(sys.version.split()[0])' 2>&1)"
  echo "console   : $(command -v ewf-geom-opt)"
  echo "install   : $(python -c 'import ewf_geom_opt;print(ewf_geom_opt.__file__)' 2>&1 | tail -1)"
  echo "driver    : $(python -c 'import ewf_geom_opt;print(ewf_geom_opt.driver_path())' 2>&1 | tail -1)"
  echo "version   : $(python -c 'import ewf_geom_opt;print(ewf_geom_opt.__version__)' 2>&1 | tail -1)"
  echo "args      : ${*:-(none)}"
  echo "fcidump   : $(grep -E '^  fcidump_file:' config.yaml)"
  # The SCI_SBD knobs, in place of the SQD engine/batching/seed trio: this
  # path runs no sampling loop, so those keys are absent by design rather
  # than by omission, and printing them would invite the wrong comparison.
  echo "solver    : $(grep -E '^  solver:' config.yaml)"
  echo "cutoff    : $(grep -E '^  sci_select_cutoff:' config.yaml || echo '(absent -> driver default)')"
  echo "rdm_sbd   : $(grep -E '^  rdm_from_sbd:' config.yaml || echo '(absent -> default: false, PySCF make_rdm12)')"
  echo "warmstart : $(grep -E '^  rdm_warm_start:' config.yaml || echo '(absent -> default: false)')"
  echo "prune     : $(grep -E '^  prune_scratch:' config.yaml)"
  echo "sbdenv    : ${SBDENV:-unset}"
  echo "mpirun    : $(command -v mpirun)"
  for k in sbd_exe_path_gpu sbd_exe_path_cpu mpi_launcher; do
    p=$(grep -E "^  $k:" config.yaml | sed "s/.*: *'\([^']*\)'.*/\1/")
    echo "$k: $(ls -l "$p" 2>&1 | tail -1)"
  done
  # No qiskit / ffsim / PyCI row here: SCI_SBD selects its determinants with
  # PySCF and diagonalizes them with the SBD binary.  Nothing quantum is
  # imported, so listing those packages would only suggest they were used.
  for p in ewf-geom-opt numpy scipy pyscf vayesta h5py; do
    echo "$p: $(python -c "import importlib.metadata as m, sys
try: print(m.version(sys.argv[1]))
except Exception as e: print('absent (%s)' % type(e).__name__)" "$p" 2>&1 | tail -1)"
  done
} > run_provenance.txt 2>&1

# Installed package (pip install .).  This site configures no absolute
# interpreter (python_executable: python), so the environment holding
# ewf-geom-opt must already be active by this point -- add the activation
# to the preamble above, or set an absolute python_executable for this site.
# `"$@"` forwards --restart.
ewf-geom-opt --config config.yaml "$@" \
       > EWF-CI_Geom_Opt_HPC.log 2>&1
