#!/bin/sh
#
# Parent job for the EWF-(FCI,SQD) acetone geometry optimization, driven by an
# INSTALLED ewf-geom-opt instead of by a copy of Source/*.py in this folder.
#
#   sbatch submit_slurm_CCF_gpu.sh            # fresh run
#   sbatch submit_slurm_CCF_gpu.sh --restart  # reuse whatever jobs_EWF holds
#
# Arguments are passed straight through to the driver.
#
# THREE SOLVER LAYERS: FCI (norb < 13), SQD (13..19) and TrimSQD (norb >= 20),
# split by ewf.multi_solver.norb_threshold and sqd.trim_norb_threshold.  On
# acetone that is 6 / 3 / 1 clusters.  See config.yaml's header.
#
# This run samples on quantum hardware and uses the upstream SQD engine, so
# it reproduces the legacy run only statistically.  It has no Legacy_Code/
# counterpart at all -- TrimSQD postdates those runs -- so compare_geomopt.py
# does not check it; it is a demonstration, not a gate.  Its comparison is
# against ../EWF-FCI_SQD/ on the same geometry.
#
# The one structural difference from ../Legacy_Code/EWF-FCI_SQD/'s script is
# the last line: `ewf-geom-opt` (a console script from the installed package)
# rather than `python EWF-CI_Geom_Opt_HPC.py` (a file in this directory).
# Everything else here is site setup.

#SBATCH --job-name=g_opt_ewf_trimsqd
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=170G          # <-- UPDATE to your node size
#SBATCH --partition=defq    # <-- CONFIRM: what the legacy run used; the test
                            #     harness currently uses merzk instead

# Never pass --nodes on this cluster.
#
# And unset these before the driver launches anything: Slurm exports the
# parent's cpus-per-task into the environment, where it silently overrides the
# -c each child job asks for.  That mismatch is a known trap on this site.
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

# Console scripts take no -u, so ask for unbuffered output this way instead.
# Without it a job that is killed or times out loses the tail of its log,
# which is exactly the part worth reading.
export PYTHONUNBUFFERED=1

# --- the environment ewf-geom-opt is installed into -------------------------
# <-- UPDATE both lines.  The legacy scripts needed nothing here: they ran a
# driver file sitting in the run folder, so any interpreter carrying the
# dependencies would do.  Here the driver IS the installed package, so the
# right environment has to be active before `ewf-geom-opt` resolves at all.
. /home/kaliakd/isilon/Danil/Software/Executables/miniforge3/etc/profile.d/conda.sh
conda activate ewf-pkg

module purge
module load slurm/slurm/23.11.10 nvidia/hpc_sdk/2025/25.9 boost/1.85.0
unset CPATH CPATH_modshare MPI_HOME MPI_RUN LD_RUN_PATH LD_RUN_PATH_modshare
export SBDENV="/mnt/isilon/w_ccls/merzklab/Softwares/miniforge3/envs/sbd"
export PATH="$SBDENV/bin:$PATH"
export LD_LIBRARY_PATH="$SBDENV/lib:$LD_LIBRARY_PATH"
export HYDRA_LAUNCHER=fork

# Record what actually ran, so a surprising comparison against Legacy_Code/
# can be traced to an environment rather than to the code.  The `install`
# line is the point of this whole exercise: it must show a path under
# site-packages.  A path inside the repository means the environment carries
# an EDITABLE install, which tests almost nothing about packaging -- the
# driver would then be the same working-tree file the legacy runs used.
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
  echo "engine    : $(grep -E '^  engine:' config.yaml)"
  echo "batching  : $(grep -E '^  batching:' config.yaml)"
  echo "seed      : $(grep -E '^  seed:' config.yaml)"
  echo "backend   : $(grep -E '^  qiskit_backend:' config.yaml)"
  for p in ewf-geom-opt numpy scipy pyscf vayesta sella ase h5py \
           qiskit qiskit-addon-sqd qiskit-ibm-runtime ffsim rustworkx; do
    echo "$p: $(python -c "import importlib.metadata as m, sys
try: print(m.version(sys.argv[1]))
except Exception as e: print('absent (%s)' % type(e).__name__)" "$p" 2>&1 | tail -1)"
  done
  # PyCI is often built from source with no distribution metadata, so
  # importlib.metadata reports it absent although ext-SQD imports it fine.
  # Ask the module itself.
  echo "pyci: $(python -c "import pyci, os
print(getattr(pyci, '__version__', 'importable, no __version__'), os.path.dirname(pyci.__file__))" 2>&1 | tail -1)"
} > run_provenance.txt 2>&1

ewf-geom-opt --config config.yaml "$@" \
       > EWF-CI_Geom_Opt_HPC.log 2>&1
