#!/bin/sh
#
# Parent job for the unfragmented SCI-SBD acetone geometry optimization,
# driven by an INSTALLED ewf-geom-opt instead of by a copy of Source/*.py in
# this folder.
#
#   sbatch submit_slurm_CCF_gpu.sh            # fresh run
#   sbatch submit_slurm_CCF_gpu.sh --restart  # reuse jobs_TRUEUNFRAG
#
# Arguments are passed straight through to the driver.
#
# No fragmentation and no sampling: one SCI_SBD solve on the whole 26-orbital
# system per geometry.  That makes this the most deterministic of the three
# and the sharpest test of the packaging change.
#
# The one structural difference from ../Legacy_Code/Unfragmented_SCI/'s is
# the last line: `ewf-geom-opt` (a console script from the installed package)
# rather than `python EWF-CI_Geom_Opt_HPC.py` (a file in this directory).
# Everything else here is site setup.

#SBATCH --job-name=geo_unfrag_sci
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=170G          # <-- UPDATE to your node size
#SBATCH --partition=xtreme  # what the shipped run used (2026-12-21).  This is the
                            #     PARENT orchestrator job only; the SBD sub-jobs take
                            #     their partition from config.yaml, not from here.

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
  for p in ewf-geom-opt numpy scipy pyscf vayesta sella ase h5py; do
    echo "$p: $(python -c "import importlib.metadata as m, sys
try: print(m.version(sys.argv[1]))
except Exception as e: print('absent (%s)' % type(e).__name__)" "$p" 2>&1 | tail -1)"
  done
} > run_provenance.txt 2>&1

ewf-geom-opt --config config.yaml "$@" \
       > EWF-CI_Geom_Opt_HPC.log 2>&1
