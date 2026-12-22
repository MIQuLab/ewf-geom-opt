#!/bin/sh

#SBATCH --job-name=g_opt_ewf
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=100G          # <-- UPDATE to your node size
#SBATCH --partition=defq

# Slurm would otherwise export this job's cpus-per-task into every child
# job's environment, overriding the -c that job asks for.
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

# MIQuLab's shared SBD environment (MPICH + OpenBLAS); see
# Documentation/INSTALL_SBD.md.  This job is the DRIVER: it runs no SBD itself
# and needs no GPU -- each SBD batch is its own Slurm job on the GPU partition
# and carries its own preamble from `sqd.slurm.preamble` / `sbd.slurm.preamble`
# in config.yaml.  The environment is still put on the path here so anything
# the driver resolves is the same build its children will use.
module purge
module load slurm/slurm/23.11.10 boost/1.85.0
unset CPATH CPATH_modshare MPI_HOME MPI_RUN LD_RUN_PATH LD_RUN_PATH_modshare
export SBDENV="/mnt/isilon/w_ccls/merzklab/Softwares/miniforge3/envs/sbd"
export PATH="$SBDENV/bin:$PATH"
export LD_LIBRARY_PATH="$SBDENV/lib:$LD_LIBRARY_PATH"

# Unbuffered output: a console script takes no -u.
export PYTHONUNBUFFERED=1

# Installed package (pip install .).  This site configures no absolute
# interpreter (python_executable: python), so the environment holding
# ewf-geom-opt must already be active by this point -- add the activation
# to the preamble above, or set an absolute python_executable for this site.
ewf-geom-opt --config config.yaml \
       > EWF-CI_Geom_Opt_HPC.log 2>&1

# Flat-file alternative: needs Source/*.py copied into this folder.
# python -u EWF-CI_Geom_Opt_HPC.py --config config.yaml \
#        > EWF-CI_Geom_Opt_HPC.log 2>&1
