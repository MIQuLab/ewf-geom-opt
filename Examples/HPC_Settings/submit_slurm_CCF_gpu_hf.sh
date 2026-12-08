#!/bin/sh

#SBATCH --job-name=g_opt_ewf
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=200G          # <-- UPDATE to your node size
#SBATCH --partition=merzk-a100
#SBATCH --gpus-per-node=1   # <-- UPDATE GPU count for HF

# Slurm would otherwise export this job's cpus-per-task into every child
# job's environment, overriding the -c that job asks for.
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

module load gcc/11.2.0 cuda12.3/toolkit/12.3.2 cudnn8.9-cuda12.3/8.9.7.29 boost/1.85.0
export PATH="/home/liz7/isilon/Zhen/mpich/bin:$PATH"
export LD_LIBRARY_PATH="/home/liz7/isilon/Zhen/openblasgpu/lib/:$LD_LIBRARY_PATH"
export PATH="/home/liz7/isilon/Zhen/openblasgpu/bin:$PATH"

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
