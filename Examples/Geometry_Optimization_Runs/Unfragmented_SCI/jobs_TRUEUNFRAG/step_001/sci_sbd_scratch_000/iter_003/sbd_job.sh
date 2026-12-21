#!/bin/bash
#SBATCH --job-name=sbd_iter_003
#SBATCH --output=/mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/Unfragmented_SCI/jobs_TRUEUNFRAG/step_001/sci_sbd_scratch_000/iter_003/slurm.out
#SBATCH --error=/mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/Unfragmented_SCI/jobs_TRUEUNFRAG/step_001/sci_sbd_scratch_000/iter_003/slurm.err
#SBATCH --partition=merzk-a100
#SBATCH --mem=500G
#SBATCH --exclude=m002
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=2

set -u
STATUS_FILE=/mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/Unfragmented_SCI/jobs_TRUEUNFRAG/step_001/sci_sbd_scratch_000/iter_003/sbd_job.status
on_exit() {
    rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "DONE" > "$STATUS_FILE"
    else
        echo "FAILED $rc" > "$STATUS_FILE"
    fi
}
trap on_exit EXIT
echo "RUNNING ${SLURM_JOB_ID:-?} $(date -u +%FT%TZ)" > "$STATUS_FILE"
# --- sbd.slurm.preamble: set up GPU/MPI env on this node --------
set +u  # module/env scripts commonly reference unset variables
module purge
module load slurm/slurm/23.11.10 nvidia/hpc_sdk/2025/25.9 boost/1.85.0
unset CPATH CPATH_modshare MPI_HOME MPI_RUN LD_RUN_PATH LD_RUN_PATH_modshare
export SBDENV="/mnt/isilon/w_ccls/merzklab/Softwares/miniforge3/envs/sbd"
export PATH="$SBDENV/bin:$PATH"
export LD_LIBRARY_PATH="$SBDENV/lib:$LD_LIBRARY_PATH"
export HYDRA_LAUNCHER=fork
set -u
if ! command -v /mnt/isilon/w_ccls/merzklab/Softwares/miniforge3/envs/sbd/bin/mpirun >/dev/null 2>&1; then
    hostname -s > /mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/Unfragmented_SCI/jobs_TRUEUNFRAG/step_001/sci_sbd_scratch_000/iter_003/mpirun_missing.node 2>/dev/null || true
    echo "ERROR: MPI launcher /mnt/isilon/w_ccls/merzklab/Softwares/miniforge3/envs/sbd/bin/mpirun not found on node $(hostname -s)." >&2
    echo "  The MPICH install is likely not mounted on this node, or the" >&2
    echo "  env preamble (module load / PATH export) did not apply." >&2
    echo "  The driver will resubmit on another node (excluding this one)." >&2
    echo "  PATH=$PATH" >&2
    exit 127
fi
cd /mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/Unfragmented_SCI/jobs_TRUEUNFRAG/step_001/sci_sbd_scratch_000/iter_003

# --- resource probe (Source/resource_probe.py) -----------------------------
# Records peak device and host memory for this job.  Installs NO EXIT trap:
# the job script already has one and bash keeps only the last.  Never exits
# non-zero; a missing nvidia-smi or cgroup just records less.
#
# The sampling interval grows with elapsed time (max(min, elapsed/divisor)),
# which keeps a short job densely sampled while bounding the cost of a long
# one.  It does not back off to nothing: the memory peak of these solves lands
# around 80% of the way through, not early, so late samples are the ones that
# matter.
_RP_OUT='/mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/Unfragmented_SCI/jobs_TRUEUNFRAG/step_001/sci_sbd_scratch_000/iter_003/resource_probe.jsonl'
_RP_MIN=1
_RP_DIV=20
_RP_CAP=30
_RP_MAX=200000
mkdir -p "$(dirname "$_RP_OUT")" 2>/dev/null || true
: > "$_RP_OUT" 2>/dev/null || true
if [ -w "$(dirname "$_RP_OUT")" ]; then
  echo "${SLURM_JOB_ID:-unknown}" > "$(dirname "$_RP_OUT")/slurm_job_id.txt" 2>/dev/null || true
  _RP_PARENT=$$
  (
    # Resolve the host-memory source ONCE.  Where the kernel exposes the
    # job's cgroup peak this is both exact and free; the ps fallback scans
    # every process of this user on the node, which is the most expensive
    # call in the loop, so it is used only when there is no cgroup.
    _rp_cg=""
    for _c in /sys/fs/cgroup/memory.peak \
              /sys/fs/cgroup/memory/memory.max_usage_in_bytes; do
        [ -r "$_c" ] && _rp_cg="$_c" && break
    done
    _rp_t0=$(date +%s 2>/dev/null || echo 0)
    n=0
    while : ; do
        ts=$(date -u +%FT%T.%3NZ 2>/dev/null)
        case "$ts" in *N*|"") ts=$(date -u +%FT%TZ) ;; esac
        if command -v nvidia-smi >/dev/null 2>&1; then
            nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
                       --format=csv,noheader,nounits 2>/dev/null \
            | while IFS=, read -r gi mu mt ut; do
                  printf '{"t":"%s","kind":"gpu","gpu":%s,"mem_used_mib":%s,"mem_total_mib":%s,"util_pct":%s}\n' \
                         "$ts" "$(echo $gi | tr -d ' ')" "$(echo $mu | tr -d ' ')" \
                         "$(echo $mt | tr -d ' ')" "$(echo $ut | tr -d ' ')"
              done >> "$_RP_OUT" 2>/dev/null || true
        fi
        if [ -n "$_rp_cg" ]; then
            _rp_b=$(cat "$_rp_cg" 2>/dev/null || echo 0)
            printf '{"t":"%s","kind":"host","source":"cgroup","peak_bytes":%s}\n' \
                   "$ts" "${_rp_b:-0}" >> "$_RP_OUT" 2>/dev/null || true
        else
            _rp_k=$(ps -o rss= -u "$(id -u)" 2>/dev/null | awk '{s+=$1} END {print s+0}')
            printf '{"t":"%s","kind":"host","source":"ps","rss_kib":%s}\n' \
                   "$ts" "${_rp_k:-0}" >> "$_RP_OUT" 2>/dev/null || true
        fi
        n=$((n + 1))
        [ "$n" -ge "$_RP_MAX" ] && break
        kill -0 "$_RP_PARENT" 2>/dev/null || break
        _rp_iv=$_RP_MIN
        if [ "$_RP_DIV" -gt 0 ]; then
            _rp_now=$(date +%s 2>/dev/null || echo 0)
            _rp_el=$(( _rp_now - _rp_t0 ))
            [ "$_rp_el" -lt 0 ] && _rp_el=0
            _rp_iv=$(( _rp_el / _RP_DIV ))
            [ "$_rp_iv" -lt "$_RP_MIN" ] && _rp_iv=$_RP_MIN
            [ "$_rp_iv" -gt "$_RP_CAP" ] && _rp_iv=$_RP_CAP
        fi
        sleep "$_rp_iv"
    done
  ) &
fi
# --- end resource probe ----------------------------------------------------
/mnt/isilon/w_ccls/merzklab/Softwares/miniforge3/envs/sbd/bin/mpirun -np 8 -env OMP_NUM_THREADS 2 /mnt/isilon/w_ccls/merzklab/Softwares/sbd/build_gpu_sep/apps/chemistry_tpb_selected_basis_diagonalization/diag --fcidump /mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/Unfragmented_SCI/jobs_TRUEUNFRAG/step_001/sci_sbd_scratch_000/fci_dump.txt --adetfile /mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/Unfragmented_SCI/jobs_TRUEUNFRAG/step_001/sci_sbd_scratch_000/iter_003/AlphaDets.txt --bdetfile /mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/Unfragmented_SCI/jobs_TRUEUNFRAG/step_001/sci_sbd_scratch_000/iter_003/BetaDets.txt --method 0 --block 20 --iteration 100 --tolerance 1e-08 --adet_comm_size 2 --bdet_comm_size 2 --task_comm_size 2 --init 0 --shuffle 0 --carryover_ratio 0.5 --rdm 0 --dump_matrix_form_wf matrixformwf.txt --savename /mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/Unfragmented_SCI/jobs_TRUEUNFRAG/step_001/sci_sbd_scratch_000/sci_converged_wf > /mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/Unfragmented_SCI/jobs_TRUEUNFRAG/step_001/sci_sbd_scratch_000/iter_003/sbd_solver_logfile.log 2>&1
