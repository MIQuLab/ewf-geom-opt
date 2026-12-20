#!/bin/bash
#SBATCH --job-name=ewf_solve_000
#SBATCH --output=/mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/EWF-FCI_SQD_trimSQD/jobs_EWF/step_003/jobs_ci_calculations/frag_solve_000.out
#SBATCH --error=/mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/EWF-FCI_SQD_trimSQD/jobs_EWF/step_003/jobs_ci_calculations/frag_solve_000.err
#SBATCH --partition=xtreme
#SBATCH --ntasks=2
#SBATCH --mem=170G

set -u
STATUS_FILE=/mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/EWF-FCI_SQD_trimSQD/jobs_EWF/step_003/jobs_ci_calculations/frag_solve_000.status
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
cd "/mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/EWF-FCI_SQD_trimSQD"
# --- slurm.preamble: set up the worker environment on this node -
set +u  # module/env scripts commonly reference unset variables
. /home/kaliakd/isilon/Danil/Software/Executables/miniforge3/etc/profile.d/conda.sh
conda activate ewf-pkg
set -u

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
_RP_OUT='/mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/EWF-FCI_SQD_trimSQD/jobs_EWF/step_003/jobs_ci_calculations/frag_solve_000.resource.jsonl'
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
        :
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
export OMP_NUM_THREADS=${SLURM_NTASKS:-1}
export MKL_NUM_THREADS=${SLURM_NTASKS:-1}
# multi-solver assignment for fragment 0: cluster norb=16 >= norb_threshold=13 -> SQD (slurm.SQD resources)
/home/kaliakd/isilon/Danil/Software/Executables/miniforge3/envs/ewf-pkg/bin/python /home/kaliakd/isilon/Danil/Software/Executables/miniforge3/envs/ewf-pkg/lib/python3.12/site-packages/ewf_geom_opt/EWF-CI_Geom_Opt_HPC.py --config /mnt/beegfs/merzk/kaliakd/EWF_Geom_Opt_Modernization/Packaging_Examples_Run/ewf-geom-opt/Examples/Geometry_Optimization_Runs/EWF-FCI_SQD_trimSQD/jobs_EWF/step_003/config.yaml --mode solve --frag-idx 0 --solver SQD --task geomopt
