#!/usr/bin/env bash
# Rerun the published SQD and ext-SQD SBD diagonalisations of one Trp-cage SQD cluster from the
# stored files, for its 1- and 2-RDMs (the stored data keeps none):
#
#   [env ...] run_cluster.sh [--force] folded|unfolded <cluster index, e.g. 104> <work root>
#
# Environment (SBD_DIAG is required):
#   SBD_DIAG       the SBD executable (apps/chemistry_tpb_selected_basis_diagonalization/diag of
#                  r-ccs-cms/sbd; it needs --savename/--loadname and --max_time: ee9d33e or
#                  later), GPU or CPU build, or a wrapper script that execs one.
#   SBD_LAUNCHER   prefix that starts it (default "mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=8",
#                  one rank with 8 threads as in the shipped GPU runs; set it empty to run diag
#                  directly; without --bind-to none Open MPI may pin all threads to one core). The folded
#                  CLUST_0104 (18,556 strings per spin) needs the CPU build, e.g. 16 ranks x 4
#                  threads: SBD_LAUNCHER="mpirun -np 16 --bind-to none -x OMP_NUM_THREADS=4"
#                  (about 1.1 TB of memory converged; 1-GPU SBD aborts in the RDM step above
#                  about 1.7e4 strings per spin).
#   PYTHON         python with numpy, scipy, pyyaml (default python3), for ext_sqd.py (which
#                  imports the stored sbd_wrapper.py) and round_fcidump.py.
#   PUBEXT_ROUND_FCIDUMP=1   rounds every integral of Workflow/fci_dump.txt to 6 significant
#                  digits (round_fcidump.py), as SBD f0b85ad, the build of the published runs (as the authors state),
#                  passed them between MPI ranks; the stored file is kept as
#                  Workflow/fci_dump.full.txt. Default 0 (full precision).
#   PUBEXT_STOP_AFTER_STEPS=N (1-20)   runs the ext-SQD Davidson for exactly N steps, where a
#                  published run stopped early (N <= 10: --block N --iteration 1, the first N
#                  steps of --block 10 --iteration 4; N = 11..20: two phases, below).
#   PUBEXT_MAX_TIME=S   SBD --max_time (seconds) of the ext-SQD run (both phases for N > 10).
#                  Required unless PUBEXT_STOP_AFTER_STEPS is set (converged mode): set it above
#                  the longest run, e.g. 540000 as for the converged CPU run of CLUST_0104 (SBD's
#                  default, 86,400 s, has stopped CPU runs unconverged).
#   PUBEXT_DETS_ONLY=1   stops after step 2 (d' and the ext-SQD alpha strings, ext_dets.log), so
#                  where step 3 can run is chosen from the count; its status is DETS_DONE, which a
#                  later full run in the same work root replaces.
#   PUBEXT_FROM_DETS=DIR   runs step 3 only, from DIR, a DETS_DONE cluster dir of the same cluster and the
#                  same PUBEXT_ROUND_FCIDUMP (its Workflow/, logs and ext/AlphaDets.txt are copied):
#                  e.g. steps 1-2 on a GPU (PUBEXT_DETS_ONLY=1) and step 3 on the CPU build, as the
#                  shipped folded CLUST_0104 runs were made.
#   PUBEXT_DUMP_DIR=DIR   keeps step 1's matrixformwf.txt (GBs) as DIR/<conf>/NNN/matrixformwf.txt
#                  (outside the work root: a rerun of the cluster removes its cluster dir).
#   TMPDIR         where step 1 runs (its wavefunction dump is GBs; only its log is kept).
#
# Steps, in <work root>/<conf>/NNN/ (NNN = three-digit index):
#   0. copies the stored Workflow/{fci_dump.txt,config.yaml,address_for_lowest_energy_batch.txt,
#      sbd_wrapper.py} and ext-SQD-run.log, run-sqd.log of
#      JCTC_2026/EWF-SQD_FCI_Data/<conf>/SOLVR_SQD/CLUST_NNNN (folded CLUST_0010 has no
#      sbd_wrapper.py; all 303 stored copies are identical, so the conformer's first cluster's is
#      used there), and rounds fci_dump.txt if asked;
#   1. SBD on the stored SQD batch (both spins) with the published options (Workflow/solver.py)
#      and --dump_matrix_form_wf, but --rdm 0;
#   2. ext_sqd.py ext-dets: d' (c^2 > dprime_cutoff) plus all single excitations -> ext/AlphaDets.txt;
#   3. SBD on that product space with the published options (solver_extSQD.py), --rdm 1, in ext/.
#      For N = 11..20 the published run restarted after step 10 from the step-10 Ritz vector (its
#      step 1.0 repeats 0.9): phase A runs the first 10 steps and saves that vector (--savename
#      wfA.bin; it must have run all 10 steps, as the GPU time check halts without a message),
#      phase B starts from it (--loadname; its step 0.0 is the published 1.0) and runs N - 10
#      steps with the RDMs.
# The published runs used 48 ranks with --adet_comm_size 2 --bdet_comm_size 2 --task_comm_size 2;
# here the comm sizes are SBD's defaults, and step 3 does not dump the wavefunction.
#
# Checks, written to check.txt (with the stored logs): the SQD energy (the last "Lowest total
# energy value" of run-sqd.log, and whether run-sqd.log has a subspace of the stored batch's size
# n^2), d' and its weight, the augmented subspace size, the ext-SQD energy (SBD's first
# "Zero-Body + One-Body + Two-Body energy" line against ext-SQD-run.log; step 1 prints no such
# line, so its energy is the last "Sample-based diagonalization: Energy"), and the number of
# Davidson steps. The published energies add the FCIDUMP core energy, which is 0 in all 304
# stored FCIDUMPs. The run fails (status FAILED) on a missing value, on missing RDM files, on an
# SBD "halting iterations due to max_time limit" line (the CPU build's max_time halt), when the
# stopped mode did not run exactly its steps, and in converged mode when the last Davidson
# residual (the "tol=" of the last step) is not below the --tolerance of the options (1e-4).
#
# Writes in the cluster dir: Workflow/, the stored logs, sqd_dets.log, sqd.log, ext_dets.log,
# ext/ (AlphaDets.txt, sbd_solver_logfile.log, 1pRDM.txt, 2pRDM.txt), check.txt, and status
# (RUNNING / DONE / DETS_DONE / FAILED <rc>; a failure while copying the inputs, before RUNNING,
# leaves no status). A DONE cluster is skipped; RUNNING too unless --force; any other state is
# removed and rerun. assemble.py reads <work root>/<conf>; step_match.py <work root>.
# No scheduler: wrap this script in one job per cluster (one GPU, or one CPU node for CLUST_0104).
# A signal to this script alone does not stop a running diag: stop the whole job (its process
# group), as a batch scheduler does.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
example=$(cd "$here/../.." && pwd)
usage="usage: run_cluster.sh [--force] folded|unfolded <cluster index> <work root>"
force=0
if [ "${1:-}" = --force ]; then force=1; shift; fi
conf=${1:?$usage}; c=${2:?$usage}; wroot=${3:?$usage}
case "$conf" in folded) cdir=Folded_Conformer ;; unfolded) cdir=Unfolded_Conformer ;;
    *) echo "run_cluster.sh: conformer must be folded or unfolded" >&2; exit 2 ;; esac
[[ $c =~ ^[0-9]+$ ]] || { echo "run_cluster.sh: cluster index must be a number" >&2; exit 2; }
src=$example/JCTC_2026/EWF-SQD_FCI_Data/$cdir/SOLVR_SQD
s=$src/CLUST_$(printf %04d "$((10#$c))")
[ -d "$s" ] || { echo "run_cluster.sh: $s does not exist (not a published SQD cluster)" >&2; exit 2; }
# the conformer's first stored cluster (a glob, sorted; no "| head", which can kill the pipeline with
# SIGPIPE under pipefail)
clusters=("$src"/CLUST_*)
first=${clusters[0]}

: "${SBD_DIAG:?run_cluster.sh: set SBD_DIAG to the SBD diag executable}"
SBD_DIAG=$(command -v "$SBD_DIAG") || { echo "run_cluster.sh: $SBD_DIAG is not executable" >&2; exit 2; }
case "$SBD_DIAG" in /*) ;; *) SBD_DIAG=$(cd "$(dirname "$SBD_DIAG")" && pwd)/$(basename "$SBD_DIAG") ;; esac
launcher=()
read -r -a launcher <<< "${SBD_LAUNCHER-mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=8}"
PY=${PYTHON:-python3}

dets_only=${PUBEXT_DETS_ONLY:-0}
case "$dets_only" in 0|1) ;; *) echo "run_cluster.sh: PUBEXT_DETS_ONLY must be 0 or 1" >&2; exit 2 ;; esac
round_fd=${PUBEXT_ROUND_FCIDUMP:-0}
case "$round_fd" in 0|1) ;; *) echo "run_cluster.sh: PUBEXT_ROUND_FCIDUMP must be 0 or 1" >&2; exit 2 ;; esac
dump_dir=${PUBEXT_DUMP_DIR:-}
if [ -n "$dump_dir" ]; then mkdir -p "$dump_dir"; dump_dir=$(cd "$dump_dir" && pwd); fi
from_dets=${PUBEXT_FROM_DETS:-}
if [ -n "$from_dets" ]; then
    [ "$dets_only" != 1 ] || { echo "run_cluster.sh: PUBEXT_FROM_DETS and PUBEXT_DETS_ONLY exclude each other" >&2; exit 2; }
    from_dets=$(cd "$from_dets" && pwd) || exit 2
    [ "$(cat "$from_dets/status" 2>/dev/null)" = DETS_DONE ] || { echo "run_cluster.sh: $from_dets is not DETS_DONE" >&2; exit 2; }
    [ "$(basename "$from_dets")" = "$(printf %03d "$((10#$c))")" ] && [ "$(basename "$(dirname "$from_dets")")" = "$conf" ] ||
        { echo "run_cluster.sh: $from_dets is not $conf cluster $c" >&2; exit 2; }
    { [ -e "$from_dets/Workflow/fci_dump.full.txt" ] && [ "$round_fd" = 1 ]; } ||
        { [ ! -e "$from_dets/Workflow/fci_dump.full.txt" ] && [ "$round_fd" = 0 ]; } ||
        { echo "run_cluster.sh: $from_dets was made with another PUBEXT_ROUND_FCIDUMP" >&2; exit 2; }
fi
stop=${PUBEXT_STOP_AFTER_STEPS:-}
max_time=${PUBEXT_MAX_TIME:-}
[ -z "$max_time" ] || [[ $max_time =~ ^[1-9][0-9]*$ ]] || { echo "run_cluster.sh: PUBEXT_MAX_TIME must be a positive integer" >&2; exit 2; }
[ -n "$stop" ] || [ -n "$max_time" ] || [ "$dets_only" = 1 ] ||
    { echo "run_cluster.sh: set PUBEXT_STOP_AFTER_STEPS (stopped mode) or PUBEXT_MAX_TIME (converged mode)" >&2; exit 2; }

OPTS="--method 0 --block 10 --iteration 4 --tolerance 1.0e-4 --init 0 --shuffle 0 --carryover_ratio 0.5"
tol=$(echo "$OPTS" | sed -n 's/.*--tolerance \([^ ]*\).*/\1/p')
OPTS3=$OPTS
OPTS3A=
nsteps=        # Davidson steps step 3 (phase B for N > 10) must run in stopped mode
if [ -n "$stop" ]; then
    [[ $stop =~ ^([1-9]|1[0-9]|20)$ ]] || { echo "run_cluster.sh: PUBEXT_STOP_AFTER_STEPS must be 1-20" >&2; exit 2; }
    [[ $OPTS == *"--block 10 --iteration 4"* ]] || { echo "run_cluster.sh: OPTS changed; check PUBEXT_STOP_AFTER_STEPS" >&2; exit 1; }
    if [ "$stop" -le 10 ]; then
        OPTS3=${OPTS/--block 10 --iteration 4/--block $stop --iteration 1}
        nsteps=$stop
    else
        OPTS3A="${OPTS/--block 10 --iteration 4/--block 10 --iteration 1} --rdm 0 --savename wfA.bin"
        OPTS3=${OPTS/--block 10 --iteration 4/--block $((stop - 10)) --iteration 1}
        OPTS3="$OPTS3 --loadname wfA.bin"
        nsteps=$((stop - 10))
    fi
fi
if [ -n "$max_time" ]; then
    OPTS3="$OPTS3 --max_time $max_time"
    [ -z "$OPTS3A" ] || OPTS3A="$OPTS3A --max_time $max_time"
fi

i=$(printf %03d "$((10#$c))")
d=$wroot/$conf/$i
st=$(cat "$d/status" 2>/dev/null || true)
case "$st" in
    DONE) echo "run_cluster.sh: $d is DONE; skipped"; exit 0 ;;
    RUNNING) [ $force = 1 ] || { echo "run_cluster.sh: $d is RUNNING; skipped (--force to override)" >&2; exit 1; } ;;
esac
if [ -n "$from_dets" ] && [ -e "$d" ] && [ "$(cd "$d" && pwd)" = "$from_dets" ]; then
    echo "run_cluster.sh: PUBEXT_FROM_DETS must be another work root's cluster dir" >&2; exit 2
fi
rm -rf "$d"; mkdir -p "$d/Workflow" "$d/ext"
d=$(cd "$d" && pwd)
if [ -n "$from_dets" ]; then
    cp -r "$from_dets/Workflow/." "$d/Workflow/"
    for f in ext-SQD-run.log run-sqd.log sqd.log sqd_dets.log ext_dets.log; do cp "$from_dets/$f" "$d/$f"; done
    cp "$from_dets/ext/AlphaDets.txt" "$d/ext/"
    echo "steps 1-2 from $from_dets" > "$d/from_dets.txt"
else
for f in fci_dump.txt config.yaml address_for_lowest_energy_batch.txt; do
    cp "$s/Workflow/$f" "$d/Workflow/$f"
done
if [ -f "$s/Workflow/sbd_wrapper.py" ]; then cp "$s/Workflow/sbd_wrapper.py" "$d/Workflow/"
else cp "$first/Workflow/sbd_wrapper.py" "$d/Workflow/"; fi
for f in ext-SQD-run.log run-sqd.log; do cp "$s/$f" "$d/$f"; done
if [ "$round_fd" = 1 ]; then
    mv "$d/Workflow/fci_dump.txt" "$d/Workflow/fci_dump.full.txt"
    "$PY" -I "$here/round_fcidump.py" "$d/Workflow/fci_dump.full.txt" "$d/Workflow/fci_dump.txt" > /dev/null
fi
fi

cd "$d"
t=
finish() {
    local rc=$1
    if [ "$rc" -ne 0 ]; then echo "FAILED $rc" > status
    elif [ "$dets_only" = 1 ]; then echo DETS_DONE > status
    else echo DONE > status; fi
    if [ -n "$t" ]; then cp "$t/sbd_solver_logfile.log" sqd.log 2>/dev/null; rm -rf "$t"; fi
}
# EXIT trap: capture the status first, ignore further signals and errexit, write the status
# before any cleanup (a second signal or a failing rm must not leave RUNNING)
trap 'rc=$?; trap "" HUP INT USR1 USR2 TERM XCPU; set +e; finish $rc' EXIT
for sig in HUP INT USR1 USR2 TERM XCPU; do trap "exit $((128 + $(kill -l "$sig")))" "$sig"; done
echo RUNNING > status
fail() { echo "run_cluster.sh: $d: $*" >&2; exit 3; }
diag() { ${launcher[@]+"${launcher[@]}"} "$SBD_DIAG" "$@"; }
dav_steps() { grep -cE 'Davidson iteration [0-9]+\.[0-9]+ \(tol=' "$1" || true; }

if [ -z "$from_dets" ]; then
t=$(mktemp -d "${TMPDIR:-/tmp}/pubext_${conf}_${i}_XXXX")
"$PY" -u "$here/ext_sqd.py" sqd-dets Workflow "$t" > sqd_dets.log
# shellcheck disable=SC2086  # the option strings are word lists
(cd "$t" && diag --fcidump "$d/Workflow/fci_dump.txt" --adetfile AlphaDets.txt $OPTS --rdm 0 \
    --dump_matrix_form_wf matrixformwf.txt > sbd_solver_logfile.log 2>&1) &
wait $!
cp "$t/sbd_solver_logfile.log" sqd.log
"$PY" -u "$here/ext_sqd.py" ext-dets Workflow "$t" ext > ext_dets.log
if [ -n "$dump_dir" ]; then mkdir -p "$dump_dir/$conf/$i" && cp "$t/matrixformwf.txt" "$dump_dir/$conf/$i/"; fi
rm -rf "$t" || true
t=
fi
if [ "$dets_only" != 1 ]; then
    if [ -n "$OPTS3A" ]; then
        # shellcheck disable=SC2086
        (cd ext && diag --fcidump ../Workflow/fci_dump.txt --adetfile AlphaDets.txt $OPTS3A \
            > sbd_phaseA_logfile.log 2>&1) &
        wait $!
        ls ext/wfA.bin[0-9]* > /dev/null
        ! grep -q "halting iterations due to max_time limit" ext/sbd_phaseA_logfile.log || fail "phase A stopped on max_time"
        [ "$(grep -c '^ Davidson iteration 0\.' ext/sbd_phaseA_logfile.log || true)" -eq 10 ] ||
            { rm -f ext/wfA.bin[0-9]*; fail "phase A did not run 10 Davidson steps"; }
    fi
    # shellcheck disable=SC2086
    (cd ext && diag --fcidump ../Workflow/fci_dump.txt --adetfile AlphaDets.txt $OPTS3 --rdm 1 \
        > sbd_solver_logfile.log 2>&1) &
    wait $!
    [ -z "$OPTS3A" ] || rm -f ext/wfA.bin[0-9]*
fi
e() { grep -h -m1 "Zero-Body + One-Body + Two-Body energy" "$1" | awk '{print $NF}'; }
nb=$(wc -l < Workflow/address_for_lowest_energy_batch.txt)
nb=$((nb))
{
  echo "sqd    rerun $(grep -h 'Sample-based diagonalization: Energy' sqd.log | tail -1 | awk '{print $NF}')  published $(grep -h 'Lowest total energy value' run-sqd.log | tail -1 | awk '{print $NF}')  batch n^2 $((nb * nb)) in run-sqd.log: $(grep -c "Subspace dimension: $((nb * nb))\$" run-sqd.log || true)"
  echo "dprime rerun $(grep -h 'd-prime is' ext_dets.log)  published $(grep -h 'd-prime is' ext-SQD-run.log)"
  echo "aug    rerun $(grep -h 'Augmented subspace size' ext_dets.log | awk '{print $NF}')  published $(grep -h 'Augmented subspace size' ext-SQD-run.log | awk '{print $NF}')"
  [ "$dets_only" = 1 ] || echo "ext    rerun $(e ext/sbd_solver_logfile.log)  published $(grep -h 'Total energy based on augmented subspace' ext-SQD-run.log | awk '{print $NF}')"
  [ "$dets_only" = 1 ] || echo "steps $(grep -c 'Davidson iteration' ext/sbd_solver_logfile.log 2>/dev/null || true)${stop:+ (stopped by PUBEXT_STOP_AFTER_STEPS=$stop)}"
  [ ! -e Workflow/fci_dump.full.txt ] || echo "integrals rounded to 6 significant digits (Workflow/fci_dump.full.txt is the stored file)"
} > check.txt
! grep -qE "rerun +published|rerun  |published *\$|published  +batch" check.txt || fail "check.txt has an empty value"
[ "$dets_only" != 1 ] || exit 0
[ -s ext/1pRDM.txt ] && [ -s ext/2pRDM.txt ] || fail "no ext/1pRDM.txt or ext/2pRDM.txt"
! grep -q "halting iterations due to max_time limit" ext/sbd_solver_logfile.log || fail "the ext-SQD run stopped on max_time"
n=$(dav_steps ext/sbd_solver_logfile.log)
if [ -n "$stop" ]; then
    [ "$n" -eq "$nsteps" ] || fail "the ext-SQD run made $n Davidson steps, expected $nsteps"
else
    last=$({ grep -E 'Davidson iteration [0-9]+\.[0-9]+ \(tol=' ext/sbd_solver_logfile.log || true; } |
           tail -1 | sed 's/.*tol=\([^)]*\)).*/\1/')
    [ -n "$last" ] || fail "no Davidson step in ext/sbd_solver_logfile.log"
    echo "last residual $last (tolerance $tol)" >> check.txt
    [[ $last =~ ^[0-9]+(\.[0-9]*)?([eE][-+]?[0-9]+)?$ ]] || fail "last Davidson residual $last is not a number"
    awk -v r="$last" -v t="$tol" 'BEGIN { exit !(r + 0 < t + 0) }' ||
        fail "not converged: last Davidson residual $last is not below $tol"
fi
