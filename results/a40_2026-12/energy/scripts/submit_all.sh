#!/bin/bash
# Submit every energy job. Each GPU-hour estimate is approximate.
#   export SLURM_ACCOUNT=<allocation>          # e.g. the team's Delta GPU account
#   export HWWM_PROFILE_ROOT=<architecture-lifan3 checkout with .envs>
#   export CYZ4_ROOT=<tdmpc2-profiling-cyz4 checkout>
#   bash submit_all.sh            # DRY_RUN=1 bash submit_all.sh to only print
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
: "${SLURM_ACCOUNT:?}" "${HWWM_PROFILE_ROOT:?}" "${CYZ4_ROOT:?}"
run() { echo "+ $*"; [[ "${DRY_RUN:-0}" == 1 ]] || "$@"; }
BASE=(--samples 64 --iterations 3 --horizon 5 --elites 8)   # poster baseline N64 I3 H5

# 1. Decision energy, eager vs CUDA graph (TD-MPC2) and native vs history reuse (DINO-WM)
for P in gpuA40x4 gpuH200x8; do
    run env PARTITION=$P TIME_LIMIT=00:30:00 bash "$HERE/energy_study.sbatch" tdmpc2 --execution graph "${BASE[@]}"
    run env PARTITION=$P TIME_LIMIT=00:50:00 bash "$HERE/energy_study.sbatch" dino --execution cached "${BASE[@]}" \
        --warmup 3 --block-seconds 30
done
# 1b. Graph energy at N512 I6 H3 to tie in with the existing 3.6 J/decision baseline (A40)
run env PARTITION=gpuA40x4 TIME_LIMIT=00:30:00 bash "$HERE/energy_study.sbatch" tdmpc2 --execution graph \
    --samples 512 --iterations 6 --horizon 3 --elites 64

# 2. TD-MPC2 isolated stage energy at N64 and N1024 (existing data is N512 only)
H="$CYZ4_ROOT/profiling/tdmpc2/cheetah/reachv2"
run cp "$HERE/run_stage_energy_sweep.py" "$HERE/stage_energy_sweep.sbatch" "$H/"
cd "$CYZ4_ROOT"
export RUN_ID="${RUN_ID:-2026-11-18-cheetah-run}"
S="profiling/tdmpc2/cheetah/reachv2/stage_energy_sweep.sbatch"
run sbatch --account="$SLURM_ACCOUNT" --partition=gpuA40x4 "$S" n64-i3-h5 "${BASE[@]}"
run sbatch --account="$SLURM_ACCOUNT" --partition=gpuA40x4 "$S" n1024-i6-h3 --samples 1024 --iterations 6 --horizon 3 --elites 64
run sbatch --account="$SLURM_ACCOUNT" --partition=gpuH200x8 "$S" n64-i3-h5 "${BASE[@]}"
run sbatch --account="$SLURM_ACCOUNT" --partition=gpuH200x8 "$S" n512-i6-h3 --samples 512 --iterations 6 --horizon 3 --elites 64
squeue -u "$USER"
