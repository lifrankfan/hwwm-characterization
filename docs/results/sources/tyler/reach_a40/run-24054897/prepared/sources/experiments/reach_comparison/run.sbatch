#!/usr/bin/env bash
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=reach-new
#SBATCH --output=reach-new-%j.log
set -euo pipefail
# Submit from repository root. Override site account/partition with sbatch flags.
root=${HWWM_ROOT:-${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}}
cd "$root"
export TZ=UTC OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MUJOCO_GL=egl
py=${REACH_PYTHON:-$root/.venv/reach/bin/python}
prepared=${REACH_NEW_PREPARED:-$root/reach_new_results/prepared-v1}
out="$root/reach_new_results/run-${SLURM_JOB_ID:?}"
limit=14340
args=()
if [[ $# -gt 0 ]]; then
  if [[ $# -ne 2 || $1 != --only ]]; then
    echo 'Reserve usage: sbatch --time=01:00:00 experiments/reach_comparison/run.sbatch --only PHASE' >&2
    exit 2
  fi
  limit=3540
  args=(--only "$2")
fi
# All descendants are bounded; no new allocations, retries or training.
# exec lets Slurm release the allocation as soon as the suite finishes.
exec timeout --signal=TERM --kill-after=5s "${limit}s" "$py" \
  experiments/reach_comparison/study.py run --prepared "$prepared" --output "$out" "${args[@]}"
