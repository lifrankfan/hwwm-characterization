#!/usr/bin/env bash
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --job-name=reach-a40-short
#SBATCH --output=reach_a40/slurm-%j.log
set -euo pipefail
root=${HWWM_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}
cd "$root"
export TZ=UTC OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MUJOCO_GL=egl
py=${REACH_PYTHON:-$root/.venv/reach/bin/python}
prepared=${REACH_A40_PREPARED:-$root/reach_a40/prepared-v1}
# Slurm bounds the complete allocation, including verification and loading.
# No automatic retries or reserve allocation. Outputs never overwrite old runs.
exec timeout --signal=TERM --kill-after=5s 8940s "$py" \
  experiments/reach_comparison/study.py run --profile a40-short \
  --prepared "$prepared" --output "$root/reach_a40/run-${SLURM_JOB_ID:?}"
