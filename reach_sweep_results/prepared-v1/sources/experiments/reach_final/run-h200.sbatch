#!/usr/bin/env bash
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --job-name=reach-final-h200
#SBATCH --output=characterization_final_results/h200-%j.log
set -euo pipefail
root=${HWWM_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}
cd "$root"
export TZ=UTC OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec timeout --signal=TERM --kill-after=5s 8940s "${REACH_PYTHON:-$root/.venv/reach/bin/python}" \
 experiments/reach_final/collect.py run --gpu h200 \
 --prepared "${REACH_FINAL_PREPARED:-$root/characterization_final_results/prepared-reach-final-v1}"
