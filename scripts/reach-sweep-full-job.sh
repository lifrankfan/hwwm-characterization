#!/usr/bin/env bash
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=09:00:00
#SBATCH --job-name=reach-sweep-full
set -euo pipefail
if [[ ${1:-} != --allow-gpu || $# -ne 1 ]]; then
  echo 'Disabled: full sweep requires explicit --allow-gpu.' >&2
  exit 2
fi
exec bash "${HWWM_ROOT:?Set HWWM_ROOT}/scripts/reach-sweep-job.sh" --allow-gpu --full
