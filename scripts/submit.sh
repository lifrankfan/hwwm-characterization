#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# -lt 1 || ( $1 != pusht && $1 != cheetah ) ]]; then
  echo 'Usage: scripts/submit.sh {pusht|cheetah} [Hydra overrides ...]' >&2
  exit 2
fi
TASK=$1
shift
PARTITION=${SLURM_PARTITION:-gpuA100x4}
if [[ ${PARTITION,,} == *interactive* ]]; then
  echo 'Interactive partitions are disabled; select a batch partition such as gpuA100x4.' >&2
  exit 2
fi
export HWWM_ROOT="$ROOT"
mkdir -p "$ROOT/logs/slurm"
exec sbatch --export=ALL --account="${SLURM_ACCOUNT:-bikd-delta-gpu}" \
  --partition="$PARTITION" \
  --gpus-per-node=1 --nodes=1 --ntasks=1 --cpus-per-task="${JOB_CPUS:-8}" \
  --mem="${JOB_MEMORY:-64G}" --time="${JOB_TIME:-24:00:00}" \
  --job-name="hwwm-$TASK" --chdir="$ROOT" \
  --output="$ROOT/logs/slurm/%x-%j.out" \
  "$ROOT/scripts/run-$TASK.sh" "$@"
