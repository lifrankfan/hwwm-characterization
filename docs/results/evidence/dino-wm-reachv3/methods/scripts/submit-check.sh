#!/usr/bin/env bash
# One-update GPU checks, capped at three allocated GPU minutes each.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# != 1 || ( $1 != pusht && $1 != cheetah ) ]]; then
  echo 'Usage: scripts/submit-check.sh {pusht|cheetah}' >&2
  exit 2
fi
PARTITION=${SLURM_PARTITION:-gpuA100x4}
if [[ ${PARTITION,,} == *interactive* ]]; then
  echo 'Interactive partitions are disabled; select a batch partition such as gpuA100x4.' >&2
  exit 2
fi
export HWWM_ROOT="$ROOT"
mkdir -p "$ROOT/logs/slurm"
exec sbatch --export=ALL --account="${SLURM_ACCOUNT:-bikd-delta-gpu}" \
  --partition="$PARTITION" --gpus-per-node=1 --nodes=1 --ntasks=1 \
  --cpus-per-task=2 --mem=16G --time=00:03:00 \
  --job-name="hwwm-check-$1" --chdir="$ROOT" \
  --output="$ROOT/logs/slurm/%x-%j.out" \
  "$ROOT/scripts/smoke.sh" "$1"
