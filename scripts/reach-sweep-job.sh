#!/usr/bin/env bash
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:05:00
#SBATCH --job-name=reach-sweep
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=${HWWM_ROOT:-$ROOT}
if [[ ${1:-} != --allow-gpu ]]; then
  echo 'Disabled: requires explicit --allow-gpu and a Slurm GPU allocation.' >&2
  exit 2
fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec timeout --signal=TERM --kill-after=5s 285s "$ROOT/.venv/reach/bin/python" "$ROOT/scripts/reach-sweep.py" run "$@"
