#!/usr/bin/env bash
set -euo pipefail
part=${1:?Specify measurements or counters}
case "$part" in measurements|counters) ;; *) echo "Unknown part: $part" >&2; exit 2 ;; esac
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
: "${SLURM_JOB_ID:?Run inside a one-hour one-A40 Slurm allocation}"
export TZ=UTC OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p reach_sweep_results/logs
exec > >(tee "reach_sweep_results/logs/${part}-${SLURM_JOB_ID}.log") 2>&1
# Leave one minute before Slurm kills the allocation; controller stops phases earlier.
exec timeout --signal=TERM --kill-after=5s 3540s "${REACH_PYTHON:-$root/.venv/reach/bin/python}" \
  experiments/reach_sweep/collect.py run --part "$part" \
  --prepared "${REACH_SWEEP_PREPARED:-$root/reach_sweep_results/prepared-v1}"
