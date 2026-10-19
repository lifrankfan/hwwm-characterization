#!/usr/bin/env bash
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:05:00
#SBATCH --job-name=reach-sweep-pilot
# No submission happens here. Default refuses execution; explicit GPU opt-in required.
set -euo pipefail
if [[ ${1:-} != --allow-gpu || -z ${SLURM_JOB_ID:-} || -z ${SLURM_JOB_GPUS:-} || -z ${CUDA_VISIBLE_DEVICES:-} ]]; then
  echo 'Disabled: requires --allow-gpu and an existing Slurm GPU allocation.' >&2
  exit 2
fi
ROOT=${HWWM_ROOT:?Set HWWM_ROOT to the repository root before submission}
shift
profile=pilot
if [[ ${1:-} == --full ]]; then profile=full; shift; fi
if [[ $# -ne 0 ]]; then echo 'Unexpected arguments' >&2; exit 2; fi
if [[ $profile == full ]]; then
  limit=32340
  args=(--seconds 32040)
else
  limit=285
  args=(--cell 0 --repeats 3 --seconds 240)
fi
out="$ROOT/outputs/reach-characterization/$SLURM_JOB_ID"
mkdir -p "$ROOT/outputs/reach-characterization"
mkdir "$out" # Refuse overwrite/requeue into an existing run.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TZ=UTC
cd "$ROOT"
git rev-parse HEAD > "$out/repo-commit.txt"
git -C dino_wm rev-parse HEAD > "$out/dino-commit.txt"
git diff > "$out/working-tree.patch"
cp scripts/reach-sweep.py scripts/reach_planning.py scripts/reach_timing.py "$out/"
"$ROOT/.venv/reach/bin/python" -m pip freeze > "$out/packages.txt"
nvidia-smi -q > "$out/gpu-start.txt"
power_pid=''
cleanup() {
  if [[ -n $power_pid ]]; then kill "$power_pid" 2>/dev/null || true; wait "$power_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
# Hardware telemetry only executes inside an explicitly enabled GPU job.
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" \
  --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu \
  --format=csv,noheader,nounits --loop-ms=100 > "$out/power.csv" &
power_pid=$!
sleep 5
timeout --signal=TERM --kill-after=5s "$limit" "$ROOT/.venv/reach/bin/python" \
  "$ROOT/scripts/reach-sweep.py" run --allow-gpu "${args[@]}" --output "$out/results.jsonl"
sleep 5
nvidia-smi -q > "$out/gpu-end.txt"
