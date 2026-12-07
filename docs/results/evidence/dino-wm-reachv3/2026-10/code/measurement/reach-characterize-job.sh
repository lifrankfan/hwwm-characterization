#!/usr/bin/env bash
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:15:00
#SBATCH --job-name=reach-characterize
set -euo pipefail
# Explicit allowance is the minimum of reviewed physical and site-equivalent budgets.
if [[ ${1:-} != --allow-gpu || -z ${SLURM_JOB_ID:-} || -z ${SLURM_JOB_GPUS:-} ]]; then
  echo 'Requires --allow-gpu inside a Slurm GPU allocation.' >&2; exit 2
fi
root=${HWWM_ROOT:?Set HWWM_ROOT}
prepared=${REACH_PREPARED:?Set REACH_PREPARED to a CPU-validated prepared study}
allowance=${REACH_AVAILABLE_GPU_SECONDS:?Set reviewed remaining allowance in physical GPU seconds, after site billing conversion}
if [[ ! $allowance =~ ^[0-9]+$ ]] || (( allowance < 8100 )); then
  echo 'This job requires 8100 available GPU seconds after accounting/billing review.' >&2; exit 2
fi
cd "$root"
py="$root/.venv/reach/bin/python"
# Verify frozen source/asset hashes BEFORE loading CUDA or commencing phases.
"$py" - "$prepared" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);m=json.loads((p/'manifest.json').read_text())
assert json.loads((p/'cpu-equivalence.json').read_text())['status']=='passed'
for name,expected in m['source_and_asset_sha256'].items():
 h=hashlib.sha256()
 with open(name,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 assert h.hexdigest()==expected, f'Changed prepared asset: {name}; prepare a new study'
PY
mapfile -t assets < <("$py" - "$prepared" <<'PYASSET'
import json,sys
from pathlib import Path
m=json.loads((Path(sys.argv[1])/'manifest.json').read_text())
print(m['checkpoint']);print(m['config_path'])
PYASSET
)
common=(--checkpoint "${assets[0]}" --config "${assets[1]}")
out="$root/outputs/dino-wm/reach-v3/a100/$SLURM_JOB_ID"
mkdir "$out"
cp "$prepared/manifest.json" "$out/manifest.json"
export TZ=UTC OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
printf 'phase,requested_seconds,actual_seconds,exit_code,gpus,physical_gpu_hours\n' > "$out/budget.csv"
telemetry_pid=''
cleanup() { if [[ -n $telemetry_pid ]]; then kill "$telemetry_pid" 2>/dev/null || true; wait "$telemetry_pid" 2>/dev/null || true; fi; }
trap cleanup EXIT
nvidia-smi --id="${CUDA_VISIBLE_DEVICES:?}" --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader,nounits --loop-ms=100 > "$out/power.csv" &
telemetry_pid=$!
run_phase() {
  local label=$1 cap=$2;shift 2
  local begin=$SECONDS status=0
  timeout --signal=TERM --kill-after=5s "${cap}s" "$@" > "$out/$label.log" 2>&1 || status=$?
  local duration=$((SECONDS-begin))
  "$py" - "$out/budget.csv" "$label" "$cap" "$duration" "$status" <<'PY'
import csv,sys
with open(sys.argv[1],'a') as f:csv.writer(f).writerow([*sys.argv[2:],1,int(sys.argv[4])/3600])
PY
  # Preserve failure and move on; never repeat a failed capture automatically.
  echo "$label: exit=$status elapsed=${duration}s"
}
for block in 0 1 2; do
  run_phase "clean-$block" 900 "$py" scripts/reach-characterize.py run --allow-gpu "${common[@]}" --phase clean --seed "$((2000+100*block))" --seconds 840 --output "$out/clean-$block"
done
run_phase scaling 1500 "$py" scripts/reach-characterize.py run --allow-gpu "${common[@]}" --phase scaling --seconds 1440 --output "$out/scaling"
run_phase stages 1800 "$py" scripts/reach-characterize.py run --allow-gpu "${common[@]}" --phase stages --seconds 1740 --output "$out/stages"
if command -v nsys >/dev/null; then
  run_phase trace 600 nsys profile --trace=cuda,nvtx,osrt --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=false --output="$out/timeline" "$py" scripts/reach-characterize.py run --allow-gpu "${common[@]}" --phase trace --seconds 540 --output "$out/trace"
else
  printf 'Nsight Systems unavailable\n' > "$out/trace-unavailable.txt"
fi
# Set NCU to the locally installed binary if it is not on PATH.
ncu=${NCU:-ncu}
if command -v "$ncu" >/dev/null; then
  # One launch only, small metric section; no full-application replay.
  # Native batch/history/horizon, reduced serial iterations. Partial coverage by design.
  run_phase counters 900 "$ncu" --target-processes all --profile-from-start off --launch-count 1 --kernel-name "${REACH_KERNEL_FILTER:-regex:.*gemm.*}" --section SpeedOfLight --force-overwrite --export "$out/counters" "$py" scripts/reach-characterize.py run --allow-gpu "${common[@]}" --phase counters --iterations 1 --seconds 840 --output "$out/counter-input"
else
  printf 'Nsight Compute unavailable; no retry\n' > "$out/counters-unavailable.txt"
fi
run_phase calibrate 300 "$py" scripts/reach-characterize.py run --allow-gpu "${common[@]}" --phase calibrate --seconds 240 --output "$out/calibrate"
# Figure/report generation is intentionally CPU-only, outside the allocation.
