#!/usr/bin/env bash
# Default is a printable review. --submit is an explicit budget-consuming step.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --submit && "$1" != --dry-run ) ]]; then
  echo 'Usage: scripts/submit-reach-pilot.sh [--dry-run|--submit]' >&2
  exit 2
fi
export HWWM_ROOT="$ROOT"
command=(sbatch --parsable --export=ALL --account=bikd-delta-gpu --partition=gpuA100x4
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=24G --gpus-per-node=1
  --time=00:05:00 --job-name=reach-pilot --chdir="$ROOT"
  --output="$ROOT/logs/slurm/reach-pilot-%j.out" "$ROOT/scripts/reach-pilot-job.sh")
echo 'Pilot: one A100, hard 5-minute cap: at most 0.0834 GPU-hours (0.84% of a 10-hour budget).'
echo 'Collect 12 training / 6 validation episodes; cache frozen DINO features; train and validate prediction.'
printf '%q ' "${command[@]}"
printf '\n'
if [[ ${1:---dry-run} == --submit ]]; then
  reach_queued_names=$(squeue -u "$(id -un)" -h -o '%j')
  if rg -q '^reach-pilot$' <<< "$reach_queued_names"; then
    echo 'A reach-pilot job is already queued/running; refusing duplicate submission.' >&2
    exit 2
  fi
  mkdir -p "$ROOT/logs/slurm"
  reach_job_id=$("${command[@]}")
  mkdir -p "$ROOT/outputs/reach-v3-pilot-v1"
  "$ROOT/.venv/dino/bin/python" - "$ROOT/outputs/reach-v3-pilot-v1/submissions.jsonl" "$reach_job_id" <<'PY'
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
record = dict(job_id=sys.argv[2], submitted_utc=datetime.now(timezone.utc).isoformat(),
              requested_gpus=1, requested_wall_minutes=5, nominal_gpu_hour_cap=5/60,
              note='This records requests for this pilot, not the remaining semester balance.')
with Path(sys.argv[1]).open('a') as stream:
    stream.write(json.dumps(record) + '\n')
print('Submitted bounded pilot job', sys.argv[2])
PY
else
  echo 'DRY RUN: no request was sent to Slurm and no GPU hours were spent.'
fi
