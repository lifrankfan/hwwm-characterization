#!/usr/bin/env bash
# One authorization covers this single ten-minute job; no automatic retries.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --submit && "$1" != --dry-run ) ]]; then
  echo 'Usage: scripts/submit-reach-continuation.sh [--dry-run|--submit]' >&2
  exit 2
fi
export HWWM_ROOT="$ROOT"
command=(sbatch --parsable --export=ALL --account=bikd-delta-gpu --partition=gpuA100x4
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=24G --gpus-per-node=1
  --time=00:10:00 --job-name=reach-continue --chdir="$ROOT"
  --output="$ROOT/logs/slurm/reach-continue-%j.out" "$ROOT/scripts/reach-continuation-job.sh")
echo 'One A100, ten-minute hard cap: at most 0.1667 additional GPU-hours.'
printf '%q ' "${command[@]}"
printf '\n'
if [[ ${1:---dry-run} != --submit ]]; then
  echo 'DRY RUN: no job submitted.'
  exit 0
fi
out="$ROOT/outputs/reach-v3-continuation-v1"
if [[ -e "$out/submissions.jsonl" ]]; then
  echo 'This bounded continuation was already submitted; refusing another budget-consuming request.' >&2
  exit 2
fi
reach_queued_names=$(squeue -u "$(id -un)" -h -o '%j')
if rg -q '^(reach-pilot|reach-continue)$' <<< "$reach_queued_names"; then
  echo 'An existing Reach job is queued/running; refusing concurrent spending.' >&2
  exit 2
fi
mkdir -p "$ROOT/logs/slurm" "$out"
reach_job_id=$("${command[@]}")
"$ROOT/.venv/dino/bin/python" - "$out/submissions.jsonl" "$reach_job_id" <<'PY'
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
record = dict(job_id=sys.argv[2], submitted_utc=datetime.now(timezone.utc).isoformat(),
              requested_gpus=1, requested_wall_minutes=10, nominal_gpu_hour_cap=10/60,
              authorization='User allowed up to 10 additional GPU minutes for continuation; single job, no retry.')
with Path(sys.argv[1]).open('x') as stream:
    stream.write(json.dumps(record) + '\n')
print('Submitted bounded continuation job', sys.argv[2])
PY
