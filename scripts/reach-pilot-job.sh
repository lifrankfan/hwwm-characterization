#!/usr/bin/env bash
# Worker only: no nested submissions. Use submit-reach-pilot.sh to review limits.
set -euo pipefail
ROOT=${HWWM_ROOT:?HWWM_ROOT must identify the repository}
export TORCH_HOME="$ROOT/data/torch"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
mkdir -p "$ROOT/outputs/reach-v3-pilot-v1"
cd "$ROOT"
"$ROOT/scripts/reach-v3.sh" collect --output "$ROOT/data/reach-v3-pilot-v1" \
  --seed 1000 --train-episodes 12 --val-episodes 6 --steps 64 \
  --image-size 224 --policy mixed --resume
PYTHON="$ROOT/.venv/dino/bin/python"
"$PYTHON" scripts/reach-learn.py audit --data-path "$ROOT/data/reach-v3-pilot-v1" \
  --output "$ROOT/outputs/reach-v3-pilot-v1/dataset-audit.json"
"$PYTHON" scripts/reach-learn.py cache --data-path "$ROOT/data/reach-v3-pilot-v1" \
  --cache "$ROOT/data/reach-v3-pilot-v1-features" --device cuda --batch-size 16 --threads 4 --resume
resume_args=()
if [[ -f "$ROOT/outputs/reach-v3-pilot-v1/model/checkpoints/model_latest.pth" ]]; then
  resume_args=(--resume)
fi
"$PYTHON" scripts/reach-learn.py train --cache "$ROOT/data/reach-v3-pilot-v1-features" \
  --output "$ROOT/outputs/reach-v3-pilot-v1/model" --device cuda --threads 4 \
  --history 3 --batch-size 4 --max-steps 2000 --train-seconds 120 \
  --save-every 25 --validation-windows 2 "${resume_args[@]}"
