#!/usr/bin/env bash
set -euo pipefail
ROOT=${HWWM_ROOT:?HWWM_ROOT must identify the repository}
cd "$ROOT"
mkdir -p outputs/reach-v3-continuation-v1/goalcheck
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
exec timeout --signal=TERM --kill-after=3s 110s "$ROOT/scripts/reach-gpu.sh" plan \
  --device cuda --checkpoint "$ROOT/outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth" \
  --seed 10000 --episodes 1 --max-steps 100 --samples 16 --topk 4 \
  --iterations 2 --horizon 5 --threads 4 --goal-settle-steps 20 \
  --profile-stages --wall-seconds 90 \
  --output "$ROOT/outputs/reach-v3-continuation-v1/goalcheck/evaluation.json"
