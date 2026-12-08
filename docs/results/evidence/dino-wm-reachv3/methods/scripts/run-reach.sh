#!/usr/bin/env bash
# Direct, CPU-only training/config inspection. Never invokes a scheduler.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export CUDA_VISIBLE_DEVICES=""
export ACCELERATE_USE_CPU=true
export WANDB_MODE=disabled
export DATASET_DIR=${DATASET_DIR:-$ROOT/data}
export TORCH_HOME=${TORCH_HOME:-$ROOT/data/torch}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
for arg in "$@"; do
  if [[ "$arg" == -m || "$arg" == --multirun ]]; then
    echo 'ReachV3 wrapper only permits direct single runs; scheduler/multirun is disabled.' >&2
    exit 2
  fi
  if [[ "$arg" == hydra/launcher=* && "$arg" != hydra/launcher=basic ]] || \
     [[ "$arg" == plan_settings.plan_cfg_path=* && "$arg" != plan_settings.plan_cfg_path=null ]]; then
    echo 'ReachV3 launcher and automatic planning jobs are disabled.' >&2
    exit 2
  fi
done
cd "$ROOT/dino_wm"
exec "$ROOT/.venv/dino/bin/python" train.py --config-name train_reach \
  env.num_workers=0 ckpt_base_path="$ROOT" "$@"
