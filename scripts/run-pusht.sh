#!/usr/bin/env bash
set -euo pipefail
# Slurm executes a copied script from its spool, so preserve the submitter's root.
ROOT=${HWWM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
if [[ ! -d "$ROOT/.venv" && -n ${SLURM_SUBMIT_DIR:-} ]]; then
  ROOT=$SLURM_SUBMIT_DIR
fi
export DATASET_DIR=${DATASET_DIR:-$ROOT/data}
export WANDB_MODE=${WANDB_MODE:-disabled}
export TORCH_HOME=${TORCH_HOME:-$ROOT/data/torch}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
cd "$ROOT/dino_wm"
exec "$ROOT/.venv/dino/bin/python" train.py env=pusht frameskip=5 num_hist=3 \
  ckpt_base_path="$ROOT" env.num_workers=8 "$@"
