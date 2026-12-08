#!/usr/bin/env bash
set -euo pipefail
# Slurm executes a copied script from its spool, so preserve the submitter's root.
ROOT=${HWWM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
if [[ ! -d "$ROOT/.venv" && -n ${SLURM_SUBMIT_DIR:-} ]]; then
  ROOT=$SLURM_SUBMIT_DIR
fi
export MUJOCO_GL=${MUJOCO_GL:-egl}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
cd "$ROOT/tdmpc2/tdmpc2"
exec "$ROOT/.venv/tdmpc2/bin/python" train.py task=cheetah-run model_size=5 \
  enable_wandb=false "$@"
