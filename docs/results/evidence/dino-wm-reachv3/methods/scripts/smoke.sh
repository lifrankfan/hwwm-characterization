#!/usr/bin/env bash
set -euo pipefail
# Slurm executes a copied script from its spool, so preserve the submitter's root.
ROOT=${HWWM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
if [[ ! -d "$ROOT/.venv" && -n ${SLURM_SUBMIT_DIR:-} ]]; then
  ROOT=$SLURM_SUBMIT_DIR
fi
TASK=${1:-both}
if [[ $# -gt 1 || ( $TASK != pusht && $TASK != cheetah && $TASK != both ) ]]; then
  echo 'Usage: scripts/smoke.sh [pusht|cheetah|both]' >&2
  exit 2
fi
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
if [[ $TASK == pusht || $TASK == both ]]; then
  "$ROOT/.venv/dino/bin/python" "$ROOT/scripts/smoke.py" pusht env=pusht \
    training.batch_size=2 env.num_workers=0 env.dataset.n_rollout=1 \
    ckpt_base_path="$ROOT" hydra.run.dir="$ROOT/outputs/smoke-pusht-${SLURM_JOB_ID:-local}"
fi
if [[ $TASK == cheetah || $TASK == both ]]; then
  "$ROOT/.venv/tdmpc2/bin/python" "$ROOT/scripts/smoke.py" cheetah \
    task=cheetah-run model_size=5 batch_size=8 steps=1000 buffer_size=1000 \
    compile=false enable_wandb=false iterations=1 num_samples=16 num_elites=4 num_pi_trajs=2
fi
