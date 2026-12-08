#!/usr/bin/env bash
# Budget-limited batch trials: at most ten GPU minutes per submission.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# -lt 1 || ( $1 != pusht && $1 != cheetah ) ]]; then
  echo 'Usage: scripts/submit-small.sh {pusht|cheetah} [Hydra overrides ...]' >&2
  exit 2
fi
TASK=$1
shift
export JOB_TIME=00:10:00
export JOB_MEMORY=${JOB_MEMORY:-32G}
export JOB_CPUS=${JOB_CPUS:-4}
export OMP_NUM_THREADS=$JOB_CPUS
if [[ $TASK == pusht ]]; then
  exec "$ROOT/scripts/submit.sh" pusht training.epochs=1 \
    env.dataset.n_rollout=10 training.batch_size=16 env.num_workers=2 "$@"
else
  # Cheetah has 2,500 seed steps. 3,000 steps enters actual learning.
  exec "$ROOT/scripts/submit.sh" cheetah steps=3000 buffer_size=10000 \
    eval_episodes=1 compile=false save_video=false exp_name=small "$@"
fi
