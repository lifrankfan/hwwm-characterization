#!/usr/bin/env bash
set -euo pipefail
ROOT=${HWWM_ROOT:?HWWM_ROOT must identify the repository}
cd "$ROOT"
export TORCH_HOME="$ROOT/data/torch"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
exec "$ROOT/.venv/dino/bin/python" "$ROOT/scripts/reach-continuation.py"
