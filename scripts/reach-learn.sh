#!/usr/bin/env bash
# Direct CPU-only entry point. Does not submit scheduler jobs.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=2
export TORCH_HOME=${TORCH_HOME:-$ROOT/data/torch}
exec "$ROOT/.venv/dino/bin/python" "$ROOT/scripts/reach-learn.py" "$@"
