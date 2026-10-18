#!/usr/bin/env bash
# Explicit GPU inference entry point. Never submits a job.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -z ${SLURM_JOB_ID:-} || -z ${SLURM_JOB_GPUS:-} ]]; then
  echo 'GPU inference requires an allocated Slurm GPU job.' >&2
  exit 2
fi
reach_allocated_cuda=${CUDA_VISIBLE_DEVICES:?Slurm must set CUDA_VISIBLE_DEVICES}
source "$ROOT/scripts/reach-cpu-env.sh"
# Retain software rendering, while exposing the allocated GPU to PyTorch.
export CUDA_VISIBLE_DEVICES="$reach_allocated_cuda"
export TORCH_HOME=${TORCH_HOME:-$ROOT/data/torch}
exec "$ROOT/.venv/reach/bin/python" "$ROOT/scripts/reach-v3.py" "$@"
