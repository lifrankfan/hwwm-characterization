#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/scripts/reach-cpu-env.sh"
export TORCH_HOME=${TORCH_HOME:-$ROOT/data/torch}
exec "$ROOT/.venv/reach/bin/python" "$ROOT/scripts/reach-v3.py" "$@"
