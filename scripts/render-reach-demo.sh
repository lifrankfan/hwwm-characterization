#!/usr/bin/env bash
# CPU software rendering and libx264 encoding; never submits a scheduler job.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/scripts/reach-cpu-env.sh"
exec "$ROOT/.venv/reach/bin/python" "$ROOT/scripts/render-reach-demo.py" "$@"
