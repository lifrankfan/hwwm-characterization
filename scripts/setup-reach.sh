#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export CUDA_VISIBLE_DEVICES=""
BASE_PYTHON=${REACH_BASE_PYTHON:-$ROOT/.venv/tdmpc2/bin/python}
"$BASE_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 11), "ReachV3 requires Python 3.11 for these pins"'
if [[ ! -x "$ROOT/.venv/reach/bin/python" ]]; then
  "$BASE_PYTHON" -m venv --system-site-packages "$ROOT/.venv/reach"
fi
"$ROOT/.venv/reach/bin/python" -m pip install -r "$ROOT/environments/reach-v3.txt"
"$ROOT/.venv/reach/bin/python" -m pip check
"$ROOT/.venv/reach/bin/python" - <<'PY'
import importlib.metadata as m
for name in ('metaworld', 'gymnasium', 'mujoco', 'torch', 'torchvision'):
    print(name, m.version(name))
PY
echo 'ReachV3 dependencies ready. No data collection, training, or scheduler submission was started.'
