#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if ! command -v conda >/dev/null; then
  if type module >/dev/null 2>&1; then module load miniforge3-python; fi
fi
command -v conda >/dev/null || { echo 'Conda is required (on Delta: module load miniforge3-python).' >&2; exit 1; }
git -C "$ROOT" submodule update --init --recursive
patch="$ROOT/patches/dinov2-pin.patch"
if git -C "$ROOT/dino_wm" apply --reverse --check "$patch" 2>/dev/null; then
  echo 'DINOv2 compatibility patch already applied.'
else
  git -C "$ROOT/dino_wm" apply --check "$patch"
  git -C "$ROOT/dino_wm" apply "$patch"
fi
for spec in dino:3.9:dino-pusht tdmpc2:3.11:tdmpc2-cheetah; do
  IFS=: read -r name version requirements <<< "$spec"
  prefix="$ROOT/.venv/$name"
  if [[ ! -x "$prefix/bin/python" ]]; then
    conda create -y --override-channels -c conda-forge -p "$prefix" "python=$version" pip
  fi
  "$prefix/bin/python" -m pip install -r "$ROOT/environments/$requirements.txt" \
    -c "$ROOT/environments/$requirements.lock.txt"
  "$prefix/bin/python" "$ROOT/scripts/check-deps.py"
done
"$ROOT/.venv/dino/bin/python" "$ROOT/scripts/download-pusht.py"
"$ROOT/.venv/dino/bin/python" "$ROOT/scripts/cache-models.py"
