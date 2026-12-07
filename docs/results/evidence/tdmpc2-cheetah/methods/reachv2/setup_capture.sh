#!/bin/bash
# Shared Delta configuration for all Cheetah Run allocations.
module load pytorch-conda
conda activate tdmpc2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 MUJOCO_GL=egl
export PATH="/usr/local/bin:$PATH:/usr/local/cuda-12.9/bin"
export NSYS_BIN=${NSYS_BIN:-/usr/local/bin/nsys}
export NCU_BIN=${NCU_BIN:-/usr/local/cuda-12.9/bin/ncu}

STUDY_REPO=${SLURM_SUBMIT_DIR:?Submit from the repository root}
HARNESS="$STUDY_REPO/profiling/tdmpc2/cheetah/reachv2"
: "${RUN_ID:?Set RUN_ID to the selected Cheetah study ID}"
[[ "$RUN_ID" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
RAW_ROOT="$STUDY_REPO/results/tdmpc2/cheetah/$RUN_ID"
REPORT_ROOT="$STUDY_REPO/experiments/tdmpc2/cheetah/$RUN_ID"
export PYTHON_BIN=${PYTHON_BIN:-/u/czhu3/.conda/envs/tdmpc2/bin/python}
export TDMPC2_ROOT=${TDMPC2_ROOT:-"$STUDY_REPO/tdmpc2"}
export CHECKPOINT=${CHECKPOINT:-"$TDMPC2_ROOT/checkpoints/cheetah-run-1.pt"}
export INPUT_BANK=${INPUT_BANK:-"$RAW_ROOT/inputs/cheetah-run.pt"}
for item in "$PYTHON_BIN" "$TDMPC2_ROOT/tdmpc2/config.yaml" "$CHECKPOINT"; do
    [[ -f "$item" && -r "$item" ]] || { printf 'Missing or unreadable: %s\n' "$item" >&2; return 1; }
done
[[ -x "$PYTHON_BIN" ]]

validate_capture_paths() {
    local runner="$1" replay="$2" item
    local files=("$HARNESS/$runner" "$TDMPC2_ROOT/tdmpc2/tdmpc2.py")
    if [[ "$replay" == required ]]; then
        files+=("$INPUT_BANK" "$INPUT_BANK.json")
    fi
    for item in "${files[@]}"; do
        [[ -f "$item" && -r "$item" ]] || { printf 'Missing or unreadable: %s\n' "$item" >&2; return 1; }
    done
}
