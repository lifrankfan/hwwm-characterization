#!/bin/bash -l
# Decision energy, native vs optimized (TD-MPC2 CUDA graph / DINO-WM history reuse).
# Runs on an architecture-lifan3 checkout with its .envs (see that branch's SETUP.md).
#
#   export SLURM_ACCOUNT=<allocation>  HWWM_PROFILE_ROOT=/path/to/architecture-lifan3/checkout
#   PARTITION=gpuA40x4  bash energy_study.sbatch tdmpc2 --execution graph
#   PARTITION=gpuH200x8 bash energy_study.sbatch dino   --execution cached --warmup 3 --block-seconds 30
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -euo pipefail
MODEL="${1:?Pass dino or tdmpc2}"; shift
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    : "${SLURM_ACCOUNT:?Set SLURM_ACCOUNT}"; : "${HWWM_PROFILE_ROOT:?Set HWWM_PROFILE_ROOT to an architecture-lifan3 checkout}"
    PARTITION="${PARTITION:-gpuA40x4}"
    HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
    RUN_DIR="$(mktemp -d "$HWWM_PROFILE_ROOT/results/energy-$MODEL-$PARTITION-XXXXXXXX")"
    mkdir -p "$RUN_DIR/source" "$HWWM_PROFILE_ROOT/logs"
    cp "$HWWM_PROFILE_ROOT/benchmarks/study.py" "$HWWM_PROFILE_ROOT/benchmarks/profile_inference.py" \
       "$HERE/energy_study.py" "$HERE/energy_study.sbatch" "$RUN_DIR/source/"
    printf '%q ' "$MODEL" "$@" > "$RUN_DIR/source/arguments.txt"
    sbatch --account="$SLURM_ACCOUNT" --partition="$PARTITION" --time="${TIME_LIMIT:-00:45:00}" \
        --job-name="energy-$MODEL" --chdir="$HWWM_PROFILE_ROOT" \
        --output="$HWWM_PROFILE_ROOT/logs/%x-%j.out" \
        --export="ALL,HWWM_PROFILE_ROOT=$HWWM_PROFILE_ROOT,ENERGY_RUN=$RUN_DIR" \
        "$RUN_DIR/source/energy_study.sbatch" "$MODEL" "$@"
    echo "Run directory: $RUN_DIR"
    exit 0
fi
case "$MODEL" in dino) ENV_DIR=dino_wm ;; tdmpc2) ENV_DIR=tdmpc2 ;; *) echo 'Expected dino or tdmpc2' >&2; exit 2 ;; esac
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HWWM_PROFILE_ROOT/.envs/$ENV_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED=1 MUJOCO_GL=egl
export TORCH_HOME="$HWWM_PROFILE_ROOT/.cache/torch"
cd "$HWWM_PROFILE_ROOT"
nvidia-smi --query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.max.sm,power.limit,temperature.gpu --format=csv | tee "$ENERGY_RUN/nvidia-smi-start.txt"
srun python "$ENERGY_RUN/source/energy_study.py" "$MODEL" --output "$ENERGY_RUN" "$@"
nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv > "$ENERGY_RUN/nvidia-smi-end.txt"
