#!/bin/bash
#SBATCH --job-name=cheetah-capture
#SBATCH --account=bche-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
set -eo pipefail
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/profiling/tdmpc2/cheetah/reachv2/setup_capture.sh"
set -u
validate_capture_paths run_study.py required
mkdir -p "$1"
nvidia-smi -q > "$1/nvidia-smi-start.txt"
lscpu > "$1/lscpu.txt"
"$PYTHON_BIN" "$HARNESS/run_study.py" --output "$1" --checkpoint "$CHECKPOINT" --input-bank "$INPUT_BANK"
