#!/bin/bash
# TD-MPC2 isolated stage-bundle energy at a chosen N/I/H (any GPU).
# Copy run_stage_energy_sweep.py and this file into profiling/tdmpc2/cheetah/reachv2/
# of a tdmpc2-profiling-cyz4 checkout, then submit FROM THE REPO ROOT:
#   RUN_ID=2026-11-18-cheetah-run sbatch --account=<acct> --partition=gpuA40x4 \
#     profiling/tdmpc2/cheetah/reachv2/stage_energy_sweep.sbatch n64-i3-h5 --samples 64 --iterations 3 --horizon 5 --elites 8
# setup_capture.sh defaults point at Claire's env and checkpoints; override PYTHON_BIN,
# TDMPC2_ROOT, CHECKPOINT and INPUT_BANK if you can't read /u/czhu3.
#SBATCH --job-name=td-stage-energy
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
set -eo pipefail
LABEL="${1:?Pass a label such as n64-i3-h5}"; shift
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/profiling/tdmpc2/cheetah/reachv2/setup_capture.sh"
set -u
validate_capture_paths run_stage_energy_sweep.py required
GPU_TAG="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ .*//' | tr 'A-Z' 'a-z')"
OUT="$RAW_ROOT/stage-energy-sweep/$GPU_TAG/$LABEL-$SLURM_JOB_ID"
mkdir -p "$(dirname "$OUT")"
nvidia-smi --query-gpu=name,uuid,clocks.sm,clocks.max.sm,power.limit,temperature.gpu --format=csv
"$PYTHON_BIN" "$HARNESS/run_stage_energy_sweep.py" --output "$OUT" --checkpoint "$CHECKPOINT" \
    --input-bank "$INPUT_BANK" --report-output "$REPORT_ROOT/stage-energy-sweep/$GPU_TAG/$LABEL" "$@"
