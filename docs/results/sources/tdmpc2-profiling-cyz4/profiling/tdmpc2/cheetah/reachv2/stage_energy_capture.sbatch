#!/bin/bash
#SBATCH --job-name=cheetah-stage_energy
#SBATCH --account=bche-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:12:00
set -eo pipefail
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/profiling/tdmpc2/cheetah/reachv2/setup_capture.sh"
set -u
validate_capture_paths run_stage_energy.py required
"$PYTHON_BIN" "$HARNESS/run_stage_energy.py" --output "$1" --checkpoint "$CHECKPOINT" --input-bank "$INPUT_BANK" --report-output "$REPORT_ROOT/stage-energy"
