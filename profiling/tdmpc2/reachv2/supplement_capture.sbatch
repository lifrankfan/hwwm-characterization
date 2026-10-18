#!/bin/bash
#SBATCH --job-name=reachv2-audit
#SBATCH --account=bikd-delta-gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
set -eo pipefail
source /u/mbove/setup_tdmpc2.sh
set -u
STUDY_REPO=${SLURM_SUBMIT_DIR}
export TDMPC2_ROOT="$STUDY_REPO/tdmpc2"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
PYTHON_BIN=${PYTHON_BIN:-/u/mbove/miniconda3/envs/tdmpc2/bin/python}
CHECKPOINT=${CHECKPOINT:-/u/mbove/CS598_HSA/tdmpc2/checkpoints/mw-reach-1.pt}
INPUT_BANK=${INPUT_BANK:-/u/mbove/CS598_HSA/tdmpc2/benchmark_results/tdmpc2_characterization/inputs/reach.pt}
"$PYTHON_BIN" "$STUDY_REPO/profiling/tdmpc2/reachv2/run_completion_supplement.py" --output "$1" --checkpoint "$CHECKPOINT" --input-bank "$INPUT_BANK"
nvidia-smi -q > "$1/nvidia-smi-end.txt"
