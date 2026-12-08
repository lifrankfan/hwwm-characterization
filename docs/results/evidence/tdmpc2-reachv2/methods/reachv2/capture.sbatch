#!/bin/bash
#SBATCH --job-name=reachv2-profile
#SBATCH --account=bikd-delta-gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
set -euo pipefail
STUDY_REPO=${SLURM_SUBMIT_DIR}
export TDMPC2_ROOT="$STUDY_REPO/tdmpc2"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
mkdir -p "$1"
nvidia-smi -q > "$1/nvidia-smi-start.txt"
lscpu > "$1/lscpu.txt"
/u/mbove/miniconda3/envs/tdmpc2/bin/python "$STUDY_REPO/profiling/tdmpc2/reachv2/run_study.py" --output "$1" --checkpoint /u/mbove/CS598_HSA/tdmpc2/checkpoints/mw-reach-1.pt --input-bank /u/mbove/CS598_HSA/tdmpc2/benchmark_results/tdmpc2_characterization/inputs/reach.pt
nvidia-smi -q > "$1/nvidia-smi-end.txt"
