#!/bin/bash
#SBATCH --job-name=reach-stage-energy
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:12:00
set -eo pipefail
source /u/mbove/setup_tdmpc2.sh
set -u
export TDMPC2_ROOT=/u/mbove/CS598_HSA/tdmpc2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
/u/mbove/miniconda3/envs/tdmpc2/bin/python "$SLURM_SUBMIT_DIR/profiling/tdmpc2/reachv2/run_stage_energy.py" --output "$1"
nvidia-smi -q > "$1/nvidia-smi-end.txt"
