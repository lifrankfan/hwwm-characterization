#!/bin/bash
#SBATCH --job-name=tdmpc2-wm-full-a100
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/projects/bikd/runs/vpal/wm-characterization/slurm/%x-%j.out

set -euo pipefail
SECONDS=0
on_exit() {
    status=$?
    echo "JOB_SCRIPT_WALL_SECONDS=${SECONDS}"
    echo "JOB_EXIT_STATUS=${status}"
    trap - EXIT
    exit "${status}"
}
trap on_exit EXIT
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /projects/bikd/envs/vpal/tdmpc2
export PYTHONNOUSERSITE=1
RUN_DIR="/projects/bikd/runs/vpal/wm-characterization/${SLURM_JOB_ID}/tdmpc2"
mkdir -p "${RUN_DIR}"
cd /u/vpal/hwwm-characterization
python -u profiling/tdmpc2/cheetah/characterize_tdmpc2_wm.py \
  --repo /u/vpal/hwwm-characterization/tdmpc2/tdmpc2 \
  --checkpoint /projects/bikd/models/vpal/tdmpc2/cheetah-run-1.pt \
  --config /u/vpal/hwwm-characterization/tdmpc2/tdmpc2/config.yaml \
  --output "${RUN_DIR}"
