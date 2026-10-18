#!/bin/bash
#SBATCH --job-name=dino-wm-full-a100
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=00:20:00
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
conda activate /projects/bikd/envs/vpal/dino_wm
export PYTHONNOUSERSITE=1
export TORCH_HOME=/projects/bikd/models/vpal/torch
RUN_DIR="/projects/bikd/runs/vpal/wm-characterization/${SLURM_JOB_ID}/dino_wm"
mkdir -p "${RUN_DIR}"
cd /u/vpal/hwwm-characterization
python -u profiling/dino_wm/pusht/characterize_dino_wm.py \
  --repo /u/vpal/hwwm-characterization/dino_wm \
  --checkpoint /projects/bikd/models/vpal/dino_wm/outputs/pusht/checkpoints/model_latest.pth \
  --train-config /projects/bikd/models/vpal/dino_wm/outputs/pusht/hydra.yaml \
  --output "${RUN_DIR}"
