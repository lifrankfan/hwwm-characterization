#!/bin/bash
#SBATCH --job-name=dino-pusht-pilot
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/projects/bikd/runs/vpal/dino-pusht-e2e/slurm/%x-%j.out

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
export DATASET_DIR=/projects/bikd/data/vpal/dino_wm

RUN_DIR="/projects/bikd/runs/vpal/dino-pusht-e2e/${SLURM_JOB_ID}/pilot"
mkdir -p "${RUN_DIR}"
cd /u/vpal/hwwm-characterization

python -u profiling/dino_wm/pusht/profile_dino_pusht_planner.py \
    --repo /u/vpal/hwwm-characterization/dino_wm \
    --checkpoint /projects/bikd/models/vpal/dino_wm/outputs/pusht/checkpoints/model_latest.pth \
    --train-config /projects/bikd/models/vpal/dino_wm/outputs/pusht/hydra.yaml \
    --output "${RUN_DIR}" \
    --mode sweep \
    --samples 100 \
    --iterations 5 \
    --horizon 5 \
    --topk 30 \
    --warmup 1 \
    --repeats 2
