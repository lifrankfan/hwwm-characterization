#!/bin/bash
#SBATCH --job-name=dino-pusht-nsys
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH --time=08:00:00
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
module load nvhpc/26.5
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /projects/bikd/envs/vpal/dino_wm
export PYTHONNOUSERSITE=1
export TORCH_HOME=/projects/bikd/models/vpal/torch
export DATASET_DIR=/projects/bikd/data/vpal/dino_wm

RUN_ROOT="/projects/bikd/runs/vpal/dino-pusht-e2e/${SLURM_JOB_ID}"
mkdir -p "${RUN_ROOT}/nsys"
cd /u/vpal/hwwm-characterization

profile_point() {
    samples="$1"
    iterations="$2"
    label="samples_${samples}_iterations_${iterations}"
    point_dir="${RUN_ROOT}/nsys/${label}"
    mkdir -p "${point_dir}"
    nsys profile \
        --force-overwrite=true \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop \
        --trace=cuda,nvtx,osrt,cudnn,cublas \
        --sample=cpu \
        --cpuctxsw=process-tree \
        --stats=true \
        --output="${point_dir}/dino_pusht_${label}" \
        python -u profiling/dino_wm/pusht/profile_dino_pusht_planner.py \
            --repo /u/vpal/hwwm-characterization/dino_wm \
            --checkpoint /projects/bikd/models/vpal/dino_wm/outputs/pusht/checkpoints/model_latest.pth \
            --train-config /projects/bikd/models/vpal/dino_wm/outputs/pusht/hydra.yaml \
            --output "${point_dir}" \
            --mode stages \
            --samples "${samples}" \
            --iterations "${iterations}" \
            --horizon 5 \
            --topk 30 \
            --warmup 2 \
            --cuda-profiler-api
}

profile_point 100 5
profile_point 100 10
profile_point 300 30
profile_point 600 30
