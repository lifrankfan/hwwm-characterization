#!/bin/bash
#SBATCH --job-name=dino-pusht-grid
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0-8%1
#SBATCH --output=/projects/bikd/runs/vpal/dino-pusht-e2e/slurm/%x-%A_%a.out

set -euo pipefail

SAMPLE_LEVELS=(100 100 100 300 300 300 600 600 600)
ITERATION_LEVELS=(5 10 30 5 10 30 5 10 30)
SAMPLES="${SAMPLE_LEVELS[${SLURM_ARRAY_TASK_ID}]}"
ITERATIONS="${ITERATION_LEVELS[${SLURM_ARRAY_TASK_ID}]}"
LABEL="samples_${SAMPLES}_iterations_${ITERATIONS}"
RUN_ROOT="/projects/bikd/runs/vpal/dino-pusht-e2e/${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_TASK_ID}_${LABEL}"
RUN_DIR="${RUN_ROOT}/clean_sweep"
POWER_PID=""
SECONDS=0

on_exit() {
    status=$?
    if [[ -n "${POWER_PID}" ]]; then
        kill "${POWER_PID}" 2>/dev/null || true
        wait "${POWER_PID}" 2>/dev/null || true
    fi
    echo "CONFIG=${LABEL}"
    echo "RUN_ROOT=${RUN_ROOT}"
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

mkdir -p "${RUN_DIR}"
cd /u/vpal/hwwm-characterization

git rev-parse HEAD > "${RUN_ROOT}/repo_commit.txt"
git -C dino_wm rev-parse HEAD > "${RUN_ROOT}/dino_wm_commit.txt"
cp docs/profiling/DINO_WM_END_TO_END_PROFILING_PLAN.md "${RUN_ROOT}/"
cp profiling/dino_wm/pusht/profile_dino_pusht_planner.py "${RUN_ROOT}/"
cp profiling/dino_wm/pusht/slurm/dino_pusht_sweep_array_a100.sbatch "${RUN_ROOT}/"

nvidia-smi -q > "${RUN_ROOT}/nvidia_smi_start.txt"
lscpu > "${RUN_ROOT}/lscpu.txt"
python --version > "${RUN_ROOT}/python_version.txt" 2>&1

nvidia-smi \
    --query-gpu=timestamp,index,uuid,name,pstate,temperature.gpu,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem \
    --format=csv,noheader,nounits \
    --loop-ms=100 > "${RUN_ROOT}/gpu_power.csv" &
POWER_PID=$!

date +%s%N > "${RUN_ROOT}/idle_before_start_ns.txt"
sleep 10
date +%s%N > "${RUN_ROOT}/idle_before_end_ns.txt"

python -u profiling/dino_wm/pusht/profile_dino_pusht_planner.py \
    --repo /u/vpal/hwwm-characterization/dino_wm \
    --checkpoint /projects/bikd/models/vpal/dino_wm/outputs/pusht/checkpoints/model_latest.pth \
    --train-config /projects/bikd/models/vpal/dino_wm/outputs/pusht/hydra.yaml \
    --output "${RUN_DIR}" \
    --mode sweep \
    --samples "${SAMPLES}" \
    --iterations "${ITERATIONS}" \
    --horizon 5 \
    --topk 30 \
    --warmup 2 \
    --repeats 30

date +%s%N > "${RUN_ROOT}/idle_after_start_ns.txt"
sleep 10
date +%s%N > "${RUN_ROOT}/idle_after_end_ns.txt"

kill "${POWER_PID}" 2>/dev/null || true
wait "${POWER_PID}" 2>/dev/null || true
POWER_PID=""
nvidia-smi -q > "${RUN_ROOT}/nvidia_smi_end.txt"
