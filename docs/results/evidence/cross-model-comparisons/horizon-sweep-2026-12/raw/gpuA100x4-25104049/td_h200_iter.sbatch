#!/bin/bash -l
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=hsweep-tdh200
#SBATCH --output=/projects/bikd/runs/vpal/hsweep/slurm/%x-%j.out
# TD-MPC2 cheetah-run N64 H5 I=1 (missing H200 point) and I=3 (anchor vs existing 11.27 ms),
# architecture-lifan3 benchmarks/study.py, 3 processes, strict FP32.
set -uo pipefail
ARCH=/projects/bikd/vpal/energy/arch
OUT=/projects/bikd/runs/vpal/hsweep/${SLURM_JOB_PARTITION}-${SLURM_JOB_ID}
mkdir -p "$OUT"; cp "$0" "$OUT/" 2>/dev/null
nvidia-smi --query-gpu=name,uuid,driver_version,clocks.max.sm,power.limit --format=csv | tee "$OUT/gpu.txt"
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ARCH/.envs/tdmpc2"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 MUJOCO_GL=egl HWWM_PROFILE_ROOT=$ARCH TORCH_HOME=$ARCH/.cache/torch
cd "$ARCH"
for I in 1 3; do
  echo "=== tdmpc2 I=$I $(date -u +%T)"
  python benchmarks/study.py tdmpc2 --case first_step --blocks 3 --samples 64 --elites 8 \
    --iterations "$I" --horizon 5 --output "$OUT/tdmpc2-n64-i$I-h5" || echo "FAILED I=$I rc=$?"
done
echo "ALL_DONE $(date -u +%T)"
