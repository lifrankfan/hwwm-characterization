#!/bin/bash -l
#SBATCH --account=bikd-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --job-name=hsweep
#SBATCH --output=/projects/bikd/runs/vpal/hsweep/slurm/%x-%j.out
# Horizon sweep H=3/5/7 at N64 E8 I3, strict FP32 (TF32 off), on one GPU.
#  1) DINO-WM PushT and TD-MPC2 cheetah-run: architecture-lifan3 benchmarks/study.py,
#     same harness as the H200 grid (3 processes, warm-up to convergence, 30 clean calls each).
#  2) DINO-WM Reach-v3: Tyler's reach_comparison Worker via reach_horizon.py, 3 processes.
# Submit: sbatch --partition=gpuA40x4 horizon_sweep.sbatch   (or gpuA100x4)
set -uo pipefail
ARCH=/projects/bikd/vpal/energy/arch
REPO=/u/vpal/hwwm-characterization
HERE=/projects/bikd/runs/vpal/hsweep/src
PREP=$REPO/characterization_final_results/prepared-reach-final-v4
OUT=/projects/bikd/runs/vpal/hsweep/${SLURM_JOB_PARTITION}-${SLURM_JOB_ID}
mkdir -p "$OUT"; cp "$HERE"/* "$OUT/" 2>/dev/null
nvidia-smi --query-gpu=name,uuid,driver_version,clocks.max.sm,power.limit --format=csv | tee "$OUT/gpu.txt"
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"

# 1) arch study.py
export OMP_NUM_THREADS=8 HWWM_PROFILE_ROOT=$ARCH TORCH_HOME=$ARCH/.cache/torch
cd "$ARCH"
for MODEL in tdmpc2 dino; do
  [[ $MODEL == dino ]] && ENV=dino_wm || ENV=tdmpc2
  conda activate "$ARCH/.envs/$ENV"
  for H in 3 5 7; do
    echo "=== $MODEL H=$H $(date -u +%T)"
    python benchmarks/study.py "$MODEL" --case first_step --blocks 3 \
      --samples 64 --elites 8 --iterations 3 --horizon "$H" \
      --output "$OUT/$MODEL-n64-i3-h$H" || echo "FAILED $MODEL H=$H rc=$?"
  done
  conda deactivate
done

# 2) DINO-WM Reach-v3
cd "$REPO"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TZ=UTC TORCH_HOME=$REPO/data/torch
for B in 0 1 2; do
  echo "=== reach block $B $(date -u +%T)"
  "$REPO/.venv/reach/bin/python" "$HERE/reach_horizon.py" --repo "$REPO" --prepared "$PREP" \
     --output "$OUT/reach-dino/block-$B" --block "$B" || echo "FAILED reach block $B rc=$?"
done
echo "ALL_DONE $(date -u +%T)"
