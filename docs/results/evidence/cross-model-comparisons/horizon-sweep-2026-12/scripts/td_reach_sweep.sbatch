#!/bin/bash -l
#SBATCH --account=bikd-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --job-name=hsweep-tdreach
#SBATCH --output=/projects/bikd/runs/vpal/hsweep/slurm/%x-%j.out
# TD-MPC2 Reach-v2 (official mw-reach-1.pt, sha256 e8e638d1...) H=3/5/7 at N64 E8 I3,
# strict FP32, architecture-lifan3 benchmarks/study.py (3 processes, 30 clean calls each).
set -uo pipefail
ARCH=/projects/bikd/vpal/energy/arch
HERE=/projects/bikd/runs/vpal/hsweep/src
CKPT=/projects/bikd/models/vpal/tdmpc2/mw-reach-1.pt
OUT=/projects/bikd/runs/vpal/hsweep/${SLURM_JOB_PARTITION}-${SLURM_JOB_ID}
mkdir -p "$OUT"; cp -r "$HERE"/* "$OUT/" 2>/dev/null
echo "e8e638d163d67da3d7d28d23efff56d797a0d73a9f7cdb7940493c0db50b9ab7  $CKPT" | sha256sum -c - || exit 2
nvidia-smi --query-gpu=name,uuid,driver_version,clocks.max.sm,power.limit --format=csv | tee "$OUT/gpu.txt"
/u/vpal/hwwm-characterization/.venv/reach/bin/python "$HERE/make_reach_obs.py" "$OUT/reach_obs.npy" | tee "$OUT/reach_obs.txt"
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ARCH/.envs/tdmpc2"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 MUJOCO_GL=egl HWWM_PROFILE_ROOT=$ARCH TORCH_HOME=$ARCH/.cache/torch
export PYTHONPATH=$HERE/fixed_obs_hook HSWEEP_FIXED_OBS=$OUT/reach_obs.npy
cd "$ARCH"
for H in 3 5 7; do
  echo "=== tdmpc2 mw-reach H=$H $(date -u +%T)"
  python benchmarks/study.py tdmpc2 --task mw-reach --checkpoint "$CKPT" --case first_step --blocks 3 \
    --samples 64 --elites 8 --iterations 3 --horizon "$H" --output "$OUT/tdmpc2-reach-n64-i3-h$H" \
    || echo "FAILED H=$H rc=$?"
done
echo "ALL_DONE $(date -u +%T)"
