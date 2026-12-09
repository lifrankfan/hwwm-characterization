#!/bin/bash
#SBATCH --job-name=tdmpc2-profile
#SBATCH --account=bche-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-profile-%j.out
#SBATCH --error=logs/slurm-profile-%j.err

set -e

for argument in "$@"; do
    if [[ "$argument" == --roofline || "$argument" == --roofline=* ]]; then
        echo 'Use benchmarks/roofline.sbatch for hardware-counter roofline profiling.' >&2
        exit 2
    fi
done

# Slurm copies this script to a spool directory. Pass the repository explicitly
# during submission rather than deriving it from that copied script's location.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    mkdir -p "$repo_dir/logs"
    submit_options=(--export="ALL,TDMPC2_PROFILE_ROOT=$repo_dir"
                    --output="$repo_dir/logs/slurm-profile-%j.out"
                    --error="$repo_dir/logs/slurm-profile-%j.err")
    if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
        submit_options+=(--account="$SLURM_ACCOUNT")
    fi
    exec sbatch "${submit_options[@]}" "${BASH_SOURCE[0]}" "$@"
fi

repo_dir="${TDMPC2_PROFILE_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ ! -f "$repo_dir/benchmarks/profile_inference.py" ]]; then
    echo 'Cannot find profiler. Submit using bash benchmarks/profile.sbatch, or run sbatch from the TD-MPC2 repository root.' >&2
    exit 1
fi
cd -- "$repo_dir"

# Match eval_cheetah.slurm's shell options: site Conda hooks require nounset off.
module load pytorch-conda
conda activate tdmpc2

export MUJOCO_GL="${MUJOCO_GL:-egl}"
echo "Profiling on $(hostname), Slurm job $SLURM_JOB_ID"
nvidia-smi
"${PYTHON:-python}" -c 'import torch; name = torch.cuda.get_device_name(0); print("Selected GPU:", name); assert "A100" in name, f"A100 required, got {name}"'
exec "${PYTHON:-python}" "$repo_dir/benchmarks/profile_inference.py" --execution eager "$@"
