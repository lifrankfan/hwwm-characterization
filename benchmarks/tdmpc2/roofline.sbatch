#!/bin/bash
#SBATCH --job-name=tdmpc2-roofline
#SBATCH --account=bche-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --exclusive
#SBATCH --constraint=perf,nvperf
#SBATCH --output=logs/slurm-roofline-%j.out
#SBATCH --error=logs/slurm-roofline-%j.err

set -e

# Slurm copies this script to a spool directory. Pass the repository explicitly
# during submission rather than deriving it from that copied script's location.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    mkdir -p "$repo_dir/logs"
    submit_options=(--export="ALL,TDMPC2_PROFILE_ROOT=$repo_dir"
                    --output="$repo_dir/logs/slurm-roofline-%j.out"
                    --error="$repo_dir/logs/slurm-roofline-%j.err")
    if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
        submit_options+=(--account="$SLURM_ACCOUNT")
    fi
    exec sbatch "${submit_options[@]}" "${BASH_SOURCE[0]}" "$@"
fi

repo_dir="${TDMPC2_PROFILE_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ ! -f "$repo_dir/benchmarks/profile_inference.py" ]]; then
    echo 'Cannot find profiler. Submit using bash benchmarks/roofline.sbatch, or run sbatch from the TD-MPC2 repository root.' >&2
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
# Delta requires DCGM counter sampling to be paused during Nsight collection.
# Keep the shell alive so cleanup runs on success, failure, and termination.
command -v dcgmi >/dev/null || { echo 'dcgmi is required for Delta counter profiling.' >&2; exit 1; }
dcgmi profile --pause
resume_dcgm() {
    status=$?
    trap - EXIT
    if ! dcgmi profile --resume; then
        echo 'Failed to resume DCGM profiling.' >&2
        if [[ "$status" -eq 0 ]]; then status=1; fi
    fi
    exit "$status"
}
trap resume_dcgm EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Minimal default: one workload, all seven stages. Explicit sweep values override it.
"${PYTHON:-python}" "$repo_dir/benchmarks/profile_inference.py" \
    --execution eager --roofline --roofline-values 512 "$@"
