#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
else
    ROOT="${HWWM_PROFILE_ROOT:?Use the bash launcher}"
fi
PARTITION="${SLURM_JOB_PARTITION:-${SLURM_PARTITION:-gpuH200x8-interactive}}"
KEY="$(printf '%s\0' "$ROOT" "$PARTITION" host-stability-v1 | sha256sum)"
NAME="host-stability-${KEY:0:10}"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    : "${SLURM_ACCOUNT:?Set allocation account}"
    mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/.cache/slurm"
    exec 9>"$ROOT/.cache/slurm/$USER-host-stability.lock"
    flock -n 9 || exit 0
    ACTIVE="$(squeue --user="$USER" --name="$NAME" --noheader --format='%i %T')"
    if [[ -n "$ACTIVE" ]]; then printf 'Study already active: %s\n' "$ACTIVE"; exit 0; fi
    RUN="$(mktemp -d "$ROOT/results/host-stability-XXXXXXXX")"
    mkdir "$RUN/source"
    cp "$ROOT/benchmarks/host_stability.py" "$ROOT/benchmarks/host_stability.sbatch" \
       "$ROOT/benchmarks/study.py" "$ROOT/benchmarks/profile_inference.py" "$RUN/source/"
    cp "$ROOT/docs/host-stability-protocol.md" "$RUN/source/"
    sbatch --account="$SLURM_ACCOUNT" --partition="$PARTITION" --job-name="$NAME" \
        --chdir="$ROOT" --export="ALL,HWWM_PROFILE_ROOT=$ROOT,HWWM_HOST_RUN=$RUN" \
        "$RUN/source/host_stability.sbatch"
    printf 'Host study directory: %s\n' "$RUN"
    exit 0
fi
[[ "${SLURM_JOB_NAME:-}" == "$NAME" ]] || exit 2
exec 8>"$ROOT/.cache/slurm/$USER-host-stability-run.lock"
flock -n 8 || exit 2
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ROOT/.envs/tdmpc2"
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl
export TORCH_HOME="$ROOT/.cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$HWWM_HOST_RUN/compiler-cache"
cd "$ROOT"
nvidia-smi
srun python "$HWWM_HOST_RUN/source/host_stability.py" run "$HWWM_HOST_RUN"
