#!/bin/bash -l
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --job-name=inference-profile
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
# Slurm runs a spool copy, so BASH_SOURCE no longer identifies this checkout.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  ROOT="${HWWM_PROFILE_ROOT:?Submit with bash benchmarks/profile.sbatch}"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
fi
MODEL="${1:?Pass dino or tdmpc2}"
shift
case "$MODEL" in
  dino) ENV_DIR=dino_wm ;;
  tdmpc2) ENV_DIR=tdmpc2 ;;
  *) echo "Expected dino or tdmpc2" >&2; exit 2 ;;
esac
# Execute with bash to submit safely; Slurm executes this same file as the job.
ROOT_KEY="$(printf '%s' "$ROOT" | sha256sum)"
JOB_NAME="hwwm-$MODEL-${ROOT_KEY:0:12}"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  : "${SLURM_ACCOUNT:?Set SLURM_ACCOUNT to your allocation account}"
  mkdir -p "$ROOT/logs" "$ROOT/.cache/slurm"
  exec 9>"$ROOT/.cache/slurm/$USER-$MODEL.submit.lock"
  if ! flock -n 9; then
    echo "Submission already in progress for $MODEL; no new job submitted."
    exit 0
  fi
  # Fail closed if Slurm cannot report active jobs.
  ACTIVE="$(squeue --user="$USER" --name="$JOB_NAME" --noheader --format='%i %T')"
  if [[ -n "$ACTIVE" ]]; then
    echo "$MODEL already queued/running; no new job submitted:"
    printf '%s\n' "$ACTIVE"
    exit 0
  fi
  sbatch --account="$SLURM_ACCOUNT" \
    --partition="${SLURM_PARTITION:-gpuA100x4}" \
    --job-name="$JOB_NAME" --chdir="$ROOT" \
    --export="ALL,HWWM_PROFILE_BATCH=$JOB_NAME,HWWM_PROFILE_ROOT=$ROOT" \
    "$ROOT/benchmarks/profile.sbatch" "$MODEL" "$@"
  exit 0
fi
if [[ "${SLURM_JOB_NAME:-}" != "$JOB_NAME" ]]; then
  echo "Use bash benchmarks/profile.sbatch from outside an allocation." >&2
  echo "Inside an allocation, run profile_inference.py directly (see SETUP.md)." >&2
  exit 2
fi
mkdir -p "$ROOT/.cache/slurm"
exec 8>"$ROOT/.cache/slurm/$USER-$MODEL.run.lock"
if ! flock -n 8; then
  echo "$MODEL is already running in this checkout; exiting." >&2
  exit 2
fi
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ROOT/.envs/$ENV_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
export TORCH_HOME="$ROOT/.cache/torch"
export MUJOCO_GL=egl
cd "$ROOT"
nvidia-smi
srun python benchmarks/profile_inference.py "$MODEL" \
  --output "results/$MODEL-$SLURM_JOB_ID.json" "$@"
