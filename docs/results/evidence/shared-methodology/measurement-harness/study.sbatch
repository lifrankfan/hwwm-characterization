#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
else
    ROOT="${HWWM_PROFILE_ROOT:?Submit with bash benchmarks/study.sbatch}"
fi
MODEL="${1:?Pass dino or tdmpc2}"
shift
case "$MODEL" in
    dino) ENV_DIR=dino_wm ;;
    tdmpc2) ENV_DIR=tdmpc2 ;;
    *) echo 'Expected dino or tdmpc2' >&2; exit 2 ;;
esac
ROOT_KEY="$(printf '%s' "$ROOT" | sha256sum)"
PARTITION="${SLURM_JOB_PARTITION:-${SLURM_PARTITION:-gpuA40x4}}"
RUN_KEY="$(printf '%s\0' "$MODEL" "$PARTITION" "$@" | sha256sum)"
JOB_NAME="study-$MODEL-${ROOT_KEY:0:8}-${RUN_KEY:0:8}"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    : "${SLURM_ACCOUNT:?Set SLURM_ACCOUNT to your allocation account}"
    mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/.cache/slurm"
    exec 9>"$ROOT/.cache/slurm/$USER-$MODEL-${RUN_KEY:0:8}.study-submit.lock"
    if ! flock -n 9; then
        echo 'Study submission already in progress; no duplicate submitted.'
        exit 0
    fi
    ACTIVE="$(squeue --user="$USER" --name="$JOB_NAME" --noheader --format='%i %T')"
    if [[ -n "$ACTIVE" ]]; then
        printf 'Study already queued/running: %s\n' "$ACTIVE"
        exit 0
    fi
    RUN_DIR="$(mktemp -d "$ROOT/results/study-$MODEL-XXXXXXXX")"
    mkdir "$RUN_DIR/source"
    cp "$ROOT/benchmarks/study.py" "$ROOT/benchmarks/profile_inference.py" "$RUN_DIR/source/"
    cp "$ROOT/benchmarks/study.sbatch" "$RUN_DIR/source/"
    sbatch --account="$SLURM_ACCOUNT" --partition="$PARTITION" \
        --time="${HWWM_STUDY_TIME_LIMIT:-00:45:00}" \
        --job-name="$JOB_NAME" --chdir="$ROOT" \
        --export="ALL,HWWM_PROFILE_ROOT=$ROOT,HWWM_STUDY_RUN=$RUN_DIR" \
        "$RUN_DIR/source/study.sbatch" "$MODEL" "$@"
    printf 'Study directory: %s\n' "$RUN_DIR"
    exit 0
fi
[[ "${SLURM_JOB_NAME:-}" == "$JOB_NAME" ]] || { echo 'Use the bash submission wrapper.' >&2; exit 2; }
exec 8>"$ROOT/.cache/slurm/$USER-$MODEL-${RUN_KEY:0:8}.study-run.lock"
flock -n 8 || { echo 'Another study is running for this model.' >&2; exit 2; }
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ROOT/.envs/$ENV_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
export TORCH_HOME="$ROOT/.cache/torch"
export MUJOCO_GL=egl
export TORCHINDUCTOR_CACHE_DIR="$HWWM_STUDY_RUN/compiler-cache"
cd "$ROOT"
nvidia-smi
srun python "$HWWM_STUDY_RUN/source/study.py" "$MODEL" --output "$HWWM_STUDY_RUN" "$@"
