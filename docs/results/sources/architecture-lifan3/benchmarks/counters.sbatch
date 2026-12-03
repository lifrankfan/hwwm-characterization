#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --constraint=perf,nvperf
#SBATCH --exclusive
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
else
    ROOT="${HWWM_PROFILE_ROOT:?Use the bash wrapper}"
fi
MODEL="${1:?Pass model}"
STAGE="${2:?Pass stage}"
shift 2
case "$MODEL:$STAGE" in
    dino:predict|dino:encode_obs) ENV_DIR=dino_wm ;;
    tdmpc2:next|tdmpc2:reward|tdmpc2:Q) ENV_DIR=tdmpc2 ;;
    *) echo 'Unsupported model/stage' >&2; exit 2 ;;
esac
PARTITION="${SLURM_JOB_PARTITION:-${SLURM_PARTITION:-gpuA40x4}}"
KEY="$(printf '%s\0' "$ROOT" "$MODEL" "$STAGE" "$PARTITION" "$@" | sha256sum)"
NAME="counter-$MODEL-${KEY:0:10}"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    : "${SLURM_ACCOUNT:?Set allocation account}"
    mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/.cache/slurm"
    exec 9>"$ROOT/.cache/slurm/$USER-${KEY:0:10}.counter.lock"
    flock -n 9 || exit 0
    ACTIVE="$(squeue --user="$USER" --name="$NAME" --noheader --format='%i %T')"
    if [[ -n "$ACTIVE" ]]; then printf 'Counter job already active: %s\n' "$ACTIVE"; exit 0; fi
    RUN="$(mktemp -d "$ROOT/results/counter-$MODEL-$STAGE-XXXXXXXX")"
    mkdir "$RUN/source"
    cp "$ROOT/benchmarks/gpu_probe.py" "$ROOT/benchmarks/study.py" "$ROOT/benchmarks/profile_inference.py" "$ROOT/benchmarks/counters.sbatch" "$RUN/source/"
    sbatch --account="$SLURM_ACCOUNT" --partition="$PARTITION" --job-name="$NAME" \
        --chdir="$ROOT" --export="ALL,HWWM_PROFILE_ROOT=$ROOT,HWWM_COUNTER_RUN=$RUN" \
        "$RUN/source/counters.sbatch" "$MODEL" "$STAGE" "$@"
    printf 'Counter directory: %s\n' "$RUN"
    exit 0
fi
[[ "${SLURM_JOB_NAME:-}" == "$NAME" ]] || exit 2
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ROOT/.envs/$ENV_DIR"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 MUJOCO_GL=egl
export TORCH_HOME="$ROOT/.cache/torch"
NCU=/opt/nvidia/nsight-compute/2025.2.1/ncu
"$NCU" --version
if command -v dcgmi >/dev/null; then
    dcgmi profile --pause
    trap 'dcgmi profile --resume' EXIT
else
    echo 'dcgmi is unavailable; monitoring pause could not be applied.'
fi
cd "$ROOT"
METRICS="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__warps_active.avg.pct_of_peak_sustained_active,lts__t_sector_hit_rate.pct"
srun "$NCU" --profile-from-start off --target-processes all --launch-count 128 \
    --metrics "$METRICS" --cache-control all --clock-control none \
    --export "$HWWM_COUNTER_RUN/counters" \
    python "$HWWM_COUNTER_RUN/source/gpu_probe.py" "$MODEL" --stage "$STAGE" --output "$HWWM_COUNTER_RUN/fixture.json" "$@"
"$NCU" --import "$HWWM_COUNTER_RUN/counters.ncu-rep" --csv --page raw --print-units base > "$HWWM_COUNTER_RUN/counters.csv"
