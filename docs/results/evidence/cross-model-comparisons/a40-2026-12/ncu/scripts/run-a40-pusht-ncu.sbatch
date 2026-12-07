#!/bin/bash
#SBATCH --job-name=dino-pusht-a40-ncu
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=00:59:00
#SBATCH --output=/projects/bikd/runs/vpal/dino-pusht-e2e/slurm/%x-%j.out
#
# DINO-WM PushT, N=64 I=3 H=3 (top-k 30), one A40: nsys timeline + ncu counters of the
# same staged decision, then time-weighted stage roofline (Michael's TD-MPC2 method).
# Phase budgets (s): nsys 600, ncu 2100, analysis ~60, inside the 59-minute limit.
set -euo pipefail
SECONDS=0
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /projects/bikd/envs/vpal/dino_wm
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TORCH_HOME=/projects/bikd/models/vpal/torch
export DATASET_DIR=/projects/bikd/data/vpal/dino_wm

REPO=${REPO:-/u/vpal/hwwm-characterization}
HERE=${HERE:-$REPO/experiments/pusht_ncu}
N=${N:-64}; I=${I:-3}; H=${H:-3}; TOPK=${TOPK:-30}
HPC=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/profilers/13.2
NCU=${NCU:-$(command -v ncu || echo "$HPC/Nsight_Compute/ncu")}
NSYS=${NSYS:-$(command -v nsys || echo "$HPC/Nsight_Systems/target-linux-x64/nsys")}
OUT=/projects/bikd/runs/vpal/dino-pusht-e2e/${SLURM_JOB_ID}/ncu_n${N}_i${I}_h${H}
mkdir -p "$OUT"
cd "$REPO"

FULL=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,l1tex__t_bytes.sum,smsp__sass_inst_executed_op_local_ld.sum,smsp__sass_inst_executed_op_local_st.sum,lts__t_sector_hit_rate.pct,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__grid_size,launch__block_size,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
ROOF=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
case "${METRIC_SET:-full}" in full) METRICS=$FULL ;; roofline) METRICS=$ROOF ;; *) exit 2 ;; esac

APP=(python -u "$HERE/pusht_strict_fp32.py" profiling/dino_wm/pusht/profile_dino_pusht_planner.py
     --repo "$REPO/dino_wm"
     --checkpoint /projects/bikd/models/vpal/dino_wm/outputs/pusht/checkpoints/model_latest.pth
     --train-config /projects/bikd/models/vpal/dino_wm/outputs/pusht/hydra.yaml
     --mode stages --samples "$N" --iterations "$I" --horizon "$H" --topk "$TOPK"
     --warmup 2 --cuda-profiler-api)
{ echo "job=$SLURM_JOB_ID node=$(hostname) N=$N I=$I H=$H topk=$TOPK metrics=${METRIC_SET:-full}"
  "$NCU" --version; "$NSYS" --version; git -C "$REPO" rev-parse --abbrev-ref HEAD; git -C "$REPO" rev-parse HEAD
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv; } | tee "$OUT/capture-details.txt"

echo "== nsys $(date -u +%T)"
timeout 600s "$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true \
  --output="$OUT/native" "${APP[@]}" --output "$OUT/native-run"
"$NSYS" export --type sqlite --force-overwrite=true --output "$OUT/native.sqlite" "$OUT/native.nsys-rep"

echo "== ncu $(date -u +%T) (elapsed ${SECONDS}s)"
timeout "${NCU_TIMEOUT:-2100}s" "$NCU" --target-processes all --profile-from-start off --nvtx \
  --replay-mode kernel --cache-control all --clock-control none --metrics "$METRICS" \
  --force-overwrite --export "$OUT/counters" \
  "${APP[@]}" --output "$OUT/counter-run" || echo "ncu exited $? (partial report may still be usable)"
"$NCU" --import "$OUT/counters.ncu-rep" --page raw --csv --print-units base \
  --print-kernel-base mangled > "$OUT/ncu_raw.csv"

echo "== analysis $(date -u +%T) (elapsed ${SECONDS}s)"
python -I "$HERE/analyze_ncu.py" --ncu-csv "$OUT/ncu_raw.csv" --nsys-sqlite "$OUT/native.sqlite" \
  --iterations "$I" --output "$OUT/analysis" || echo "analysis failed; raw files kept"
echo "Saved $OUT  (total ${SECONDS}s)"
