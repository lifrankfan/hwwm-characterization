#!/usr/bin/env bash
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:59:00
#SBATCH --job-name=dino-a40-ncu
#SBATCH --output=characterization_final_results/dino-a40-ncu-%j.log
#
# DINO-WM Reach-v3 stage roofline counters on one A40 (Michael's TD-MPC2 method).
# Submit from the root of a checkout of the `tyler` branch that contains
# experiments/reach_ncu/:
#
#   sbatch experiments/reach_ncu/run-a40-ncu.sbatch                      # N64 I3 H3, whole decision
#   CFG=n300 (needs a longer, non-interactive allocation) experiments/reach_ncu/run-a40-ncu.sbatch   # N300 I10 H5, iteration 0
#
# Overridable: REACH_PYTHON, REACH_FINAL_PREPARED, TORCH_HOME, NCU, NSYS, METRIC_SET (full|roofline),
#              PROFILE_ITERS, NCU_TIMEOUT.
set -euo pipefail
root=${HWWM_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}
cd "$root"
export TZ=UTC OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
export TORCH_HOME=${TORCH_HOME:-$root/data/torch}

case "${CFG:-n64}" in
  n64)  N=64;  E=8;  I=3;  H=3; DEFAULT_PI=0 ;;   # matches nsys run-24795404 and the 15.5% / 83.9% bar
  n300) N=300; E=30; I=10; H=5; DEFAULT_PI=1 ;;   # matches the 9.8% / 89.9% bar; iteration 0 only
  *) echo "Unknown CFG=$CFG (use n64 or n300)" >&2; exit 2 ;;
esac
PI=${PROFILE_ITERS:-$DEFAULT_PI}
TAG=n${N}-i${I}-h${H}-pi${PI}

PY=${REACH_PYTHON:-$root/.venv/reach/bin/python}
PREP=${REACH_FINAL_PREPARED:-$root/characterization_final_results/prepared-reach-final-v1}
HPC=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/profilers/13.2
NCU=${NCU:-$(command -v ncu || echo "$HPC/Nsight_Compute/ncu")}
NSYS=${NSYS:-$(command -v nsys || echo "$HPC/Nsight_Systems/target-linux-x64/nsys")}
for exe in "$PY" "$NCU" "$NSYS"; do [[ -x $exe ]] || { echo "Missing executable: $exe" >&2; exit 2; }; done
[[ -f $PREP/manifest.json ]] || { echo "Missing prepared manifest: $PREP/manifest.json" >&2; exit 2; }

# Michael's counter set (tdmpc2-profiling-mjbove2 run_completion.py METRICS).
FULL=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,l1tex__t_bytes.sum,smsp__sass_inst_executed_op_local_ld.sum,smsp__sass_inst_executed_op_local_st.sum,lts__t_sector_hit_rate.pct,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__grid_size,launch__block_size,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
ROOF=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
case "${METRIC_SET:-full}" in full) METRICS=$FULL ;; roofline) METRICS=$ROOF ;; *) echo "METRIC_SET must be full|roofline" >&2; exit 2 ;; esac

out=$root/characterization_final_results/captures/dino_wm/reach_v3/a40/ncu-$TAG-${SLURM_JOB_ID}
mkdir -p "$out"
WORKER=(experiments/reach_ncu/ncu_worker.py --prepared "$PREP" --samples $N --elites $E --iterations $I
        --horizon $H --profile-iterations $PI)
{
  echo "job=$SLURM_JOB_ID node=$(hostname) tag=$TAG metric_set=${METRIC_SET:-full}"
  "$NCU" --version; "$NSYS" --version; git rev-parse HEAD || true
} | tee "$out/capture-details.txt"
nvidia-smi -q > "$out/nvidia-smi-start.txt"

# 0) Counter permission + metric availability (Tyler's earlier run died here on `--units`).
"$NCU" --query-metrics --chip ga102 > "$out/ncu-query-metrics.txt" 2>&1 || true
for m in ${METRICS//,/ }; do
  grep -q "^${m%%.*}" "$out/ncu-query-metrics.txt" || echo "WARNING: metric base not listed: $m" | tee -a "$out/capture-details.txt"
done

SECONDS=0
# Budget on the 59-min interactive limit: nsys <=600 s, ncu <=2400 s, setup/exports ~5 min.
# 1) Native timeline of the same decision (kernel durations + stage nesting).
echo "== nsys pass $(date -u +%T)"
timeout "${NSYS_TIMEOUT:-600}s" "$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true \
  --output="$out/native" "$PY" "${WORKER[@]}" --output "$out/native-run" --label native
"$NSYS" export --type sqlite --force-overwrite=true --output "$out/native.sqlite" "$out/native.nsys-rep"

# 2) Nsight Compute, every kernel inside the same profiler range, cold-cache kernel replay.
echo "== ncu pass $(date -u +%T)"
timeout "${NCU_TIMEOUT:-2400}s" "$NCU" --target-processes all --profile-from-start off --nvtx \
  --replay-mode kernel --cache-control all --clock-control none --metrics "$METRICS" \
  --force-overwrite --export "$out/counters" \
  "$PY" "${WORKER[@]}" --output "$out/counter-run" --label counters || echo "ncu exited $?"
"$NCU" --import "$out/counters.ncu-rep" --page raw --csv --print-units base \
  --print-kernel-base mangled > "$out/ncu_raw.csv"

# 3) Stage roofline (CPU only; can be re-run anywhere with the three files above).
echo "== analysis $(date -u +%T)"
"$PY" experiments/reach_ncu/analyze_ncu.py --ncu-csv "$out/ncu_raw.csv" --nsys-sqlite "$out/native.sqlite" \
  --iterations $I --profile-iterations $PI --output "$out/analysis" || echo "analysis failed; raw files kept"
nvidia-smi -q > "$out/nvidia-smi-end.txt"
echo "Saved $out"
