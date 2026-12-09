# DINO-WM Reach-v3 A40 stage roofline (Nsight Compute)

Goal: put hardware-counter evidence behind the two DINO-WM Reach-v3 A40 bars on the poster,
with the same method as Michael's TD-MPC2 bars (scalar FP32 FLOPs / DRAM bytes, cold-cache
kernel replay, A40 roofs 22.21 TFLOP/s and 561.7 GB/s, ridge 39.54 FLOP/B, time-weighted per stage).

## Parameters

| Run | N | E | I | H | Profiled range | Why |
|---|---|---|---|---|---|---|
| **Primary** `CFG=n64` | 64 | 8 | 3 | 3 | whole decision, every kernel | Same config as nsys run-24795404 and the 15.5% / 83.9% bar (3.02 s), so counters line up with the stage times. Small enough to replay every kernel, so no sampling and 100% coverage. |
| Optional `CFG=n300` | 300 | 30 | 10 | 5 | goal encode + CEM iteration 0 (all 5 predictor steps) | Second bar (9.8% / 89.9%, 76 s). The 10 CEM iterations run the same kernels on the same shapes, so iteration 0 is weighted ×10. The n64 run checks this assumption (see `iteration_consistency.csv`). |

## Files

- `ncu_worker.py`: one native CEM decision (Tyler's `reach_comparison` Worker, FP32, TF32 off) with
  stage NVTX ranges, bracketed by `cudaProfilerStart/Stop`. It checks that the plan matches an unprofiled reference exactly.
- `run-a40-ncu.sbatch`: nsys pass (native kernel durations and stage nesting), then an ncu pass with Michael's 18 metrics over
  the same range, then the analysis.
- `analyze_ncu.py`: joins ncu and nsys kernels by ordinal, classifies each kernel against the ridge, and
  writes `group_roofline.csv` (Encode / Rollout-prediction / Other), `stage_roofline.csv`,
  `iteration_consistency.csv`, `kernels.csv`, and `summary.json`. Stdlib only, CPU only.

## Steps on Delta

```bash
# in a checkout of the tyler branch that has the Reach assets (.venv/reach, data/torch,
# characterization_final_results/prepared-reach-final-v1). Tyler's is /u/tandreas/hwwm-characterization.
mkdir -p experiments/reach_ncu && cp /path/to/{ncu_worker.py,analyze_ncu.py,run-a40-ncu.sbatch} experiments/reach_ncu/
sbatch experiments/reach_ncu/run-a40-ncu.sbatch                          # primary
CFG=n300 sbatch --time=03:00:00 experiments/reach_ncu/run-a40-ncu.sbatch # optional
squeue -u $USER; tail -f characterization_final_results/dino-a40-ncu-<JOB>.log
```

Results land in `characterization_final_results/captures/dino_wm/reach_v3/a40/ncu-<tag>-<JOB>/analysis/`.
If you run from your own checkout, point at Tyler's assets:
`REACH_PYTHON=/u/tandreas/hwwm-characterization/.venv/reach/bin/python TORCH_HOME=/u/tandreas/hwwm-characterization/data/torch REACH_FINAL_PREPARED=/u/tandreas/hwwm-characterization/characterization_final_results/prepared-reach-final-v1`
(you need read access to those paths, because the manifest's checkpoint and data paths are absolute paths under /u/tandreas).

If the ncu pass runs out of time, re-submit with `METRIC_SET=roofline` (6 metrics, fewer replay passes), or
`PROFILE_ITERS=1` for n64.

## Caveats

FLOPs count FADD/FMUL/FFMA only: the softmax exp (MUFU), integer ops, and tensor-core ops are not counted. DRAM bytes come from
cold-cache replay. The label shows which side of the ridge a stage sits on. It does not show that the stage saturates that roof. A stage is labelled
compute-side or memory-side when that side has at least 75% of its kernel time, and mixed otherwise (`--mixed-threshold`).
