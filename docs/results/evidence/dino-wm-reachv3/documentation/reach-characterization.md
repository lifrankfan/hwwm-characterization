# Reach-v3 / DINO-WM characterization setup

This is the Reach-only implementation of `characerization_plan.md` (the supplied filename has that spelling). It does not train, run PushT/TD-MPC2, launch an exhaustive grid, or evaluate closed-loop quality. Existing run **22976895** and its raw files remain preserved. No GPU job was submitted during preparation.

## Resolved workload and boundaries

- Source: repository root plus `dino_wm`; modified source and asset hashes are frozen by `prepare`.
- Checkpoint: `outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth`; adjacent `model/hydra.yaml`.
- Real bank: six Reach-v3 validation episodes under `data/reach-v3-pilot-v1/val`. Timing fixes episode 0, first three history frames, two known actions and final goal frame. Other bank inputs are inventoried, not substituted between measurements.
- Native CEM baseline: one environment, 300 samples, 30 elites, 10 iterations, five **additional future controls**, full context of three frames. Supplied action length is 2+5=7; the native rollout executes 7−3+1=5 predictor calls/iteration, 50/decision. No warm start between calls.
- Input camera: `corner`; raw 224×224 RGB; configured transform 224 followed by the model's 196 resize, 14-pixel patches, 196 patches/frame. Loaded model metadata and trace shapes verify dimensions. Proprioception/action width is 4; visual embedding 384 and concatenated conditioning width 404.
- Native endpoint: CPU real observation/goal arrays → normalized CPU action sequence `[5,4]`, including sequence D2H. Input transforms, goal encoding and CEM are included. Simulator/rendering/loading/files are excluded.
- Deployment: dataset metadata says identity action scaling; first-action extraction/environment delivery are excluded. Output payload is analytically 80 bytes FP32, not measured transfer traffic. Do not add another D2H charge to native latency.
- Precision: FP32, CUDA matmul and cuDNN TF32 disabled. Frozen model, inference mode, no backward pass. No decoder.

## Prepared phases and time

Measured baseline from job 22976895: **51.8595 seconds/decision** on A100-SXM4-40GB. Estimates below include the actual proposed call counts. Large-candidate scaling is provisional.

| Phase | Work | Expected GPU time | Hard phase cap |
|---|---|---:|---:|
| Independent baseline | Three fresh Python processes; each 1 first, 2 warmup, 10 measured calls; different seed blocks | 34–37 min | 3 × 15 min |
| Candidate scaling | N=150 and 450; I=10, H=5, E=30; 13 calls each | 23–27 min | 25 min total; may truncate if estimate is low |
| Stages/equivalence | Two baseline audit calls; 13 clean calls; 10 paired instrumented calls | 22–26 min | 30 min |
| Shape census + short timeline | One framework shape pass and one separate Nsight capture, after 4 clean/warm calls | 6–10 min | 10 min |
| Bounded counter probe | N=300, I=1, H=5; only one matching GEMM launch replayed | 1–15 min | 15 min |
| Hardware calibration | Strict-FP32 GEMM at M=1,256,4096; streaming copy with 256 MiB buffer | 1–5 min | 5 min |

**Plan for about 1.5–2 additional GPU-hours; reserve up to 2 h 15 min for the initial job.** Phase caps sum to 2 h 10 min, with 5 minutes of outer-job margin. Scheduler queue time is additional and unknown. CPU analysis normally takes minutes after release. Previous job consumed 0.5 GPU-hours, so previous plus maximum initial new allocation is 2.75 GPU-hours.

Allow **up to one additional GPU-hour of reserve only after reviewing the first traces and billing balance**. Thus an expanded Reach-only investigation could take roughly 2.5–3 hours of new GPU time, bounded at 3.25 hours including reserve. It is not automatically scheduled. The generic template's 8-hour budget covers four tasks/two devices and should not be assigned wholesale to this single task.

The one-launch counter phase is a permission/metric probe and first kernel sample, **not ≥95% kernel-time coverage or a complete measured roofline**. Select additional kernels from the timeline in the reserve tranche, report achieved coverage and stop if permissions are unavailable. Calibration reports effective copy payload bandwidth; it does not pretend that analytic payload is measured DRAM traffic. Actual hardware-counter FLOPs/bytes, matching cache/replay policy, occurrence-weighted stage aggregation and roofline conclusions require review of the resulting capture. A complete counter-based characterization cannot be promised within a fixed time before tools/permissions and kernel coverage are known.

## Prepare and validate on CPU

```bash
export NCU=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/profilers/12.9/Nsight_Compute/ncu
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python scripts/reach-characterize.py plan
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python scripts/reach-characterize.py prepare \
  --output outputs/dino-wm/reach-v3/a100/prepared-v1
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python scripts/reach-characterize.py validate \
  --output outputs/dino-wm/reach-v3/a100/prepared-v1
.venv/reach/bin/python scripts/test-reach-characterize.py
.venv/reach/bin/python scripts/test-reach-sweep.py
```

Prepared output paths must be new. Preparation freezes real input/checkpoint/config/source hashes, versions, dataset metadata, revisions/diffs, resolved settings and a planned budget. The CPU check uses **N=2,E=2,I=2,H=2**, not a baseline performance run. It compares native versus instrumented final actions, per-iteration costs, elite indices, mean/std and terminal predicted latents; verifies actual module counts and exclusive interval sums. The stage GPU phase repeats these checks at the full baseline before accepting stage attribution. Clean calls never execute diagnostic copies.

Baseline clean results have three independent processes in a single allocation; report their medians/range/standard deviation separately. This does not establish cross-node variability. The ten-call blocks do not support a reliable p99 claim. Two warmups are saved so convergence can be assessed rather than assumed.

## Future launch: no automatic submission

Before launch, verify the actual site billing rules and remaining allocation using the site's supported account/balance tools. This preparation cannot establish the account's remaining semester balance; it is **unknown**, not assumed sufficient. `sacct` provides job usage, not a remaining monetary balance. The launch allowance below must be the smaller of physical time available and site balance converted using the verified charging rule. Record that evidence alongside the budget.

```bash
# Only after reviewing available budget and deciding to run:
export HWWM_ROOT="$PWD"
export REACH_PREPARED="$PWD/outputs/dino-wm/reach-v3/a100/prepared-v1"
export NCU=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/profilers/12.9/Nsight_Compute/ncu
export REACH_AVAILABLE_GPU_SECONDS=8100  # set from actual reviewed balance, not an assumed entitlement
sbatch --export=ALL scripts/reach-characterize-job.sh --allow-gpu
```

Requests one A100, four CPUs, 24G host memory, account `bikd-delta-gpu`, partition `gpuA100x4`, hard Slurm cap 02:15. Each phase also has a hard process timeout. Failed phases record status and preserve flushed results; there are no resubmissions. The launcher refuses missing opt-in, missing allocation, insufficient declared allowance, missing CPU validation or modified frozen assets. Defaults can be overridden only deliberately; use a new prepared manifest for source/config changes. One GPU is reserved throughout, including setup and exports.

Afterward reconcile actual usage (including failed phases and job overhead):

```bash
sacct -j JOB_ID --parsable2 --format=JobID,State,ElapsedRaw,AllocTRES
```

Save this alongside the per-phase `budget.csv`; multiply **outer job** elapsed by allocated GPU count for total physical GPU-hours. Do not add `.batch`/`.extern` elapsed again or treat phase elapsed as total site billing. Site charge amount/unit and remaining balance stay unfilled until verified.

## Instrumentation and outputs

Runs live under `outputs/dino-wm/reach-v3/a100/JOB_ID/`. Each phase has separate output. Clean wall/CUDA/CPU timing, epochs, memory peaks and seeds are flushed to `calls.jsonl`. Five-second model-resident idle windows before/after clean processes have explicit timestamps; 100 ms power telemetry supports per-decision integration and baseline subtraction. Missing coverage is reported unavailable.

Stage leaves map to the template's DINO groups, with call/iteration/predictor-step IDs. Initial action encoding is assigned to **Encode candidate histories**, later action embedding to **Predict candidate futures**. Uninstrumented rollout assembly remains an explicitly unresolved residual rather than falsely assigned to prediction. Inclusive parents stay separate; only exclusive intervals are summed. Report paired stage/clean overhead and never divide synchronized stage sums by clean latency.

The framework pass saves Chrome trace, operator shapes/counts and module input shapes/strides/dtypes; the separate Nsight capture uses NVTX ranges and cudaProfilerApi. It is one full baseline decision, not a whole-job trace. Trace CPU ranges are enqueue times, not exclusive GPU durations; use launch correlations to derive GPU shares. Nsight counters capture only one matching GEMM (`REACH_KERNEL_FILTER` can specify a trace-selected kernel); no full-application replay. Raw reports preserve metric names/units and replay metadata. Capture permissions remain to be tested on the allocated node.

Missing stage FLOPs, DRAM bytes, arithmetic intensity, bottleneck and counter coverage remain null. No CPU/system energy, deployment comparison, second GPU, precision sensitivity, quality Pareto or closed-loop success is claimed. Existing historical task-success trials remain separate.

## CPU analysis and figures

Matplotlib is installed in `.venv/reach` for analysis. Run after the GPU allocation finishes:

```bash
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python scripts/report-reach-characterization.py \
  outputs/dino-wm/reach-v3/a100/JOB_ID \
  --output outputs/dino-wm/reach-v3/a100/JOB_ID-report --figures
```

Produces raw-call CSV, summary CSV, stage intervals/summary CSV, paired instrumentation-overhead CSV, block uncertainty JSON, clean-latency and separate stage PNG/PDF figures, and presentation notes. No graphs are invented for unavailable roofline/device/quality evidence. Raw Nsight reports require trace-based review to choose the next kernels and compute coverage; operator census percentages are not substituted for GPU-kernel attribution.

The same reporter supports the previous run's `results.jsonl`, clearly labeled historical single-run evidence. Original files are never rewritten.
