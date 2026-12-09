# DINO-WM PushT: measurement inventory and agent handoff

## 1. Scope and evidence status

Reviewed source: `DINO_WM_PushT_Results_corrected_final.pptx.pdf`, an 18-slide PDF export of **DINO-WM PushT performance characterization**, Varun Pal, CS 598 HSAI, October 2026. Slide numbers below are PDF page numbers (title = slide 1).

This handoff transcribes the slide text, tables, and chart labels. It is not a reanalysis of raw logs or source code. Repository paths and job identifiers below are capture metadata printed in the deck; those files were not supplied or inspected. Only one deck was attached.

**Critical distinction:** the deck contains a completed eight-configuration planner sweep, a separate historical batch-1 microbenchmark, and several explicitly pending profiling experiments. Do not combine these into one measured stage breakdown.

| Evidence group | Status at the deck's freeze time | Relevant slides |
|---|---|---|
| Clean planner latency, cold calls, job duration | 8 of 9 configurations complete | 4–6, 16–17 |
| GPU allocation/reservation and CPU RSS | Reported for those 8 configurations | 9, 13, 16 |
| GPU power, total energy, above-idle energy | Reported for those 8 configurations | 12–13, 16–17 |
| CPU process time / wall time | Reported as a range | 9 |
| Batch-1 module timings and measured world-model pass | Separate historical experiment | 8 |
| Planner stage timing and stage energy | Pending | 7, 12 |
| CPU/GPU timeline, copies, kernel ranking | Pending Nsight Systems | 9–10, 18 |
| Roofline, occupancy, bandwidth, cache, tensor utilization, stalls | Pending Nsight Compute | 11 |
| Planning quality, success rate, simulator runtime, CPU energy | Not measured | 2, 13, 18 |

Freeze timestamp: `2026-10-17T15:07:27` (timezone not specified). The `600×30` configuration was **PENDING**, not a measured failure or out-of-memory result. Status here refers to that snapshot, not a live job check.

## 2. What one measured decision means

The timed boundary is one `planner.plan()` call: simulator-shaped current-observation and goal arrays enter, and a selected **five-action chunk** exits. Simulator execution and file I/O are excluded. “End-to-end” here means planner-call end-to-end, not a closed-loop robot or complete PushT task. Energy per decision is energy per returned chunk, not per individual action. [Slides 1–3, 17]

Execution path described in the deck:

1. Preprocess current observation and goal: 224×224 RGB plus proprioception.
2. Encode the goal once per call with frozen DINOv2 ViT-S/14.
3. Repeat the cross-entropy-method (CEM) loop `I` times:
   - Sample `N` Gaussian candidate action sequences of shape `N × 5 × 10`.
   - Roll out the world model: re-encode `N` copies of the current observation with DINO each iteration and predict five steps.
   - Evaluate goal-latent distance and use `argsort` to select the top 30 candidates.
   - Update elite mean `μ` and standard deviation `σ`; the diagram identifies a host `.item()` synchronization.
4. Select the action chunk from `μ`, shape `1 × 5 × 10`.

The source-path observation about repeated DINO encoding is a code-derived explanation in the deck, not a measured stage-time attribution. CPU/GPU placement and transfer sizes are deliberately left unresolved pending traces. The semantic meaning of the final dimension of size 10 is not specified in these slides.

## 3. Experimental setup and reproducibility

| Item | Reported setting |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB; 108 SMs; 40,441 MiB; 400 W power limit |
| GPU driver | 595.71.05 |
| CPU allocation | 8 cores of AMD EPYC 7763 64-Core Processor |
| Host-memory allocation | 96 GB |
| Software | PyTorch 2.3.0+cu121; CUDA runtime 12.1; Python 3.9.19 |
| Attention software | xFormers unavailable |
| Model | DINO-WM PushT; 52.3 million parameters; official DINOv2 ViT-S/14 encoder; 224×224 input |
| Checkpoint | `model_latest.pth`, epoch 2; printed SHA-256 prefix `e909f0cec958fc0b…` (not the complete hash) |
| Code revisions | `hwwm-characterization`: `2264f11`; `dino_wm`: `0a9492f` |
| Main-sweep precision | FP32 tensors, released/default model path; **TF32 backend state not recorded** |
| Inputs | Deterministic representative PushT simulator-shaped arrays |
| Sample sweep | `N ∈ {100, 300, 600}` |
| Iteration sweep | `I ∈ {5, 10, 30}` |
| Fixed planner settings | Horizon 5; top-k 30 |
| Repetitions | Cold first call reported separately; 2 warmup calls; 30 measured calls per completed configuration |
| Scheduling | One Slurm task per configuration; array `22953166` |
| Profilers | NVML via `nvidia-smi`; Nsight Systems/Compute from `nvhpc/26.5` planned, not yet run |

Each configuration ran once, potentially on different Delta nodes. Thirty calls within one job do not constitute 30 independent node/job replications. [Slides 4, 15, 18]

## 4. Measurement definitions

| Metric | Method / interpretation | Caveat |
|---|---|---|
| Clean call latency | CUDA events plus wall clock around one `planner.plan()` call; no intrusive stage hooks | Slides alternately call this wall time and CUDA-event timing; the exact field behind the results table should be verified in raw JSON before assigning a single timing-domain label |
| Median, p95, p99 | Statistics over 30 measured calls; p95/p99 use nearest-rank | With n=30, nearest-rank p95 is the 29th ordered observation and p99 is the maximum; tails have limited statistical support |
| Cold latency | First planner call, separately reported | Deck attributes startup to CUDA context, cuDNN/cuBLAS autotuning, allocator growth; no isolated component attribution measured |
| Slurm elapsed | Job duration from `sacct` | Includes setup, idle windows, loading, cold call, warmups, measured calls, output/exit |
| GPU peak allocated | `torch.cuda.max_memory_allocated` | Allocator allocation high-water mark, not identical to total device usage |
| GPU peak reserved | `torch.cuda.max_memory_reserved` | PyTorch allocator reservation, distinct from allocated bytes |
| CPU peak RSS | `ru_maxrss`, reported in GiB | Process high-water resident memory |
| CPU-core equivalent | Process CPU time divided by wall time | About one core on average; does not identify launch work versus synchronization |
| GPU telemetry | `nvidia-smi --loop-ms=100`: power.draw, utilization, memory used, SM/memory clocks, temperature | Clocks, temperatures, and telemetry memory values are not numerically summarized in the deck |
| GPU energy | Trapezoidal integration of power.draw over each call's `[start,end]`; median across 30 calls | Sampled GPU energy, not CPU or whole-system energy |
| Idle baseline | Mean power in 10-second windows before and after the Python process | This is the baseline used for the subtraction |
| Above-idle/dynamic energy | `E_dynamic = E_total − P_idle × call_duration` | Baseline-subtracted GPU estimate, not a separately measured component |

Do not replace integrated energy with mean power times median latency: independently aggregated statistics need not multiply exactly. The slides do not fully specify the aggregation behind the table's “Mean W” column. [Slides 4–6, 9, 12, 16–18]

## 5. Complete planner sweep: exact displayed values

### 5.1 Timing

All times are seconds. Values below retain the precision shown in appendix A2 rather than the more rounded heatmaps. “Measured share” is the displayed share of Slurm time occupied by all 30 measured calls, not necessarily `30 × median / job time`. [Slides 6, 16]

| N | I | Slurm elapsed | Cold call | Median call | p95 | p99 | Measured share |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 5 | 240 | 22.1 | 2.93 | 3.39 | 4.35 | 38% |
| 100 | 10 | 329 | 25.3 | 5.85 | 5.88 | 5.89 | 53% |
| 100 | 30 | 730 | 35.8 | 17.50 | 18.50 | 21.47 | 73% |
| 300 | 5 | 370 | 13.7 | 8.60 | 8.61 | 8.61 | 70% |
| 300 | 10 | 650 | 22.3 | 17.18 | 17.19 | 17.22 | 79% |
| 300 | 30 | 1,782 | 53.8 | 51.51 | 52.75 | 52.99 | 87% |
| 600 | 5 | 673 | 30.1 | 17.29 | 17.58 | 18.09 | 77% |
| 600 | 10 | 1,249 | 42.6 | 34.49 | 36.93 | 37.85 | 83% |
| 600 | 30 | Pending | Pending | Pending | Pending | Pending | Pending |

### 5.2 Memory, power, and energy

Memory is GiB, power is W, energy is J. Total and dynamic energy are per planner decision/action chunk. [Slide 16]

| N | I | GPU peak allocated | GPU peak reserved | CPU peak RSS | Mean power | Total energy | Above-idle energy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 5 | 6.14 | 8.08 | 0.88 | 378 | 1,114 | 929 |
| 100 | 10 | 6.14 | 8.08 | 0.89 | 379 | 2,217 | 1,860 |
| 100 | 30 | 6.14 | 8.08 | 0.88 | 370 | 6,494 | 5,386 |
| 300 | 5 | 17.99 | 23.59 | 0.90 | 369 | 3,174 | 2,656 |
| 300 | 10 | 17.99 | 23.59 | 0.88 | 367 | 6,304 | 5,241 |
| 300 | 30 | 17.99 | 23.59 | 0.92 | 367 | 18,942 | 15,695 |
| 600 | 5 | 35.75 | 37.29 | 0.89 | 362 | 6,257 | 5,195 |
| 600 | 10 | 35.75 | 37.29 | 0.89 | 346 | 11,932 | 9,952 |
| 600 | 30 | Pending | Pending | Pending | Pending | Pending | Pending |

### 5.3 Reported trends and normalization

- Origin-constrained fit across 8 configurations: latency approximately `0.00574 × N × I` seconds, **5.74 ms per sample-iteration**, reported `R² = 0.9999`, maximum deviation 2.1%. This is a fit, not a direct timing of one isolated candidate. [Slide 5]
- Slide 14 reports 5.83–5.86 ms/sample-iteration at N=100 and 5.72–5.76 ms at larger N; throughput is nearly constant over the measured range.
- Reported p95/median is about ≤1.07× except 100×5 at 1.16×. The table's rounded 600×10 values give about 1.071×, so the 1.07 statement is rounded. [Slide 5]
- Cold calls span 13.7–53.8 s; do not include them in steady-state medians.
- At fixed N, reported GPU peak allocation and reservation are identical across completed iteration counts at the displayed precision. Memory increases with N: allocated 6.14 → 17.99 → 35.75 GiB; reserved 8.08 → 23.59 → 37.29 GiB. This is an observed sweep trend, not proof of independence from every other parameter. [Slide 9]
- The deck describes allocated memory as roughly 60–61 MiB/sample. Treat this as approximate scaling, not an exact constant for all configurations. [Slide 14]
- CPU RSS is 0.88–0.92 GiB. Process CPU time / wall time is 0.99–1.01, or roughly one CPU-core equivalent despite eight allocated cores. [Slide 9]
- Idle GPU power is 57–63 W; mean in-call power is 346–379 W; sampled GPU utilization is 99–100%. High utilization does not establish compute-bound or bandwidth-bound execution. [Slide 12]
- Integrated GPU energy is 1.99–2.23 J per sample-iteration across completed configurations. The representative 300×30 point costs 18.942 kJ total and 15.695 kJ above idle, at about 367 W and 51.51 s median latency. [Slides 12, 16]
- 100×5 is cheapest among measured settings, but no task-quality metric was collected; no configuration is established as optimal. [Slide 13]

## 6. Representative job timeline: 300×30

Array task 5, Slurm job `22953755`, node `gpua019`. These are job-timeline components, not neural-network stage times. [Slide 6]

| Timeline component | Duration (s) |
|---|---:|
| Job launch + environment setup | 7.4 |
| Idle power baseline before | 10.0 |
| Python start + model load | 30.4 |
| Cold first planning call | 53.8 |
| Two warmup calls | 103.0 |
| Thirty measured planning calls | 1,550.3 |
| Serialize results + exit | 17.1 |
| Idle power baseline after | 10.0 |
| Slurm elapsed | 1,782 |

The displayed components sum to 1,782.0 s. The measured-call share is approximately 87%. Do not substitute `30 × 51.51 s` for the observed sum of 1,550.3 s.

**Review flag:** slide 6 also states “fixed cost per task (setup + model load + cold call): 71–129 s” and says it outweighs measured calls for N=100 at I≤10. The 100×10 row shows measured calls occupying 53% of the job, so that wording does not follow from the displayed fractions. Preserve the raw durations and verify the fixed-cost definition against logs before repeating that claim.

## 7. Historical batch-1 world-model microbenchmark

This is a separate experiment: job `22682137`, results path dated `2026-10-05`, batch size 1, three history frames, CUDA-event **means**, 100–200 repeats, TF32 matmul **enabled**. It is not the CEM sweep and must not be used as its measured stage distribution. [Slide 8]

### 7.1 One call per module

| Module / group | Time (ms) | Chart share |
|---|---:|---:|
| DINOv2 visual encoder, three frames | 5.98 | 51% |
| ViT predictor, one step | 3.34 | 28% |
| Decoder, one frame | 2.02 | 17% |
| Proprioception + action encoders, concatenation, H2D | 0.46 | 4% |
| Sum | 11.8 | 100% |

These shares describe a sum containing one call to each group, including a decoder. They are not full-planner shares.

### 7.2 Encode plus H=5 rollout

| Component | Time (ms) | Chart share |
|---|---:|---:|
| DINOv2 visual encode | 5.98 | 23% |
| Proprioception/action encode + concatenation | 0.38 | 1% |
| ViT predictor, six calls | 20.05 | 76% |
| Separate-component sum | 26.4 (rounded) | 100% |
| Directly measured whole pass | 24.6 | Not a component share |

Preserve the slide's **six predictor calls for H=5**; do not silently rewrite it as five. The exact reason requires source inspection. The 76% share uses the sum of separately measured components, not the directly measured 24.6 ms pass. Separate timings do not sum to the directly measured pass, and the deck does not establish why. Decoder time from the first chart is not included in the second chart.

Supported conclusion: predictor calls dominate this historical reconstructed rollout breakdown. Unsupported conclusion: the predictor consumes 76% of the 51.51 s planner decision.

## 8. Planned planner-stage instrumentation: no measured values yet

The intended chart is both absolute and normalized stacked bars at 100×5, 300×30, and 600×30, using at least 30 calls per point and CUDA-event medians per range. Instrumented results must stay separate from clean timing. [Slide 7]

| Stage | NVTX / CUDA-event ranges to aggregate |
|---|---|
| Preprocessing | `preprocess/current`, `preprocess/goal`, `transfer/h2d` |
| DINO encoding | `goal_encode`, `wm/initial_encode` (N copies per iteration) |
| Sampling | `cem/init`, `cem/expand_inputs`, `cem/sample_actions` |
| World-model rollout | `wm/predict_step_k`, `wm/predict_final`, `wm/*concat*` |
| Cost evaluation | `cem/objective` |
| Elite selection + update | `cem/sort_topk`, `cem/update_distribution`, `host_scalar_sync` |
| Action selection | `action_select` |

Planned run: `profiling/dino_pusht_stages_a100.sbatch`, invoking `profile_dino_pusht_planner.py --mode stages`; range names come from `staged_plan()`.

## 9. Other pending measurements and intended outputs

### Nsight Systems [slides 9–10, 17–18]

- CPU/GPU swimlane for one planning call, including H2D/D2H bytes and copy durations.
- Determine whether CPU time is kernel-launch activity, synchronization, or other work.
- Representative 300×30 timeline with NVTX stage ranges and CUDA kernels; zoom to one CEM iteration for legibility.
- Kernel-family Pareto by total GPU time, cumulative share, and a 95% cutoff.
- Raw ranked table: full templated kernel names, family, invocation count, total and mean GPU time, cumulative share.
- Planned families: GEMM; convolution/DINO patch embedding; attention/softmax; reduction/normalization; sort/top-k; elementwise/copy.
- Planned command settings: `--trace=cuda,nvtx,osrt,cudnn,cublas --sample=cpu --cpuctxsw=process-tree`, using a `cudaProfilerApi` capture range.

### Nsight Compute [slides 11, 17]

- Profile kernels covering at least 95% of GPU time, on a few representative calls rather than all 30 repetitions.
- Planned sections: `SpeedOfLight`, `Occupancy`, `MemoryWorkloadAnalysis`, `WarpStateStats`.
- Desired values: occupancy, DRAM GB/s, L2 hit rate, tensor utilization, leading stall reasons.
- Desired roofline: arithmetic intensity (FLOP/byte) versus achieved TFLOP/s; point size = total kernel time, color = stage.
- Roofline reference ceilings printed in the deck: FP32 19.5 TFLOP/s; TF32 tensor 156 TFLOP/s; HBM2 1,555 GB/s; FP32 ridge approximately 12.5 FLOP/byte. These are cited hardware specifications, **not achieved measurements**. This review did not independently verify the datasheet.

### Stage-level energy and edge experiments [slides 12, 14]

- NVTX-aligned stage bands and energy remain pending. Sampling every 100 ms does not support fine-grained sub-100 ms stage-energy claims from the existing plot.
- Next proposed profiling points: 100×5, 300×30, 600×30.
- Proposed hardware validation: run 100×5 on Jetson Orin before projecting edge latency. No Orin measurements are in the deck.

## 10. Optimization ideas: hypotheses, not demonstrated improvements

| Observation in the deck | Proposed response to test | Evidence still needed |
|---|---|---|
| Repeated DINO encoding of identical current-observation copies | Encode once and broadcast/reuse latent | Correctness, equivalent outputs, measured speed/energy improvement |
| Predictor-heavy historical rollout | Reduced predictor precision | Accuracy/task-quality effects and actual planner performance |
| Memory grows with N | Chunk candidate rollouts to bound peak memory | Latency overhead, peak memory, CEM result equivalence |
| About one CPU-core equivalent used | Investigate fusion or CUDA graphs after tracing | Evidence of launch/synchronization bottleneck and measured benefit |

Linear latency and near-100% GPU utilization alone do not identify the limiting resource. None of these proposed changes has a reported speedup in this deck. [Slide 14]

## 11. Limitations and rules for the receiving agent

1. Preserve all eight measured rows and explicitly mark 600×30 pending. Do not fill it with a fit prediction as if measured.
2. Keep planner-call time, Slurm job time, cold-call time, warmups, and historical microbenchmark time separate.
3. Keep FP32 tensor dtype distinct from TF32 backend behavior. Main-sweep TF32 state is unknown; historical TF32 is enabled.
4. Do not claim planner-stage percentages, GPU kernel dominance, compute/bandwidth boundedness, transfer bottlenecks, or occupancy from pending slides.
5. Do not claim task success, planning quality, a quality/performance optimum, or closed-loop real-time capability. No success-rate or task-quality experiment appears here.
6. GPU energy excludes CPU/system energy. No stage-level energy attribution is complete.
7. Memory values are GiB, not decimal GB. Allocated, reserved, and device-reported usage are different metrics.
8. Thirty calls per configuration provide within-run repetition; cross-node/run variability and confidence intervals are not reported.
9. Preserve the historical microbenchmark's separate-component totals and directly measured pass without forcing them to agree.
10. Inspect raw data before resolving timing-domain labels, aggregation of mean power, fixed-cost wording, or the full checkpoint hash.

## 12. capture metadata to request for follow-up

These locations are copied from the slides and may only exist in the author's environment:

| Artifact | Printed location / identifier | Purpose |
|---|---|---|
| Main sweep root | `/projects/bikd/runs/vpal/dino-pusht-e2e/22953166` | Per-configuration logs and JSON |
| Compiled slide results | `profiling/slides/results_table.json` | Exact source data for sweep charts/tables |
| Main Slurm array | `22953166` | 8 completed tasks, 1 pending at freeze |
| Representative run | `samples_300_iterations_30/`; task 5; job `22953755`; node `gpua019` | Job timeline and call timestamps |
| Hardware metadata | `nvidia_smi_start.txt`, `lscpu.txt`, sweep JSON metadata under main root | Environment verification |
| Sweep launcher | `profiling/dino_pusht_sweep_array_a100.sbatch` | Measurement setup |
| Analysis script | `analyze_dino_pusht_results.py` | Aggregation, statistics, energy integration |
| CEM implementation | `dino_wm` repository, `planning/cem.py`, `CEMPlanner` | Planner control flow |
| Stage implementation | `profiling/profile_dino_pusht_planner.py`, `staged_plan()` | Range definitions and measurement boundary |
| Planned stage job | `profiling/dino_pusht_stages_a100.sbatch` | Stage breakdown |
| Planned Nsight job | `profiling/dino_pusht_nsys_a100.sbatch` | Timeline/kernel capture |
| Historical microbenchmark | `profiling/results/a100_2026-10-05/dino_wm_full_characterization.json`; job `22682137` | Batch-1 timings |

## 13. Slide-by-slide coverage map

| Slide | Content captured in this handoff |
|---:|---|
| 1 | Study identity, pipeline overview, A100, simulator exclusion |
| 2 | Four research questions, answered versus pending status, excluded task quality |
| 3 | Planner execution path, tensor shapes, goal encoding, repeated observation encoding |
| 4 | 3×3 sweep, fixed settings, timing/profiling layers, completion status |
| 5 | Latency fit, p95 behavior, cold-start range |
| 6 | Representative job decomposition, per-job measured fractions, fixed-cost review flag |
| 7 | Planned stages and exact instrumentation ranges |
| 8 | Both historical microbenchmark charts, all component times/shares, precision caveat |
| 9 | Allocated/reserved memory, CPU RSS/time ratio, pending copy timeline |
| 10 | Pending GPU timeline, kernel Pareto and family taxonomy |
| 11 | Pending roofline and kernel metrics; specification ceilings |
| 12 | Power trace interpretation, integrated energy, idle/dynamic split, pending stage bands |
| 13 | Latency/energy/memory heatmaps and absent quality metric |
| 14 | Scaling conclusions, optimization hypotheses, proposed next experiments |
| 15 / A1 | Hardware, software, model, checkpoint, revisions, inputs |
| 16 / A2 | Complete numeric sweep table |
| 17 / A3 | Metric definitions, sampling/integration, planned profiler settings |
| 18 / A4 | Pending raw kernel table, limitations, freeze timestamp |

## 14. Compact instruction to another agent

Use this document as the evidence inventory for the attached DINO-WM PushT deck. Base numeric comparisons on the exact tables in section 5. Treat section 7 as a separate historical batch-1 experiment, sections 8–9 as pending measurements, and section 10 as hypotheses. Preserve the simulator exclusion, per-five-action-chunk boundary, unknown sweep TF32 state, unmeasured task quality, and lack of cross-run replication. Request the artifacts in section 12 before making stronger stage, kernel, bottleneck, or optimization claims.
