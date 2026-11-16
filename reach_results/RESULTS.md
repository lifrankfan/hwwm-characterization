# Reach-v3 / DINO-WM characterization results

Job **interactive-22996001-22996465-22997072** — scheduler state **22996001: COMPLETED; 22996465: COMPLETED; 22997072: COMPLETED**. This is the Reach-only application of `characerization_plan.md`.

<!-- PLAN AUDIT LINK -->
**2026-11-15 audit:** see [PLAN_AUDIT.md](PLAN_AUDIT.md) for answers to all six plan questions, recovered evidence, corrected classification and remaining experiments.

## Main findings

- Baseline medians span **51.8204–51.8226 s** across three ten-call processes. Native/staged GPU equivalence passed at N=300, I=10, H=5, including 50 predictor calls.
- Prediction consumes **88.42%** and candidate-history encoding **11.39%** of the separate instrumented pass. Mean paired instrumentation overhead is **0.047%**.
- Captured matrix-multiplication kernel names account for **73.19%** of summed GPU kernel time. The top **8 kernel names** cover **95.05%** of kernel time; this is timeline coverage, not hardware-counter coverage.
- Including copies, device activity fills **99.841%** of its captured first-to-last-event envelope. Kernel-only coverage is lower because it excludes copies. Neither fraction is SM occupancy or proof of compute/bandwidth saturation.
- The counter probe **failed with exit 9**: a driver profiling resource was unavailable. The tool suggests possible concurrent profiling such as DCGM, but the responsible process is not identified. No usable counter capture was produced; hardware-counter FLOPs, DRAM traffic, occupancy/stalls and a measured DRAM roofline remain unavailable. No further GPU job was launched.

## Workload and correctness

Baseline: one environment, 300 samples, 30 elites, 10 CEM iterations, five future controls, three history frames; FP32 with TF32 disabled. Returns a normalized CPU [5,4] action sequence; excludes simulator/rendering. Check [manifest.json](metadata/manifest.json) for assets, hashes and equivalence results.

## Clean latency, energy and memory

| Block / context | N | I | Calls | Median s | p95 s | Median GPU J | Above-idle J |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean-0 — primary clean baseline | 300 | 10 | 10 | 51.8214 | 51.8235 | 16984.42 | 12603.53 |
| clean-1 — primary clean baseline | 300 | 10 | 10 | 51.8226 | 51.8262 | 16951.49 | 12452.19 |
| clean-2 — primary clean baseline | 300 | 10 | 10 | 51.8204 | 51.8276 | 17011.17 | 12549.64 |
| counter-input — Nsight Compute process diagnostic | 300 | 1 | 1 | 5.3358 | Not estimated | 1939.88 | Unavailable |
| scaling — clean candidate sweep | 150 | 10 | 10 | 25.9346 | 25.9423 | 9656.16 | 6606.38 |
| scaling — clean candidate sweep | 450 | 10 | 10 | 77.6822 | 77.7027 | 28725.13 | 19590.16 |
| stages — paired clean reference in instrumented process | 300 | 10 | 10 | 51.8010 | 51.8021 | 18964.28 | Unavailable |
| trace — Nsight process diagnostic | 300 | 10 | 1 | 51.8031 | Not estimated | 18791.08 | Unavailable |

Baseline inference comes from clean-* blocks only; trace/counter phases are diagnostic. Percentiles use interpolation. Small diagnostic samples do not establish tail latency. Block uncertainty is in [uncertainty.json](metadata/uncertainty.json); memory peaks in [memory.csv](tables/memory.csv). GPU energy excludes CPU/system energy.

## Stage breakdown

See [stage_summary.csv](tables/stage_summary.csv), [stages.csv](tables/stages.csv), [stage-time.pdf](figures/stage-time.pdf) and [instrumentation-overhead.csv](tables/instrumentation-overhead.csv). Only exclusive synchronized stage intervals are summed. Instrumented time and clean latency remain separate; unresolved rollout assembly is not falsely assigned to neural prediction.

| Stage | Mean exclusive seconds | Share of instrumented pass |
|---|---:|---:|
| Prepare inputs | 0.001750 | 0.003% |
| Encode goal | 0.005699 | 0.011% |
| Initialize search | 0.000136 | 0.000% |
| Sample candidates | 0.001262 | 0.002% |
| Encode candidate histories | 5.902880 | 11.390% |
| Predict candidate futures | 45.825479 | 88.424% |
| Rollout assembly (unresolved split) | 0.078680 | 0.152% |
| Score and refit | 0.006129 | 0.012% |
| Return action | 0.000069 | 0.000% |
| Unattributed host/instrumentation | 0.002614 | 0.005% |

## Shapes, timeline and kernels

18 matrix-shape records and 42 ranked kernel names were extracted. See [gemm-shapes.csv](tables/gemm-shapes.csv), [kernel-ranking.csv](tables/kernel-ranking.csv), [timeline-summary.json](metadata/timeline-summary.json), and raw exports under `profiler/`. Analytic FLOPs are explicitly labeled; invocation count is not time share. NVTX projected ranges can overlap and must not be summed as exclusive GPU time.

## Roofline and hardware interpretation

Empirical strict-FP32 GEMM and effective streaming-copy measurements are in [roofs.json](metadata/roofs.json) when calibration succeeds. Effective copy payload is not measured DRAM traffic. The counter probe failed with a driver-resource error; no usable counter sample exists. A measured DRAM roofline and hardware-counter stage coverage remain unavailable. No compute-bound/bandwidth-bound label is inferred from high utilization.

### Transfers and host work

[transfers.csv](tables/transfers.csv) records measured copy counts, exact payload bytes and durations. Device-copy payload is not hardware-counter DRAM read/write traffic. [stage-to-launch.csv](tables/stage-to-launch.csv) maps every event once through CPU API correlation and innermost NVTX containment; [gpu-stage-time.csv](tables/gpu-stage-time.csv) avoids parent/child double counting.

The source explicitly materializes predictor attention scores of shape [300,16,588,588] and applies out-of-place masking. Large repeated device copies inside prediction are consistent with this implementation; associating every copy with a particular tensor requires finer source/operator correlation. Fused attention or reducing intermediate copies is a hypothesis to test with correctness and quality checks, not a measured optimization.

CPU CUDA API time is dominated by synchronization in this capture. API duration can overlap device execution, so it is not added to GPU time and does not prove a CPU compute bottleneck.

### Comparability and profiler limitations

Baseline runs were on gpua001; scaling, stages and traces were on gpua021. Hardware metadata is retained per phase. Do not attribute all cross-block energy/power differences to candidate count: node and clock/thermal state are confounders. Candidate scaling within chunk B uses one node. The CPU operator census used one CEM iteration at baseline batch/history/horizon; the Nsight GPU capture used all ten iterations. The framework emitted a CUPTI-subscriber warning, so no framework GPU timings are used; the independent Nsight report contains the verified 11,988 GPU kernel launches.

## Budget and completion

Actual physical GPU-hours: **1.4983333333333333**. Site charge hours: **2.9966666666666666**. See [budget.json](metadata/budget.json), [slurm-accounting.txt](metadata/slurm-accounting.txt), and the phase ledger; phase failures/timeouts are retained in the ledger.

## Plan coverage and missing measurements

| Plan figure | Delivered evidence / status |
|---|---|
| 1 Workload | 01-workload PNG/PDF and workload.csv |
| 2 Where time goes | clean-latency and stage-time PNG/PDF; overhead CSV |
| 3 Shapes | gemm-shapes.csv, module-shapes.json; kernel-family figure if capture available |
| 4 GPU waits | Timeline figure/CSV when capture available; no causal CPU bottleneck claim |
| 5 Roofline | Calibration succeeded; counter capture failed (driver resource unavailable), so measured DRAM roofline is unavailable |
| 6 Scaling | 06-scaling-energy; only candidate dimension collected |
| 7 Memory | 07-memory plus memory.csv; DRAM traffic unavailable until counters analyzed |
| 8 Device comparison | Not collected: one A100 target |
| 9 Quality / precision | Not collected; no quality equivalence or optimum claimed |
| 10 Hardware recommendation | Evidence-limited recommendations below |

## Evidence-limited recommendation

Prediction is the largest measured stage (88.42% of the instrumented pass), so prioritize its attention and matrix operations for follow-up; use trace-correlated shapes and kernels to test whether compute, memory traffic or launch gaps limit it. Repeated candidate-history encoding is a source-level reuse opportunity, not a demonstrated speedup. Select further counter kernels from the ranked table before proposing specialized hardware; establish actual coverage and quality before recommending a deployment change.

## Presentation and reproduction

Speaker notes are in [presentation_notes.md](presentation_notes.md); every figure retains CSV/JSON source. Scripts: [report-reach-characterization.py](code/analysis/report-reach-characterization.py) and [finish-reach-characterization.py](code/analysis/finish-reach-characterization.py). Raw measurements are preserved in [raw/](raw/), grouped by job ID. No measured graph is fabricated for an unavailable result.
