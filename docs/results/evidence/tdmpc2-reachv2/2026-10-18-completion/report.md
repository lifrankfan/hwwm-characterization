# TD-MPC2 Reach-v2: main performance metrics

**Most time is spent in repeated rollout scoring and terminal value estimation.** The workload combines small neural operations with substantial launch/submission gaps. Candidate scaling increases GPU work without much change in whole-call latency; iteration scaling adds serial work and nearly proportional latency.

Scope: TD-MPC2 Reach-v2 on A100 and A40, fixed strict FP32, N=256/512/1024 and I=3/6/12 varied separately. Per the user’s updated instruction, precision sensitivity and task quality are deferred; Figure 9 is omitted. Previously collected raw data are retained for capture metadata but do not support quality or precision conclusions.

## Latency and dominant stages

| GPU | I=3 p50 ms | I=6 p50 ms | I=12 p50 ms | Rollout share | Tail share | inference_mode p50 ms | Runtime reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| A100 | 13.946 | 25.093 | 47.154 | 46.9% | 32.6% | 23.258 | 7.3% |
| A40 | 14.232 | 25.488 | 48.563 | 47.4% | 32.3% | 23.974 | 5.9% |

Latency is the mean of three independent 100-call block medians, measured from CPU state to CPU action. Stage shares use three independent 30-call event passes and divide exclusive instrumented intervals by their own sum. Stage intervals include gaps and instrumentation: they are not GPU kernel time and must not be divided by clean latency. Block p50/p95/ranges and instrumentation overhead are in `latency_blocks.csv`, `stage_blocks.csv`, and `instrumentation_overhead.csv`.

![Stages](figure02_stages.png)

## Candidate scaling and measured shapes

| GPU | N=256 p50 ms | N=512 p50 ms | N=1024 p50 ms |
|---|---:|---:|---:|
| A100 | 24.916 | 25.040 | 24.755 |
| A40 | 25.590 | 25.692 | 25.700 |

The earlier candidate sweep holds I=6, H=3, proposals=24, elites=64 and all five Q networks fixed. The new iteration sweep holds N=512. Larger candidate matrices use more GPU parallelism while iteration count repeats dependent work; this explains the different scaling trends without establishing a universal saturation point.

| Region | Matrix shapes (M × K) × (K × output width) | Ensemble batch |
|---|---|---:|
| Encoder | (1×39)×(39×256), then (1×256)×(256×512) | 1 |
| Proposal actor/dynamics | M=24; K=512 or 516; output width 512 | 1 |
| Candidate dynamics/reward | (N×516)×(516×512), hidden (N×512)×(512×512) | 1 |
| Reward output | (N×512)×(512×101) | 1 |
| Terminal Q | Same candidate widths with 101-bin output | 5 |

N is 256, 512, or 1024. Q inputs have a zero batch stride (shared latent input); weights are transposed. The detailed ATen census records actual shapes, strides, dtypes, reductions, top-k and gather sizes. `useful_gemm_work.csv` counts analytic matrix-only 2MNK work, separate from executed instructions and excluding bias/special operations. Observations contain two embedded 18-element state frames plus three goal coordinates; there is no growing planner context.

![Scaling](figure06_scaling.png)

## Timeline: why larger N need not increase call time

| GPU | Kernels/call | Kernel busy ms | Profiled host span ms | CUDA launch API ms | CUDA wait API ms | Gaps before next host launch ms |
|---|---:|---:|---:|---:|---:|---:|
| A100 | 1364.000 | 10.514 | 41.992 | 8.892 | 0.006 | 20.923 |
| A40 | 1364.000 | 8.832 | 42.993 | 9.150 | 0.006 | 23.892 |

Nsight adds substantial overhead; these spans are separate from clean timing. CPU APIs overlap GPU execution, so their durations are not additive. CUDA correlation IDs associate launches with host NVTX stages. Late host submission and repeated short kernels support investigating runtime/dispatch overhead, but do not alone prove CPU-compute saturation; some gaps contain copies.

Native GPU planning, CPU-state→CPU-action planning, and NumPy-ready delivery are separately measured for first-step and warm-start branches in three processes. The CPU boundary has one 156-byte H2D transfer and one 16-byte D2H transfer per call. These tiny payloads make bulk transfer volume an unlikely primary bottleneck; synchronization/endpoint cost is retained in the measured boundary.

![Timeline](figure04_timeline.png)

## Calibrated roofs and bounded counters

| GPU | Empirical FP32 TFLOP/s | Streaming DRAM GB/s | Ridge FLOP/byte |
|---|---:|---:|---:|
| A100 | 19.05 | 1374.1 | 13.86 |
| A40 | 22.21 | 561.7 | 39.54 |

| GPU | Group at N=512 | Kernel-time coverage | Replay scalar FP32 FLOP/DRAM byte | Replay TFLOP/s |
|---|---|---:|---:|---:|
| A100 | Encode observation | 0.0% | unavailable | unavailable |
| A100 | Prepare proposals | 0.0% | unavailable | unavailable |
| A100 | Sample candidates | 0.0% | unavailable | unavailable |
| A100 | Roll out and score | 0.0% | unavailable | unavailable |
| A100 | Estimate tail | 0.0% | unavailable | unavailable |
| A100 | Update distribution | 0.0% | unavailable | unavailable |
| A100 | Select action | 0.0% | unavailable | unavailable |
| A40 | Encode observation | 100.0% | 0.47 | 0.015 |
| A40 | Prepare proposals | 100.0% | 11.64 | 0.538 |
| A40 | Sample candidates | 100.0% | 2.87 | 0.032 |
| A40 | Roll out and score | 100.0% | 40.32 | 5.562 |
| A40 | Estimate tail | 100.0% | 22.55 | 5.746 |
| A40 | Update distribution | 100.0% | 0.01 | 0.000 |
| A40 | Select action | 100.0% | 0.10 | 0.001 |

For the dominant A40 groups, the representative replay rates are Roll out and score: 5.56 TFLOP/s (25% of calibrated compute) and 138 GB/s (25% of calibrated bandwidth); Estimate tail: 5.75 TFLOP/s (26% of calibrated compute) and 255 GB/s (45% of calibrated bandwidth). These aggregate kernel rates are below both ceilings; they do not include host launch gaps.

The limiting resource differs by kernel: terminal-Q GEMMs reach 18.35 TFLOP/s, while dynamics GEMMs reach 9.13 TFLOP/s with roughly 24% achieved occupancy and 98% L2 hit rate. Some Q elementwise kernels approach the calibrated streaming bandwidth. This is a mix of matrix, memory and dispatch costs, rather than evidence that the entire planner saturates one resource.

A100’s neural-kernel probe failed because a driver profiling resource was unavailable; the error is preserved and was not retried. A100 clean timing, shapes, memory and timelines were available. A40 counters use actual DRAM read+write bytes and FADD + FMUL + 2×FFMA thread instructions. L1/L2 traffic, occupancy, registers, local spills and long-scoreboard stalls are retained per kernel. Special/integer operations are excluded from scalar FLOPs, so bytes/s and semantic rates accompany low-FLOP groups.

Each representative is matched by device/N/precision/leaf, exact mangled linker symbol, grid/block and ordinal within its invocation; repeated occurrences come from three Nsight calls. Aggregates sum weighted work and bytes before dividing. Coverage is kernel-time coverage, not FLOP/byte coverage; unmatched launches remain in `stage_launch_mapping.csv`. The bounded capture publishes partial coverage instead of extrapolating missing traffic as zero. Later-iteration replay checks were not reached within the counter budget; these are representative early-invocation measurements, not proof of identical traffic at every iteration.

Counter replay uses cache-control=all and clock-control=none. Roofline rates use replay traffic with replay duration; native kernel-busy time and clean latency remain separate. Calibration uses three blocks of 4096³ GEMM, representative small GEMMs, and 256 MiB streaming copies larger than cache. Low arithmetic intensity alone does not establish bandwidth saturation, and no cache roof is inferred from L2 traffic.

![Roofline](figure05_roofline.png)

## Capacity, energy and validation

| GPU | Resident parameter/buffer MB | N=256 peak MB | N=512 peak MB | N=1024 peak MB | GPU J/decision |
|---|---:|---:|---:|---:|---:|
| A100 | 31.45 | 55.24 | 70.40 | 99.03 | 3.725 |
| A40 | 31.45 | 55.24 | 70.40 | 99.03 | 3.738 |

Capacity measurements separate resident tensor storage, allocated/live/temporary peaks, reserved memory and device usage. Opaque library workspace cannot be labeled individually. Energy uses three blocks with model-resident idle telemetry and excludes CPU/system power. Hardware snapshots include SKU, clocks/power cap, CPU threads/affinity and software versions.

Warmup convergence is checked for both first-step and warm-start branches using 200 calls per branch and last-three-window median (<2%) / p95 (<5%) span criteria. Completion timing uses these warmed branches. The separate older N sweep used its recorded 20-call warmup and is not relabeled as 200-call data.

`torch.inference_mode()` was already measured as a small runtime experiment: three independent 100-call blocks and exact 64-step action/planner-state/CPU-CUDA RNG equivalence per process. This supports a runtime improvement on the replay workload; task-quality validation is deferred. Fusion/compilation remains the next hypothesis, with no claimed unmeasured speedup.

142/142 analysis checks passed, alongside the 38-test CPU suite. Checks cover native/staged equivalence, every iteration’s values/elites/distribution, module counts, exclusive stages, boundaries, warmup, shapes/memory, unit/FMA conversion, timeline mapping and matched hardware configurations. See `validation.json`, `cpu-tests.txt`, and `requirements_audit.md`.

Cumulative usage across all three studies: **1.4692 physical GPU-hours** and **1.0392 account hours**, including stopped jobs and retained out-of-scope captures. The A40 allocation rate is half the A100 rate for these 4-CPU/16-GiB jobs. Budget tables include setup/export/idle; projected per-decision cost excludes those allocation overheads.

## Limits and reproduction

Remaining limits are A100 counter access, achieved A40 coverage, representative replay rather than every-invocation traffic, opaque workspace attribution, one checkpoint/replay trajectory, and deferred precision/task quality. The main conclusion is to prioritize the rollout/tail runtime and dispatch path before inferring a need for higher peak compute or specialized hardware. A future fusion experiment would take roughly 0.5–1 aggregate GPU-hour, with equivalence checks before performance claims.

Run `python profiling/tdmpc2/reachv2/analyze_completion.py` to regenerate the nine applicable PNG/PDF figures, source tables, report and speaker notes. Run `python -m unittest discover -s profiling/tests -v` from `profiling/tdmpc2/reachv2` for CPU checks. Capture commands, manifests, hashes, scheduler jobs, and environment setup are documented in `manifest.json` and the harness README. Figure 9 is deliberately deferred.
