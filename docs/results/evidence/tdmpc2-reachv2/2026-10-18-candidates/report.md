# Reach-v2 candidate-count scaling follow-up

This study fills the missing stage-level candidate sweep. N=256,512,1024 were freshly captured on both GPUs with fixed I=6,H=3,P_pi=24,E=64, strict FP32, identical checkpoint/input bank, and eager execution. The new N=512 captures control for differences from the initial allocation.

## Clean timing and block variation

| GPU | N | Mean block p50 (ms) | Block p50 range (ms) | Mean block p95 (ms) | Candidates/s |
|---|---:|---:|---:|---:|---:|
| A100 | 256 | 24.916 | 24.752–25.065 | 25.188 | 10261 |
| A100 | 512 | 25.040 | 24.900–25.138 | 25.384 | 20407 |
| A100 | 1024 | 24.755 | 24.429–25.034 | 25.037 | 41299 |
| A40 | 256 | 25.590 | 25.520–25.626 | 25.833 | 9995 |
| A40 | 512 | 25.692 | 25.598–25.749 | 25.953 | 19901 |
| A40 | 1024 | 25.700 | 25.541–25.975 | 26.013 | 39828 |

Each row comprises three independent 100-call processes. Error bars in figures show the range of block summaries. Candidate throughput counts search candidates per decision; it is not task success or environment steps/s.

## Exclusive stages

| GPU | N | Rollout/scoring ms | Tail estimation ms | Combined share of event leaves | Instrumentation overhead ms |
|---|---:|---:|---:|---:|---:|
| A100 | 256 | 13.309 | 9.216 | 79.5% | 5.590 |
| A100 | 512 | 13.530 | 9.356 | 79.5% | 5.842 |
| A100 | 1024 | 13.230 | 9.667 | 80.5% | 5.542 |
| A40 | 256 | 13.829 | 9.515 | 79.6% | 5.967 |
| A40 | 512 | 13.970 | 9.541 | 79.7% | 5.893 |
| A40 | 1024 | 14.052 | 10.148 | 81.2% | 5.949 |

Stage measurements use three independent processes with 30 calls each. Event intervals contain device idle time and instrumentation costs; their shares use exclusive event sums, never clean-call latency. Raw fine-grained leaf summaries are in `leaf_stage_blocks.csv`.

## Measured shapes and repetition

The encoder remains `[1,39] × [39,256]`, followed by `[1,256] × [256,512]`. Proposal matrices retain M=24. Dynamics/reward candidate input layers change from `[256,516] × [516,512]` through `[512,516] × [516,512]` to `[1024,516] × [516,512]`. Hidden layers use `[N,512] × [512,512]`; the reward head uses `[N,512] × [512,101]`. Q evaluates all five ensemble networks with batched matrices `[5,N,516] × [5,516,512]`, followed by its hidden and 101-bin output layers.

Every N retains 18 reward and 18 dynamics invocations (I×H), six terminal actor/Q invocations, three proposal actor calls, and two proposal dynamics calls. The shape CSV records observed operator dispatches; nested `addmm/mm/bmm` rows in the ensemble path must not be summed as independent work.

## Kernel timeline

| GPU | N | Kernels/call | Kernel busy union ms | First-to-last kernel span ms | Busy fraction |
|---|---:|---:|---:|---:|---:|
| A100 | 256 | 1376 | 10.151 | 40.878 | 24.8% |
| A100 | 512 | 1364 | 10.466 | 41.134 | 25.4% |
| A100 | 1024 | 1364 | 14.064 | 40.718 | 34.6% |
| A40 | 256 | 1376 | 6.833 | 42.187 | 16.2% |
| A40 | 512 | 1364 | 8.826 | 42.703 | 20.7% |
| A40 | 1024 | 1364 | 14.178 | 42.621 | 33.3% |

Nsight durations come from three consecutive calls in one intrusive capture per configuration. Kernel unions avoid overlapping double counting and exclude CUDA memcpy/memset operations (copy kernels remain included); the first-to-last kernel span is not the whole-call boundary. No clean GPU-busy fraction is inferred. `kernel_mix.csv` separates per-stage matrix kernels, copies, normalization, and other families.

## Validation and scope

110/110 saved validation checks passed; see `validation.json`. Each of the six device/N configurations runs the 16-case native/staged equivalence suite. Clean inputs/configurations/precision are checked for equality except candidate count. No new closed-loop quality or hardware-counter roofline is claimed.

This follow-up used 0.1675 physical GPU-hours and 0.1254 account hours. Including the first study: 0.2972 physical GPU-hours. Actual allocation states and billing are in `budget.csv`.

Reproduce from the repository root: `python profiling/tdmpc2/reachv2/analyze_candidates.py`. The script imports saved Nsight SQLite, creates source CSV tables and PNG/PDF figures, and queries Slurm/accounting for recorded jobs. Raw captures are under `results/tdmpc2/reachv2/candidate-scaling/`; the manifest records hashes and exact command locations.

## What the follow-up establishes

In this study, whole-call latency remains nearly flat as candidate count quadruples, but the GPU performs more work. Across N=256→1024, kernel-busy time grows from 10.151→14.064 ms on A100 and 6.833→14.178 ms on A40. Rollout/scoring and tail estimation remain the dominant stages, as shown above. Tail-stage event time changes from 9.216→9.667 ms on A100 and 9.515→10.148 ms on A40.

This supports investigating runtime launch and dependency gaps: increased device execution is largely absorbed within an almost unchanged elapsed call. It does not isolate CPU computation, dispatch overhead, synchronization, or a specific hardware saturation limit. In particular, kernel-busy durations and span come from an intrusive profiler pass, while clean latency comes from separate processes. Do not subtract those measurements to estimate clean CPU overhead.

The candidate dimension really changes in the measured matrix shapes, while model invocation counts stay fixed. The kernel count is 1,376 at N=256 and 1,364 at N=512/1024. Kernel records show different GEMM variants and split-K reduction launches in reward and terminal-policy layers; the 12-launch difference is backend dispatch, not a changed horizon or iteration count.

Peak allocated memory rises from 55,241,216 to 99,026,432 bytes on both devices (memory.csv). This is further evidence that the larger candidate tensors are executed, and measures capacity rather than DRAM traffic.

The highest-value next experiment is a matched runtime/fusion/compilation comparison at these same shapes, with native action/state checks and closed-loop quality validation before deployment. A DRAM-versus-compute saturation conclusion still needs compatible neural-kernel counters.
