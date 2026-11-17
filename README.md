# TD-MPC2 Reach-v2 hardware characterization

This branch, `tdmpc2-profiling-mjbove2`, profiles TD-MPC2 Reach-v2 on NVIDIA A100 and A40 GPUs. **Rollout scoring and terminal value estimation account for about 80% of measured stage time.** Repeated small neural operations and launch/submission gaps are the main optimization targets.

The [main results report](experiments/tdmpc2/reachv2/2026-10-18-completion/report.md) combines latency, stage breakdown, candidate/iteration scaling, measured shapes, timelines, memory, and bounded hardware counters. It follows the [characterization plan](docs/profiling/FOUR_TASK_CHARACTERIZATION_AGENT_PLAN.md) for the requested Reach-v2 task. **Precision sensitivity and task quality are deferred at the user's request**; other tasks in the template are outside this branch's scope. See the [requirement audit](experiments/tdmpc2/reachv2/2026-10-18-completion/requirements_audit.md).

For the A40-only overview, see the [consolidated energy, latency, and stage-shape summary](docs/A40_TDMPC2_MEASUREMENT_SUMMARY.md).

## Main results

Clean latency measures **CPU observation → GPU planning → CPU action**, including transfers. Each number is the mean of three independent 100-call block medians. Stage percentages come from separate instrumented passes and include gaps/overhead; they are not fractions of clean GPU kernel time.

| Metric | A100 | A40 |
|---|---:|---:|
| Baseline latency, N=512 / I=6 | 25.093 ms | 25.488 ms |
| Rollout/scoring stage share | 46.9% | 47.4% |
| Terminal-value stage share | 32.6% | 32.3% |
| I=3 latency, N=512 | 13.946 ms | 14.232 ms |
| I=12 latency, N=512 | 47.154 ms | 48.563 ms |
| `inference_mode` runtime experiment | 23.258 ms | 23.974 ms |
| Measured runtime reduction | 7.3% | 5.9% |

**More iterations add serial work and nearly proportional latency. More candidates increase GPU work with little change in whole-call latency over the tested range.** The independent [candidate study](experiments/tdmpc2/reachv2/2026-10-18-candidates/report.md) holds I=6 and all other settings fixed:

| GPU | N=256 latency | N=512 latency | N=1024 latency | Kernel-busy time, N=256 → 1024 |
|---|---:|---:|---:|---:|
| A100 | 24.916 ms | 25.040 ms | 24.755 ms | 10.151 → 14.064 ms |
| A40 | 25.590 ms | 25.692 ms | 25.700 ms | 6.833 → 14.178 ms |

Kernel-busy times come from intrusive Nsight captures. They cannot be subtracted from clean latency to estimate CPU overhead. The small nonmonotonic latency differences are not evidence of a speedup.

![Candidate and iteration scaling](experiments/tdmpc2/reachv2/2026-10-18-completion/figure06_scaling.png)

## Roofline and stage bottlenecks

**A40 counters support a mixed bottleneck picture: terminal Q contains compute-limited matrix multiplications and bandwidth-limited elementwise work; rollout sits near the ridge; smaller stages remain well below their roofs.** A stage's position relative to the ridge identifies its roofline ceiling, but does not by itself establish the resource that limits its execution.

Separate hardware calibration measures **22.2 TFLOP/s compute throughput** and **562 GB/s DRAM bandwidth** on A40, giving a **39.5 FLOP/byte ridge point**. Arithmetic intensity (AI) is measured FLOPs divided by measured DRAM bytes. The applicable throughput roof is `min(compute throughput, AI × DRAM bandwidth)`. [Calibration data](experiments/tdmpc2/reachv2/2026-10-18-completion/roofs.csv).

At **N=512, I=6**, the occurrence-weighted stage counters give:

| Stage | AI (FLOP/byte) | Position relative to ridge | Achieved fraction of applicable roof |
|---|---:|---|---:|
| Encode observation | 0.47 | Bandwidth side | 6% |
| Policy proposals | 11.64 | Bandwidth side | 8% |
| Sample candidates | 2.87 | Bandwidth side | 2% |
| Dynamics/reward rollout | 40.32 | Near ridge, slightly compute side | 25% |
| Terminal Q evaluation | 22.55 | Bandwidth side | 45% |
| Update distribution | 0.012 | Bandwidth side | 1% |
| Select action | 0.10 | Bandwidth side | 1% |

The achieved fraction divides measured replay FLOP/s by the applicable roof. Stage AI and throughput use summed FLOPs, bytes and replay kernel durations; they are not averages of individual kernel intensities. [Stage measurements](experiments/tdmpc2/reachv2/2026-10-18-completion/counter_stage_aggregates.csv).

Individual kernels provide stronger evidence of the limiting resource:

- **Large terminal-Q matrix multiplications reach about 18.3 TFLOP/s**, or **82% of calibrated compute throughput**, supporting a compute-limited classification for those kernels.
- **Some terminal-Q elementwise kernels reach about 562–579 GB/s**, approximately the calibrated streaming bandwidth, supporting a bandwidth-limited classification under replay. Small excursions above the empirical calibration reflect differences between measurements and kernels.
- **Dynamics matrix multiplications reach about 8.9–9.1 TFLOP/s**, roughly **40% of the compute ceiling**. Their arithmetic intensity places them on the compute side, but the measurements do not establish compute saturation.
- **Encoding, proposals, sampling, distribution updates and action selection reach only about 1–8% of their applicable roofs.** Low arithmetic intensity alone does not demonstrate DRAM-bandwidth saturation; these data do not establish a single compute-versus-memory bottleneck for those stages.

[Kernel measurements](experiments/tdmpc2/reachv2/2026-10-18-completion/counter_kernels.csv) show why a whole-stage binary label can hide a mixture of kernel bottlenecks. Rollout AI stays close to the ridge across the measured N values; the candidate sweep does not demonstrate a latency crossover into compute or bandwidth saturation.

![Measured roofline and stage positions](experiments/tdmpc2/reachv2/2026-10-18-completion/figure05_roofline.png)

These points use **cold-cache kernel replay**, pairing replay traffic with replay duration; they exclude host gaps and do not automatically describe native execution with warm caches. FLOP counts cover scalar FP32 arithmetic and exclude integer, special-function and tensor operations. A100's workload counter probe failed, so its calibrated roof has no measured workload points and cannot support the same stage classifications. A40 N=1024 counter coverage is partial, as detailed below.

## Shapes and workload

The seed-1 checkpoint processes a 39-value state and produces a 4-value action. The native baseline uses one environment, N=512 candidates, I=6 iterations, H=3 latent transitions, 24 policy proposals, 64 elites, eager execution and strict FP32. All five Q networks execute. Inputs are 64 saved real environment observations; replay timing excludes simulator stepping.

| Region | Measured matrix shapes |
|---|---|
| Encoder | `[1,39] × [39,256]`, then `[1,256] × [256,512]` |
| Policy proposals | Matrix row count 24 |
| Candidate dynamics/reward | `[N,516] × [516,512]`; hidden `[N,512] × [512,512]` |
| Reward output | `[N,512] × [512,101]` |
| Five-network terminal Q | `[5,N,516] × [5,516,512]`, followed by hidden/output layers |

The census records actual strides, dtypes, reductions, top-k and gather sizes. N=256/512/1024 peak allocated memory grows from about **55.24 to 99.03 MB**; resident parameters/buffers occupy **31.45 MB**. The CPU boundary transfers one 156-byte observation to the GPU and one 16-byte action back per call.

## Validation and limits

- **38 CPU tests passed**, including native planner equivalence, stage taxonomy, statistics, profiler construction, counter units/FMA accounting, and per-iteration search-state checks. [Test log](experiments/tdmpc2/reachv2/2026-10-18-completion/cpu-tests.txt).
- **142 completion analysis checks passed**, covering repeated clean/stage timing, boundaries, warmup convergence, census/memory, timeline attribution, matched configurations, and exact values/elites/distributions at every iteration across the N/I configurations. [Validation](experiments/tdmpc2/reachv2/2026-10-18-completion/validation.json).
- The earlier candidate study passed **110 checks**, including **96 native/staged cases** and **1,800 finite clean calls**. [Candidate validation](experiments/tdmpc2/reachv2/2026-10-18-candidates/validation.json).
- The runtime experiment passed exact 64-step action, planner-state and CPU/CUDA RNG comparisons in each independent process. Its task quality is deferred.
- A100 timing/shapes/memory/timelines completed, but its counter probe failed because a **driver profiling resource was unavailable**. A40 reaches 100% kernel-time coverage in all seven groups at N=256/512. At N=1024, rollout coverage is 98.3%, while tail/update/action counters were not reached within the bounded capture. Unmatched families are reported explicitly; cold replay traffic is paired with replay duration. [Coverage](experiments/tdmpc2/reachv2/2026-10-18-completion/counter_coverage.csv).

The completion study verifies 200-call warmup convergence per branch. The older candidate sweep retains its original recorded 20-call warmup. Findings apply to this checkpoint, replay trajectory and GPU/host/software combination. Timeline gaps support investigating runtime overhead but do not alone establish CPU-compute or bandwidth saturation. Unmeasured fusion/custom-hardware speedups remain hypotheses.

## Artifacts and reproduction

| Location | Contents |
|---|---|
| [Main performance report](experiments/tdmpc2/reachv2/2026-10-18-completion/report.md) | Results, nine applicable PNG/PDF figures, source tables and speaker notes; precision/quality Figure 9 deferred |
| [Main manifest](experiments/tdmpc2/reachv2/2026-10-18-completion/manifest.json) | Sources/assets, exact configuration, commands, hardware/software and artifact hashes |
| [Budget](experiments/tdmpc2/reachv2/2026-10-18-completion/budget.csv) | Actual scheduler allocations; includes stopped jobs and out-of-scope work already incurred |
| [Raw completion captures](results/tdmpc2/reachv2/completion/) | Timing, stages, shapes, memory, power, timelines, counters, validation and logs |
| [Candidate study](experiments/tdmpc2/reachv2/2026-10-18-candidates/) | Independent N scaling measurements and original report |
| [Initial baseline](experiments/tdmpc2/reachv2/2026-10-18/) | Preserved original captures/report |
| [Harness instructions](profiling/tdmpc2/reachv2/README.md) | Setup, external checkpoint/input assets, launch commands and boundaries |

With the TD-MPC2 environment activated, regenerate the main report from the repository root:

```bash
python profiling/tdmpc2/reachv2/analyze_completion.py
cd profiling/tdmpc2/reachv2
python -m unittest discover -s profiling/tests -v
```

Analysis uses NumPy/Matplotlib and this deployment's `sacct`/`accounts` commands. GPU reruns need the external checkpoint/replay assets and a compatible CUDA environment. Use fresh output directories. Already collected precision/quality artifacts are retained for provenance and excluded from the main analysis.
