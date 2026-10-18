# TD-MPC2 Reach-v2 hardware characterization

This branch, `tdmpc2-profiling-mjbove2`, profiles the TD-MPC2 Reach-v2 planner on NVIDIA A100 and A40 GPUs. It includes the profiling harness, raw captures, reproducible analysis scripts, figures, and validation results from October 18, 2026.

The study follows the [four-task characterization plan](docs/profiling/FOUR_TASK_CHARACTERIZATION_AGENT_PLAN.md), scoped to **TD-MPC2 Reach-v2**. Other tasks in that plan were not measured here. See the [detailed results report](experiments/tdmpc2/reachv2/2026-10-18/report.md) for the full analysis.

## Workload and measurement boundary

The baseline uses the seed-1 Reach checkpoint, 64 saved real environment observations, and eager execution (`compile=false`) with strict FP32. Each observation has 39 state values; the planner returns a 4-value action. Planning uses one environment, 512 candidates, 6 iterations, horizon 3, 24 policy proposals, and 64 elites. All five Q networks execute, although two outputs are aggregated.

Clean latency measures **CPU observation → GPU planning → CPU action**, including H2D/D2H transfers. It excludes simulator stepping, NumPy conversion, environment delivery, setup, warmup, validation, and file I/O. Replay calls carry the planner's previous mean after an untimed bootstrap; they are not closed-loop task evaluations.

## Main results

Each GPU has three independent baseline processes with 100 measured calls per process. The latency columns below are averages of the three block percentiles.

| Metric | A100 | A40 |
| --- | ---: | ---: |
| Clean p50 latency | 25.057 ms | 25.753 ms |
| Clean p95 latency | 25.356 ms | 26.031 ms |
| Block p50 range | 24.918–25.241 ms | 25.565–26.013 ms |
| Rollout/scoring share of instrumented stage intervals | 47.0% | 47.3% |
| Peak allocated GPU memory, separate memory pass | 70,393,344 bytes | 70,393,344 bytes |
| GPU energy per decision | 3.489 J | 3.605 J |
| GPU energy above model-resident idle per decision | 1.568 J | 1.401 J |

A40's mean block median is about **2.8% slower** than A100's. At the measured replay latencies and this site's allocation rates, its projected billed cost per decision is **0.514× A100**, excluding allocation startup and idle time. This is a cost candidate, conditional on task-quality validation.

Rollout/scoring is the largest instrumented stage on both devices. Stage instrumentation adds about 5.7–5.8 ms per call; event intervals include launch gaps and must not be treated as clean kernel execution time or divided by clean latency to infer stage shares.

![Exclusive instrumented stage intervals](experiments/tdmpc2/reachv2/2026-10-18/stages.png)

The candidate sweep (`N=256,512,1024`) changes latency little in these captures, while increasing serial iterations from 3 to 12 raises median latency from 13.62 to 46.99 ms on A100 and from 14.22 to 49.74 ms on A40. Each nonbaseline sweep point has one 100-call block. These observations motivate a runtime/dispatch investigation; they do not establish compute or bandwidth saturation.

## Captures and tests completed

- **CPU tests: 36 passed.** Coverage includes native-source planner equivalence on CPU fixtures, stage taxonomy, timing/statistics and analysis, profiler command construction, and power/sweep handling. See the [test log](experiments/tdmpc2/reachv2/2026-10-18/cpu-tests.txt).
- **GPU equivalence: 16 cases passed per device.** Checks cover first-step and warm-start behavior, evaluation and exploration, disabled proposals, and alternate horizons. They compare actions, planner state, intermediate outputs, RNG state, and logical invocation counts.
- **Baseline validation:** all 600 clean baseline calls returned finite actions; stage validation and expected module counts passed; device comparison configurations matched. See [handoff validation](experiments/tdmpc2/reachv2/2026-10-18/handoff_validation.json).
- **Performance captures:** clean baseline and first-step calls, exclusive stages, memory, operator shapes, candidate/iteration sweeps, empirical GEMM/copy calibration, and three power blocks per device completed.
- **Nsight Systems:** 1,364 kernels per device, all mapped to stages. A40's optional stats export hit a timestamp check and was recovered from the exported SQLite file without another GPU run.

Both Slurm jobs completed and released their GPUs. Total allocation was **0.1297 physical GPU-hours**, or **0.0976 account hours** under the site's billing rules. See the [budget ledger](experiments/tdmpc2/reachv2/2026-10-18/budget.csv).

## Limitations

A100's Nsight Compute probe failed because a driver profiling resource was unavailable. A40 captured one concatenation-copy kernel; this is far below the plan's major-stage counter-coverage target. **No neural-kernel or stage DRAM roofline is established.** Timeline busy fractions come from intrusive profiler captures and cannot establish a CPU-compute bottleneck.

Current measurements use one checkpoint and one replay trajectory. Twenty warmups per branch were used, but warmup convergence was not proven. An earlier 10-episode evaluation reported 100% final success, but its checkpoint-hash/precision provenance is insufficient for a matched comparison. **New closed-loop quality, precision-quality tradeoffs, and a validated deployment recommendation remain unmeasured.**

## Files and reproduction

| Location | Contents |
| --- | --- |
| [Detailed report and figures](experiments/tdmpc2/reachv2/2026-10-18/) | Results report, source CSV/JSON tables, PNG/PDF figures, speaker notes, test evidence, and budget |
| [Study manifest](experiments/tdmpc2/reachv2/2026-10-18/manifest.json) | Resolved workload, source/asset hashes, hardware/software metadata, commands, and limitations |
| [Raw A100 captures](results/tdmpc2/reachv2/a100/2026-10-18/) / [raw A40 captures](results/tdmpc2/reachv2/a40/2026-10-18/) | Calls, stages, operator traces, Nsight reports, memory/power data, and process logs |
| [Harness instructions](profiling/tdmpc2/reachv2/README.md) | Environment setup, input paths, Slurm launch commands, and measurement boundaries |
| [TD-MPC2 source](tdmpc2/) | Pinned upstream source submodule |

With the TD-MPC2 Python environment activated, run the CPU tests from the harness directory:

```bash
cd profiling/tdmpc2/reachv2
python -m unittest discover -s profiling/tests -v
```

Regenerate the report and figures from the repository root:

```bash
python profiling/tdmpc2/reachv2/summarize_study.py
```

Analysis requires NumPy and Matplotlib. The summary script also queries this deployment's `accounts` and `sacct` commands for the recorded jobs. GPU reruns require the external checkpoint/replay assets and a compatible CUDA environment; the harness instructions document their paths. Use fresh output directories for new captures.
