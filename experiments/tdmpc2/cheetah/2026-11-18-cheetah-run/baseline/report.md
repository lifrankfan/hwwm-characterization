# TD-MPC2 Cheetah Run characterization

Eager strict FP32, N=512, I=6, H=3, 24 proposals, 64 elites. One environment; state 17 → action 6.

## Clean deployment-adjacent latency

| GPU | Independent blocks | Mean block p50 (ms) | Block p50 range (ms) | Mean block p95 (ms) |
|---|---:|---:|---:|---:|
| A100 | 3 × 100 | 25.665 | 25.453–26.055 | 25.891 |
| A40 | 3 × 100 | 26.044 | 25.848–26.223 | 26.319 |

Clean timing includes H2D and D2H, excludes simulator and NumPy delivery. First-step measurements are warm first-step calls, not process startup. Per-process startup records are in `cold_start.json`.

## Stage evidence

A100: rollout and score is the largest stage (13.954 ms, 47.0% of exclusive event intervals). Instrumented calls average 31.965 ms versus 25.991 ms for their clean reference (overhead 5.973 ms). These intervals include launch gaps and do not establish bandwidth or compute saturation.

A40: rollout and score is the largest stage (13.922 ms, 47.3% of exclusive event intervals). Instrumented calls average 31.564 ms versus 25.938 ms for their clean reference (overhead 5.626 ms). These intervals include launch gaps and do not establish bandwidth or compute saturation.

## Interpretation and limits

Prioritize profiling the largest stage and its candidate-batch matrix operations before selecting specialized hardware. Encoder batch is 1, proposal batch is 24, and candidate batch is 512. All five Q networks execute even though two outputs are aggregated. GPU equivalence checks cover first-step/warm-start and evaluation/exploration branches, including no-proposal and alternate-horizon cases.

Hardware-counter and timeline status are in `capture_status.csv`; missing traffic is null, never zero. `calibrate/roofs.json` provides empirical strict-FP32 GEMM and streaming-copy ceilings, but a planner roofline needs compatible measured DRAM bytes. No precision-quality tradeoff or matched-quality device recommendation is established.

## Files

`manifest.json` contains resolved inputs, source/artifact hashes, device/software metadata, exact command locations, and limitations. `latency_blocks.csv`, `stage_summary.csv`, `memory.csv`, `scaling.csv`, and `calls.jsonl` are figure sources. PNG/PDF figures and `presentation_notes.md` accompany this report. Raw traces remain under `results/tdmpc2/cheetah/`.

## Timeline and counter evidence

A100: 1364 kernels, 0 unmapped; kernel union 9.945 ms over a 41.525 ms first-to-last kernel span (23.9% busy). This is an intrusive capture, substantially slower than clean calls; the gaps motivate a runtime/dispatch experiment but do not prove a CPU-compute bottleneck.

A40: 1364 kernels, 0 unmapped; kernel union 8.818 ms over a 44.037 ms first-to-last kernel span (20.0% busy). This is an intrusive capture, substantially slower than clean calls; the gaps motivate a runtime/dispatch experiment but do not prove a CPU-compute bottleneck.

A100 bounded counter probe: failed. Profiler subprocess exited 9; see profiler_stderr.log.

A40 bounded counter probe: complete. See counter_probe.json for coverage.

## Energy and allocation cost

A100: 3.149 GPU J/decision, 1.360 J above model-resident idle, from 3 independently integrated power blocks. Sensor resolution and GPU-only scope limit interpretation.

A40: 3.493 GPU J/decision, 1.348 J above model-resident idle, from 3 independently integrated power blocks. Sensor resolution and GPU-only scope limit interpretation.

Allocated usage: 0.1392 physical GPU-hours; 0.1051 account hours from Slurm AllocTRES billing. See `budget.csv` for actual job states and elapsed times.

