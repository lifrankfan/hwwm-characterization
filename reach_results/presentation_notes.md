# Reach-v3 DINO-WM characterization notes

Source artifacts: reach_results/raw

Only collected evidence is plotted. Clean timing, instrumented timing and historical results are separate. Missing counters/quality/device comparisons remain unmeasured.

- Observation: clean-0, N=300, I=10, H=5: median 51.8214 s, p95 51.8235 s over 10 calls. Interpretation: this describes repeated planning on the fixed real fixture. Hardware implication/limit: use as latency evidence; it does not identify a compute/bandwidth bottleneck or task quality.
- Observation: clean-1, N=300, I=10, H=5: median 51.8226 s, p95 51.8262 s over 10 calls. Interpretation: this describes repeated planning on the fixed real fixture. Hardware implication/limit: use as latency evidence; it does not identify a compute/bandwidth bottleneck or task quality.
- Observation: clean-2, N=300, I=10, H=5: median 51.8204 s, p95 51.8276 s over 10 calls. Interpretation: this describes repeated planning on the fixed real fixture. Hardware implication/limit: use as latency evidence; it does not identify a compute/bandwidth bottleneck or task quality.
- Observation: counter-input, N=300, I=1, H=5: median 5.3358 s, p95 5.3358 s over 1 calls. Interpretation: this describes repeated planning on the fixed real fixture. Hardware implication/limit: use as latency evidence; it does not identify a compute/bandwidth bottleneck or task quality.
- Observation: scaling, N=150, I=10, H=5: median 25.9346 s, p95 25.9423 s over 10 calls. Interpretation: this describes repeated planning on the fixed real fixture. Hardware implication/limit: use as latency evidence; it does not identify a compute/bandwidth bottleneck or task quality.
- Observation: scaling, N=450, I=10, H=5: median 77.6822 s, p95 77.7027 s over 10 calls. Interpretation: this describes repeated planning on the fixed real fixture. Hardware implication/limit: use as latency evidence; it does not identify a compute/bandwidth bottleneck or task quality.
- Observation: stages, N=300, I=10, H=5: median 51.8010 s, p95 51.8021 s over 10 calls. Interpretation: this describes repeated planning on the fixed real fixture. Hardware implication/limit: use as latency evidence; it does not identify a compute/bandwidth bottleneck or task quality.
- Observation: trace, N=300, I=10, H=5: median 51.8031 s, p95 51.8031 s over 1 calls. Interpretation: this describes repeated planning on the fixed real fixture. Hardware implication/limit: use as latency evidence; it does not identify a compute/bandwidth bottleneck or task quality.
- Observation: Prepare inputs in stages averages 0.001750 s of exclusive instrumented time. Interpretation: attribution is within the separate stage pass. Hardware implication/limit: investigate its shapes and kernels before selecting hardware.
- Observation: Encode goal in stages averages 0.005699 s of exclusive instrumented time. Interpretation: attribution is within the separate stage pass. Hardware implication/limit: investigate its shapes and kernels before selecting hardware.
- Observation: Initialize search in stages averages 0.000136 s of exclusive instrumented time. Interpretation: attribution is within the separate stage pass. Hardware implication/limit: investigate its shapes and kernels before selecting hardware.
- Observation: Sample candidates in stages averages 0.001262 s of exclusive instrumented time. Interpretation: attribution is within the separate stage pass. Hardware implication/limit: investigate its shapes and kernels before selecting hardware.
- Observation: Encode candidate histories in stages averages 5.902880 s of exclusive instrumented time. Interpretation: attribution is within the separate stage pass. Hardware implication/limit: investigate its shapes and kernels before selecting hardware.
- Observation: Predict candidate futures in stages averages 45.825479 s of exclusive instrumented time. Interpretation: attribution is within the separate stage pass. Hardware implication/limit: investigate its shapes and kernels before selecting hardware.
- Observation: Rollout assembly (unresolved split) in stages averages 0.078680 s of exclusive instrumented time. Interpretation: attribution is within the separate stage pass. Hardware implication/limit: investigate its shapes and kernels before selecting hardware.
- Observation: Score and refit in stages averages 0.006129 s of exclusive instrumented time. Interpretation: attribution is within the separate stage pass. Hardware implication/limit: investigate its shapes and kernels before selecting hardware.
- Observation: Return action in stages averages 0.000069 s of exclusive instrumented time. Interpretation: attribution is within the separate stage pass. Hardware implication/limit: investigate its shapes and kernels before selecting hardware.
- Observation: Unattributed host/instrumentation in stages averages 0.002614 s of exclusive instrumented time. Interpretation: attribution is within the separate stage pass. Hardware implication/limit: investigate its shapes and kernels before selecting hardware.

## Timeline, shapes and budget

Observation: the captured census contains 18 matrix-shape rows and 42 distinct ranked kernel names. Interpretation: these describe the captured baseline rather than an isolated batch-one benchmark. Hardware implication and limit: use their duration and shape coverage to select follow-up counters; do not infer a bottleneck from operator names alone.

Observation: scheduler accounting reports 5394 seconds and 1.4983333333333333 physical GPU-hours. Interpretation: this includes allocated setup, tracing, replay and idle time. Hardware implication and limit: compare cost only under the same site charging rule and task-quality requirement.

## Reviewed findings for presentation

Observation: prediction contributes 45.825 s (88.42%) of the instrumented decision, while history encoding contributes 5.903 s (11.39%). Interpretation: prediction is the largest critical-path target under this configuration. Hardware implication and limit: focus on its matrix and attention work, but do not select a compute/bandwidth bottleneck without counter evidence. Source: stage_summary.csv and findings.json.

Observation: the first 8 kernel names account for 95.05% of GPU kernel time. Interpretation: this is a small set for a future counter capture once the driver profiling resource is available. Hardware implication and limit: timeline coverage does not establish FLOP/byte coverage or achieved hardware ceilings. Source: kernel-ranking.csv and counters.log.

Observation: GPU kernels and copies fill 99.841% of the device-activity envelope. Interpretation: most of the apparent kernel-only gaps contain copy work. Hardware implication and limit: evaluate intermediate-copy reduction before blaming host launch latency, while retaining the distinction between envelope utilization and SM occupancy. Source: timeline-summary.json and transfers.csv.

Observation: counter profiling failed with exit 9 because a driver profiling resource was unavailable. Interpretation: all counter-derived metrics and the measured DRAM roofline remain missing. Hardware implication and limit: a later bounded capture requires the resource conflict to be resolved; blindly retrying is not justified. Source: counter-coverage.json.


<!-- RECOVERED AUDIT NOTES -->
## Audit additions — 2026-11-15

**Shapes and work.** Observation: predictor attention is [300,16,588,588], while candidate DINO encodes 900 frames with 197 attention tokens each. Interpretation: batch-one task input still produces large batched GEMMs and materialized attention intermediates. Hardware implication/limit: use shape-specific launch evidence; analytic FLOPs do not identify compute versus bandwidth saturation. Sources: tables/attention-reduction-shapes.csv and tables/analytic-matmul-work.csv.

**Per-stage kernel selection.** Observation: global top-eight coverage is 96.64% in prediction but only 84.59% in history encoding. Interpretation: a global Pareto is insufficient for the plan's per-major-stage coverage target. Hardware implication/limit: select seven history-encoding kernel names and eight prediction names for a future representative capture, with occurrence/shape coverage verified separately. Sources: tables/per-stage-kernel-coverage.csv and tables/per-stage-kernel-ranking.csv.

**Capacity and telemetry.** Observation: model weights occupy 168,717,104 bytes and buffers 8,297,856 bytes; the baseline allocator peak is about 18.296 GiB. Interpretation: resident weights are a small part of the peak, but the remainder cannot be partitioned exactly into activations and workspace from allocator statistics. Hardware implication/limit: respect candidate-dependent capacity without treating allocated bytes as DRAM traffic. Sources: tables/hardware-state.csv, tables/memory.csv and tables/telemetry-summary.csv.

**Recommendation bounds.** Observation: completely eliminating the measured history-encoding group gives an ideal 1.129× speedup ceiling; halving prediction gives 1.793×. Interpretation: prediction has the larger theoretical whole-call opportunity, while reuse still deserves correctness-preserving investigation. Hardware implication/limit: neither change is implemented or quality-validated, so no cheapest or deployable improvement is established. Source: tables/optimization-bounds.csv.

**Quality and limitations.** Observation: the separate N=16/I=2 historical evaluation recovered one success among two completed trials, with a third trial missing. Interpretation: this is censored development context, not a success-rate estimate for N=300/I=10. Hardware implication/limit: require matched paired quality before recommending precision or deployment changes. Source: historical/README.md.
