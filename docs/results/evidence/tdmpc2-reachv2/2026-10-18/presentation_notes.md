# Speaker notes

A100: rollout and score is the largest stage (13.385 ms, 47.0% of exclusive event intervals). Instrumented calls average 30.592 ms versus 24.890 ms for their clean reference (overhead 5.702 ms). These intervals include launch gaps and do not establish bandwidth or compute saturation. Artifact: results/tdmpc2/reachv2/a100/2026-10-18/stages/.

A40: rollout and score is the largest stage (13.908 ms, 47.3% of exclusive event intervals). Instrumented calls average 31.633 ms versus 25.833 ms for their clean reference (overhead 5.800 ms). These intervals include launch gaps and do not establish bandwidth or compute saturation. Artifact: results/tdmpc2/reachv2/a40/2026-10-18/stages/.

Clean latency: Each baseline uses three independent processes with 100 calls each (latency_blocks.csv). Block variation is observed uncertainty, not a population confidence interval. Device selection remains conditional on task quality and measured energy.

Memory: memory.csv records separate allocator peaks. Allocation measures capacity, not DRAM traffic. Neither bandwidth saturation nor a cache roof can be inferred from these bars.

Timeline: Both devices launch 1,364 kernels with zero unmapped kernels (timeline_summary.csv). Busy fractions are only 24.3% and 20.6% in the intrusive captures, so examine launch/dependency gaps while acknowledging profiler perturbation. Test runtime/fusion changes before extrapolating an accelerator advantage.

Shapes: Encoding uses GEMV-shaped M=1, proposals M=24, and candidates M=512 (gemm_shapes.csv). Batch-dependent parallelism makes one peak-throughput number insufficient. Representative small-shape calibration complements the large GEMM ceiling but does not determine a workload roofline.

Counters: One A40 concatenation kernel was captured; A100 counters hit a driver-resource conflict (counter_probe.json and raw logs). This cannot characterize major-stage DRAM traffic. Keep roofline and bandwidth-saturation claims pending.
