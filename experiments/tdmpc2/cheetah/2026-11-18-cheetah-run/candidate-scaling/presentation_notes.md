# Presentation notes

Clean scaling (clean_scaling.png; latency_blocks.csv): Mean block medians span 24.755–25.040 ms on A100 and 25.590–25.700 ms on A40 across N=256,512,1024. Quadrupling candidate count approximately quadruples candidate throughput at these tested sizes. This supports investigating fixed runtime costs, but three block ranges do not establish a population confidence interval or quality benefit.

Stage scaling (stage_scaling.png and stage_ranges.png; stage_blocks.csv): Rollout/scoring plus tail estimation occupy 79.5–81.2% of exclusive event intervals. Tail event time rises modestly at N=1024 while rollout event time remains similar. Optimize and profile those two paths first, accounting for roughly 5.5–6.0 ms of stage instrumentation overhead.

Timeline scaling (timeline_scaling.png; timeline_calls.csv and kernel_mix.csv): Kernel-busy time rises from 10.151 to 14.064 ms on A100 and 6.833 to 14.178 ms on A40, while profiler spans remain near 41–43 ms. Larger matrices increase device work without proportionally increasing elapsed execution. Runtime/launch/dependency gaps are a supported investigation target; these intrusive captures do not prove a CPU-compute bottleneck.

Shapes (gemm_shapes.csv): Candidate input layers use [N,518] by [518,512] at all three observed N values, and Q evaluates five networks. Native invocation counts stay fixed while backend GEMM and split-K launches change. Hardware analysis must use the actual dispatch and shapes, not only model size or a single peak-throughput number.
