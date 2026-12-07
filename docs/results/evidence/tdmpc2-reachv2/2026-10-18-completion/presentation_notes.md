# Presentation notes

Figure 1 (figure01_workloads.csv): Reach-v2 takes 39 state values and returns four actions, with N=256/512/1024 and I=3/6/12 varied separately. This is one requested workload from the four-task template. Comparisons do not establish other tasks’ behavior.

Figure 2 (stage_blocks.csv, latency_blocks.csv): Rollout and tail take 79.7% of A40 stage intervals, while clean medians are 25.093 ms on A100 and 25.488 ms on A40. These repeated neural paths dominate the measured stage breakdown. Event shares include gaps/instrumentation and are separate from clean timing.

Figure 3 (figure03_kernel_mix.csv, useful_gemm_work.csv): Encoder, proposals and candidates have matrix row counts 1, 24 and 256/512/1024, with five Q networks. These shapes explain distinct matrix-utilization regimes. Hardware decisions require actual layouts and time shares rather than parameter count alone.

Figure 4 (timeline_events.csv, timeline_gaps.csv): A40 has 8.832 ms kernel-busy per profiled N=512 call. Launch timing exposes gaps between repeated small operations. Runtime overhead is a candidate, but intrusive traces alone do not prove CPU-compute saturation.

Figure 5 (roofs.csv, counter_stage_aggregates.csv, counter_coverage.csv): Empirical strict-FP32 ceilings accompany A40 instruction/DRAM counter points. Replay duration and traffic are paired and coverage is explicit. Missing A100 counters and uncovered families limit resource attribution.

Figure 6 (latency_blocks.csv and candidate study): A40 medians rise from 14.232 to 48.563 ms at I=3 and I=12. Iterations repeat dependent work while N scaling improves parallelism over the tested range. This is a latency result with task quality deferred.

Figure 7 (capacity.csv, counter_stage_aggregates.csv): N=256/512/1024 have separate capacity and covered-traffic measurements. Allocator growth and DRAM/L2 traffic answer different questions. Reserved memory is not live tensor size, and uncovered traffic remains unknown.

Figure 8 (stage_blocks.csv, latency_blocks.csv, energy.csv): The A40/A100 clean-latency ratio is 1.016 and projected account-cost ratio is 0.508. Stage and energy measurements describe the observed GPU/host/software pairs. Cost excludes startup/idle and task quality is deferred.

Figure 10 (recommendations.csv): Two GPUs and one runtime modification have direct timing evidence, retaining all five Q networks. Prioritize measured runtime and dominant-stage paths before projecting hardware benefits. Fusion/custom-device performance and task quality remain unmeasured.

Figure 9 is deferred at the user’s request.
