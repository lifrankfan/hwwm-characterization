# Speaker notes

A100: rollout and score is the largest stage (13.954 ms, 47.0% of exclusive event intervals). Instrumented calls average 31.965 ms versus 25.991 ms for their clean reference (overhead 5.973 ms). These intervals include launch gaps and do not establish bandwidth or compute saturation. Artifact: /u/czhu3/hwwm-characterization/results/tdmpc2/cheetah/2026-11-18-cheetah-run/baseline/a100/stages.

A40: rollout and score is the largest stage (13.922 ms, 47.3% of exclusive event intervals). Instrumented calls average 31.564 ms versus 25.938 ms for their clean reference (overhead 5.626 ms). These intervals include launch gaps and do not establish bandwidth or compute saturation. Artifact: /u/czhu3/hwwm-characterization/results/tdmpc2/cheetah/2026-11-18-cheetah-run/baseline/a40/stages.

Clean latency: Each baseline uses three independent processes with 100 calls each (latency_blocks.csv). Block variation is observed uncertainty, not a population confidence interval. Device selection remains conditional on task quality and measured energy.

Memory: memory.csv records separate allocator peaks. Allocation measures capacity, not DRAM traffic. Neither bandwidth saturation nor a cache roof can be inferred from these bars.

Timeline and counter evidence are in timeline_summary.csv and counter_probe.json. GEMM dimensions and repetition counts are in gemm_shapes.csv.
