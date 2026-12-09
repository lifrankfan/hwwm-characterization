# Data tables

Paths in `source` fields resolve relative to `docs/results/`, including for files inside this table directory. Stable `dataset_id` values join datasets and metric tables. Missing numeric fields are blank, not zero. CSV files use UTF-8 and LF line endings.

| Table | Grain and use |
| --- | --- |
| [datasets.csv](datasets.csv) | One configuration/capture identity; workload, GPU, N/I/H, precision, boundary, source, and status. |
| [overview.csv](overview.csv) / [latency.csv](latency.csv) | Clean or explicitly qualified block timing; overview joins only native-arm decision energy. |
| [stages.csv](stages.csv) / [graph_stages.csv](graph_stages.csv) | Exclusive stage or native-kernel stage group. `stage_ms / total_ms × 100 = share_pct`; read `denominator_kind`. Graph table is A40/H200 only. |
| [kernel_time_split.csv](kernel_time_split.csv) | One workload/configuration × architectural stage × roofline side. Native kernel ms and percentage of total kernel duration. Corrected vpal2 chart independently reconstructed from kernels/mappings. |
| [profiled_wall_accounting.csv](profiled_wall_accounting.csv) | One profiled trace window per workload. Copies are a subset of `memory_pct_incl_copies`. GPU idle describes unoccupied GPU time, without identifying a CPU cause. |
| [hardware_counters.csv](hardware_counters.csv) | Stage/invocation aggregate replay FLOPs, DRAM, roofline side, calibrated references and coverage. `bound_class=unknown` is retained when saturation is not established. |
| [dino_stage_roofline.csv](dino_stage_roofline.csv) | Full DINO capture stage points; source percentages for compute-side, memory-side, and unclassified native kernel time. |
| [kernel_evidence.csv](kernel_evidence.csv) | Selected terminal-Q extrema, not time fractions or whole-stage labels. |
| [tyler_sweep_acceptance.csv](tyler_sweep_acceptance.csv) | Per-process warmup/drift/completion gates for the five new configurations. A failed gate is a recorded observation, not a validation-script failure. |
| [tyler_counter_coverage.csv](tyler_counter_coverage.csv) | All 25 requested configuration/target captures, including partial workers. Selected/whole-stage native coverage is unavailable without trace export. |
| [tyler_counter_kernels.csv](tyler_counter_kernels.csv) | All exported selected-invocation scalar FP32 kernel metrics, even for incomplete workers. Parent/child targets overlap. |
| [energy.csv](energy.csv) | Per-window or retained-summary GPU energy. Preserve `measurement_kind`, `unit`, `arm`, `case`, coverage, and source. Isolated energy is not additive native attribution. |
| [decision_energy_blocks.csv](decision_energy_blocks.csv) | vpal2 ABBA study, all native/optimized blocks and NVML/sampler measurements; one process per study. |
| [interventions.csv](interventions.csv) | Paired measurements with equivalence checks; separate baseline/optimized latency and, where measured, energy. |
| [memory.csv](memory.csv) | Retained allocator/RSS fields; bytes in CSV. Historical schemas vary. |
| [microbenchmarks.csv](microbenchmarks.csv) | Component-only or historical benchmark results; `duplicate_summary` prevents double-counting. |
| [coverage.csv](coverage.csv) | Branch × workload × GPU evidence availability, including missing H200 cells. |

## Timing domains

1. **Clean latency:** independently measured whole decision, or a labeled native block within a paired energy study. Respect stability flags and repeated-process/block counts.
2. **Instrumented stage wall / CUDA-event intervals:** exclusive stages sum to their own recorded total. They can include synchronization and host-launch gaps. Stage fractions therefore use the matching instrumented denominator.
3. **Native GPU kernel duration:** kernel-time shares exclude host gaps and explicit copies. Counter replay supplies arithmetic intensity; native durations supply weights.
4. **Profiled wall window:** trace-specific kernel + copy + idle accounting, distinct from clean timing. Source databases are linked where available; the new vpal2 wall accounting has exported summaries but no committed raw databases.

Compute-side / memory-side uses scalar FP32 arithmetic intensity against the calibrated ridge, not proof of a saturated compute/memory bottleneck. Missing scalar operations (for example special-function arithmetic), cold replay, selected-invocation scope, and capture overhead limit interpretation. Our classification retains unknown/mixed labels where appropriate and treats transfers separately.

Source discrepancies: the PushT A40 counter-capture `capture-details.txt` records **top-k 30**; the newer high-level README says E8. The configuration register uses the capture capture metadata. The new DINO energy study has an unused `task=cheetah-run` argument; its actual workload metadata identifies **PushT**. Early A100/heuristic chart variants are retained in source capture metadata only and excluded from the corrected primary kernel-time table.
