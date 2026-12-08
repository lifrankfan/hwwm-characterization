# A40 and H200 consolidated results

Our collection covers measurements from October through December 2026.

We consolidate measurements from five project branches. **A40/H200 coverage varies by workload and source.** Missing measurements remain NA. Our H200 results come from the architecture branch's raw platform-study captures, retained under the model/workload evidence folders and checked against its archived report.

| Analysis file | Contents |
| --- | --- |
| [tables/graph_stages.csv](tables/graph_stages.csv) | Flat A40/H200 stage data: model, task, GPU, configuration, stage ms, compatible total ms, share, bound evidence, and source. No join required. |
| [tables/overview.csv](tables/overview.csv) | All retained planner latency configurations, with GPU/scope fields. |
| [tables/coverage.csv](tables/coverage.csv) | Branch × workload × GPU availability, including missing cells. |
| [A100_REFERENCE.md](A100_REFERENCE.md) | A100 tables, kept separate from the primary analysis. |
| [tables/datasets.csv](tables/datasets.csv) | Full identities, precision, horizon semantics, measurement boundaries, and sources. |

## Contents

- [A40 stage characterization](#a40-stage-characterization)

- [Coverage](#coverage)
- [Whole-decision overview](#whole-decision-overview)
- [Configuration register](#configuration-register)
- [Stage latency and shares](#stage-latency-and-shares)
- [Hardware counters](#hardware-counters)
- [GPU energy](#gpu-energy)
- [Measured interventions](#measured-interventions)
- [Memory](#memory)
- [Component-only measurements](#component-only-measurements)
- [Source inventory and gaps](#source-inventory-and-gaps)

## A40 stage characterization

Our A40 characterization combines the DINO-WM and TD-MPC2 kernel-time measurements with the Reach-v3 scaling study and paired energy experiments. H200 stage shares exist only for the architecture PushT/cheetah-run captures; H200 counters and energy remain unavailable. Original repositories and measurement branches are credited in [References](../../REFERENCES.md).

### Compute-side and memory-side GPU time

These are measured native kernel time splits by **roofline side**, using scalar-FP32 counters and cold-replay DRAM traffic. They do not establish that every kernel saturates compute or memory. Zero rows for DINO reward/value/policy heads mean those components are absent from this workload.

| Model / configuration | Stage | Compute-side ms | Memory-side ms | Share of GPU kernel time % |
| --- | --- | --- | --- | --- |
| DINO-WM · PushT (N64 · I3 · H3) | Encoder | 93.8376 | 74.3560 | 11.033 |
| DINO-WM · PushT (N64 · I3 · H3) | Dynamics / predictor | 631.0297 | 724.7470 | 88.935 |
| DINO-WM · PushT (N64 · I3 · H3) | Reward + value heads | 0.0000 | 0.0000 | 0.000 |
| DINO-WM · PushT (N64 · I3 · H3) | Policy prior | 0.0000 | 0.0000 | 0.000 |
| DINO-WM · PushT (N64 · I3 · H3) | Planner overhead | 0.0000 | 0.4813 | 0.032 |
| DINO-WM · Reach-v3 (N64 · I3 · H3) | Encoder | 265.0274 | 208.7000 | 17.115 |
| DINO-WM · Reach-v3 (N64 · I3 · H3) | Dynamics / predictor | 1000.3062 | 1293.0919 | 82.858 |
| DINO-WM · Reach-v3 (N64 · I3 · H3) | Reward + value heads | 0.0000 | 0.0000 | 0.000 |
| DINO-WM · Reach-v3 (N64 · I3 · H3) | Policy prior | 0.0000 | 0.0000 | 0.000 |
| DINO-WM · Reach-v3 (N64 · I3 · H3) | Planner overhead | 0.0000 | 0.7523 | 0.027 |
| TD-MPC2 · Reach-v2 (N512 · I6 · H3) | Encoder | 0.0000 | 0.0173 | 0.196 |
| TD-MPC2 · Reach-v2 (N512 · I6 · H3) | Dynamics / predictor | 1.6177 | 0.6465 | 25.636 |
| TD-MPC2 · Reach-v2 (N512 · I6 · H3) | Reward + value heads | 2.2404 | 2.5920 | 54.713 |
| TD-MPC2 · Reach-v2 (N512 · I6 · H3) | Policy prior | 0.3536 | 0.7126 | 12.072 |
| TD-MPC2 · Reach-v2 (N512 · I6 · H3) | Planner overhead | 0.0117 | 0.6404 | 7.383 |
| TD-MPC2 · Cheetah-run (N512 · I6 · H3) | Encoder | 0.0000 | 0.0172 | 0.194 |
| TD-MPC2 · Cheetah-run (N512 · I6 · H3) | Dynamics / predictor | 1.6254 | 0.6400 | 25.585 |
| TD-MPC2 · Cheetah-run (N512 · I6 · H3) | Reward + value heads | 2.2583 | 2.5852 | 54.702 |
| TD-MPC2 · Cheetah-run (N512 · I6 · H3) | Policy prior | 0.3590 | 0.7220 | 12.209 |
| TD-MPC2 · Cheetah-run (N512 · I6 · H3) | Planner overhead | 0.0117 | 0.6356 | 7.310 |

[Flat graph data](tables/kernel_time_split.csv). Native GPU kernel time excludes host gaps and copies. DINO full captures: [stage rooflines](tables/dino_stage_roofline.csv). Earlier selected-invocation evidence remains separate; it does not limit the coverage of the full-decision captures.

### Profiled wall-window accounting

| Model / configuration | Trace wall ms | Compute-side % | Memory-side including copies % | Copies % (subset) | GPU idle % |
| --- | --- | --- | --- | --- | --- |
| DINO-WM · PushT (N64 · I3 · H3) | 1790.919 | 40.475 | 52.539 | 7.892 | 6.987 |
| DINO-WM · Reach-v3 (N64 · I3 · H3) | 3049.969 | 41.487 | 58.170 | 8.905 | 0.344 |
| TD-MPC2 · Reach-v2 (N512 · I6 · H3) | 42.993 | 9.823 | 10.883 | 0.163 | 79.294 |
| TD-MPC2 · Cheetah-run (N512 · I6 · H3) | 43.685 | 9.739 | 10.690 | 0.160 | 79.571 |

These windows come from profiler traces and differ from clean and synchronized-stage timing. Copy percentages are already included in the memory-side column. GPU idle does not identify a CPU bottleneck. Raw profiler databases were not committed upstream; these values are source-reported with arithmetic checks. [Data and limitations](tables/profiled_wall_accounting.csv).

### Reach-v3 five-configuration sweep

| Dataset | Observed clean ms | Stable blocks / 3 | Complete stage calls | Completed counter workers / 5 |
| --- | --- | --- | --- | --- |
| tyler-a40-dec04-n64-i3 | 3075.330 | 0 | 3 | 5 |
| tyler-a40-dec04-n16-i3 | 795.791 | 3 | 3 | 5 |
| tyler-a40-dec04-n64-i1 | 1030.756 | 3 | 3 | 5 |
| tyler-a40-dec04-n256-i3 | 12399.913 | 0 | 3 | 2 |
| tyler-a40-dec04-n64-i6 | 6201.807 | 0 | 3 | 5 |

Unconverged blocks remain descriptive. Six measured calls per process do not establish reliable tail latency. Selected-invocation counters are retained even when workers time out; native time coverage is unknown without the binary trace export. [Acceptance](tables/tyler_sweep_acceptance.csv) · [Counter coverage](tables/tyler_counter_coverage.csv) · [Per-kernel metrics](tables/tyler_counter_kernels.csv).

### Decision and isolated energy

We measure paired native/optimized NVML decision energy for TD-MPC2 N64/I3/H5 and N512/I6/H3, and DINO-WM PushT N64/I3/H5. The DINO task is established by workload metadata; its unused `task=cheetah-run` argument is overridden. Repeated blocks share one process. [All block values](tables/decision_energy_blocks.csv), [energy](tables/energy.csv), and [interventions](tables/interventions.csv) retain both arms and idle-subtracted values separately. Isolated cheetah stage bundles at N64/I3/H5 and N1024/I6/H3 are included; they must not be summed into native decision energy.

Our models and methods: [upstream repositories, citations, and licenses](../../REFERENCES.md).

## Coverage

| Branch | Workload | A40 | H200 | A100 reference |
| --- | --- | --- | --- | --- |
| mjbove2 | TD-MPC2 / Reach-v2 | Planner measurements | Pending; no measurements | Planner measurements |
| tdmpc2-profiling-cyz4 | TD-MPC2 / cheetah-run | Planner measurements | Not found | Planner measurements |
| architecture-lifan3 | TD-MPC2 / cheetah-run | Planner measurements | Planner measurements | Not found |
| architecture-lifan3 | DINO-WM / PushT | Planner measurements | Planner measurements | Not found |
| tyler | DINO-WM / Reach-v3 | Planner measurements | Not found | Planner measurements |
| vpal2 | DINO-WM / PushT | Planner measurements | Not found | Planner measurements |
| vpal2 | DINO-WM / Reach-v3 | Counter / energy evidence | Not found | Not found |
| vpal2 | TD-MPC2 / cheetah-run | Planner measurements | Not found | Component only |

| Measurement rule | Convention |
| --- | --- |
| Stage share | `100 × stage_ms / total_ms`, using the matching instrumented total. It is not a decomposition of separately measured clean latency. |
| Bound class | `mixed`, `unknown`, or `not_applicable` for whole stages where a single compute/memory limit is not established. Selected-kernel evidence is tabulated separately. |
| Roofline side | Position relative to calibrated arithmetic-intensity ridge; not proof of saturation. |
| NA | Missing or inapplicable, never measured zero. CSV uses blank cells. |
| Units | Latency in ms; energy in GPU joules; memory tables in MiB (2²⁰ bytes), CSV in bytes. |
| Repeats | Independent processes differ from repeated calls/windows in one process. |
| Horizon | TD: latent transitions. Tyler Reach: additional future controls. Architecture PushT: total supplied action chunks with 3 history frames. |
| Cross-study pooling | Keep branch/checkpoint/input/precision/endpoint identities separate, even when N/I/H match. |

## Whole-decision overview

Latency is the mean of process-block medians unless specified otherwise. Rows marked descriptive failed stability gates; paired energy-study rows use repeated native blocks within one process. Energy is shown only when measured for that exact dataset. An isolated component is not a planner decision.

### A40 overview

| Dataset | Task | N | I | H | Clean ms | p95 ms | GPU J/decision | Processes | Calls | Acceptance / timing status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [td-reach-a40-n1024-i6-h3](#td-reach-a40-n1024-i6-h3) | Reach-v2 | 1024 | 6 | 3 | 25.700002 | 26.012751 | NA | 3 | 300 | measured |
| [td-reach-a40-n256-i6-h3](#td-reach-a40-n256-i6-h3) | Reach-v2 | 256 | 6 | 3 | 25.590163 | 25.832984 | NA | 3 | 300 | measured |
| [td-reach-a40-n512-i12-h3](#td-reach-a40-n512-i12-h3) | Reach-v2 | 512 | 12 | 3 | 48.562867 | 48.949483 | NA | 3 | 300 | measured |
| [td-reach-a40-n512-i3-h3](#td-reach-a40-n512-i3-h3) | Reach-v2 | 512 | 3 | 3 | 14.2318 | 14.452896 | NA | 3 | 300 | measured |
| [td-reach-a40-n512-i6-h3](#td-reach-a40-n512-i6-h3) | Reach-v2 | 512 | 6 | 3 | 25.487606 | 25.804022 | 3.737916 | 3 | 300 | measured |
| [td-candidate-control-a40-n512](#td-candidate-control-a40-n512) | Reach-v2 | 512 | 6 | 3 | 25.692198 | 25.953436 | NA | 3 | 300 | measured |
| [cyz4-cheetah-a40-n1024-i6-h3](#cyz4-cheetah-a40-n1024-i6-h3) | cheetah-run | 1024 | 6 | 3 | 25.741244 | 26.007012 | NA | 3 | 300 | measured |
| [cyz4-cheetah-a40-n256-i6-h3](#cyz4-cheetah-a40-n256-i6-h3) | cheetah-run | 256 | 6 | 3 | 25.36741 | 25.621299 | NA | 3 | 300 | measured |
| [cyz4-cheetah-a40-n512-i12-h3](#cyz4-cheetah-a40-n512-i12-h3) | cheetah-run | 512 | 12 | 3 | 49.19512 | 49.622148 | NA | 3 | 300 | measured |
| [cyz4-cheetah-a40-n512-i3-h3](#cyz4-cheetah-a40-n512-i3-h3) | cheetah-run | 512 | 3 | 3 | 14.340533 | 14.55135 | NA | 3 | 300 | measured |
| [cyz4-cheetah-a40-n512-i6-h3](#cyz4-cheetah-a40-n512-i6-h3) | cheetah-run | 512 | 6 | 3 | 25.713347 | 26.024369 | 3.579995 | 3 | 300 | measured |
| [cyz4-candidate-control-a40-n512](#cyz4-candidate-control-a40-n512) | cheetah-run | 512 | 6 | 3 | 25.920818 | 26.142518 | NA | 3 | 300 | measured |
| [tyler-a40-nov17-comparison](#tyler-a40-nov17-comparison) | Reach-v3 | 64 | 3 | 3 | 3082.412925 | 3086.766233 | NA | 3 | 30 | warmup/drift/replay/source checks passed |
| tyler-a40-nov17-candidates16 | Reach-v3 | 16 | 3 | 3 | 797.617941 | 798.503043 | NA | 3 | 30 | warmup/drift/replay/source checks passed |
| tyler-a40-nov17-candidates256 | Reach-v3 | 256 | 3 | 3 | 12422.853459 | 12450.685263 | NA | 3 | 30 | warmup/drift/replay/source checks passed |
| tyler-a40-nov17-iterations1 | Reach-v3 | 64 | 1 | 3 | 1041.407402 | 1043.051827 | NA | 3 | 30 | warmup/drift/replay/source checks passed |
| tyler-a40-nov17-iterations6 | Reach-v3 | 64 | 6 | 3 | 6216.793617 | 6226.677308 | NA | 3 | 30 | warmup/drift/replay/source checks passed |
| [tyler-a40-nov17-native](#tyler-a40-nov17-native) | Reach-v3 | 300 | 10 | 5 | 76016.784463 | 76335.198725 | 21751.800918 | 1 | 10 | warmup/drift/replay/source checks passed |
| [tyler-a40-dec01-comparison](#tyler-a40-dec01-comparison) | Reach-v3 | 64 | 3 | 3 | 3051.552158 | 3054.497062 | 893.652656 | 3 | 30 | warmup/drift/replay/source checks passed |
| [arch-dino-a40-baseline](#arch-dino-a40-baseline) | PushT | 64 | 3 | 5 | 3071.084981 | 3081.188176 | NA | 3 | 90 | all warmups converged |
| [arch-td-a40-baseline](#arch-td-a40-baseline) | cheetah-run | 64 | 3 | 5 | 17.560139 | 17.800879 | NA | 3 | 90 | all warmups converged |
| [arch-td-a40-grid-n1024-i3-h5](#arch-td-a40-grid-n1024-i3-h5) | cheetah-run | 1024 | 3 | 5 | 17.340493 | 17.55938 | NA | 3 | 90 | all warmups converged |
| [arch-td-a40-grid-n64-i6-h5](#arch-td-a40-grid-n64-i6-h5) | cheetah-run | 64 | 6 | 5 | 31.274842 | 31.609424 | NA | 3 | 90 | all warmups converged |
| [arch-dino-a40-grid-n16-i3-h5](#arch-dino-a40-grid-n16-i3-h5) | PushT | 16 | 3 | 5 | 786.93011 | 787.805562 | NA | 3 | 90 | all warmups converged |
| [arch-dino-a40-grid-n64-i6-h5](#arch-dino-a40-grid-n64-i6-h5) | PushT | 64 | 6 | 5 | 6107.666976 | 6126.234258 | NA | 3 | 90 | all warmups converged |
| [tyler-a40-dec04-n64-i3](#tyler-a40-dec04-n64-i3) | Reach-v3 | 64 | 3 | 3 | 3075.330473 | NA | 900.249801 | 3 | 18 | 0/3 stable blocks; descriptive only |
| [tyler-a40-dec04-n16-i3](#tyler-a40-dec04-n16-i3) | Reach-v3 | 16 | 3 | 3 | 795.790517 | NA | 235.896186 | 3 | 18 | 3/3 stable blocks |
| [tyler-a40-dec04-n64-i1](#tyler-a40-dec04-n64-i1) | Reach-v3 | 64 | 1 | 3 | 1030.756353 | NA | 299.944235 | 3 | 18 | 3/3 stable blocks |
| [tyler-a40-dec04-n256-i3](#tyler-a40-dec04-n256-i3) | Reach-v3 | 256 | 3 | 3 | 12399.912709 | NA | 3573.100786 | 3 | 18 | 0/3 stable blocks; descriptive only |
| [tyler-a40-dec04-n64-i6](#tyler-a40-dec04-n64-i6) | Reach-v3 | 64 | 6 | 3 | 6201.806574 | NA | 1795.630104 | 3 | 18 | 0/3 stable blocks; descriptive only |
| vpal-dec03-energy-dino-a40-n64-first_step | PushT | 64 | 3 | 5 | 3045.808699 | NA | 882.2128 | 1 | 30 | paired energy-study timing |
| vpal-dec03-energy-dino-a40-n64-warm_start | PushT | 64 | 3 | 5 | 3051.29076 | NA | 886.798333 | 1 | 30 | paired energy-study timing |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-first_step | cheetah-run | 512 | 6 | 3 | 23.746207 | NA | 3.347056 | 1 | 1255 | paired energy-study timing |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-warm_start | cheetah-run | 512 | 6 | 3 | 23.79975 | NA | 3.370229 | 1 | 1252 | paired energy-study timing |
| vpal-dec03-energy-tdmpc2-a40-n64-first_step | cheetah-run | 64 | 3 | 5 | 18.078917 | NA | 1.66426 | 1 | 1646 | paired energy-study timing |
| vpal-dec03-energy-tdmpc2-a40-n64-warm_start | cheetah-run | 64 | 3 | 5 | 17.976745 | NA | 1.678366 | 1 | 1654 | paired energy-study timing |

### H200 overview

| Dataset | Task | N | I | H | Clean ms | p95 ms | GPU J/decision | Processes | Calls | Acceptance / timing status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [arch-dino-h200-baseline](#arch-dino-h200-baseline) | PushT | 64 | 3 | 5 | 840.029356 | 841.210938 | NA | 3 | 90 | all warmups converged |
| [arch-td-h200-baseline](#arch-td-h200-baseline) | cheetah-run | 64 | 3 | 5 | 9.734627 | 10.75226 | NA | 3 | 90 | all warmups converged |
| [arch-dino-h200-grid-n16-i3-h5](#arch-dino-h200-grid-n16-i3-h5) | PushT | 16 | 3 | 5 | 224.559718 | 224.918186 | NA | 3 | 90 | all warmups converged |
| [arch-dino-h200-grid-n64-i3-h5](#arch-dino-h200-grid-n64-i3-h5) | PushT | 64 | 3 | 5 | 849.626332 | 850.954553 | NA | 3 | 90 | all warmups converged |
| [arch-dino-h200-grid-n256-i3-h5](#arch-dino-h200-grid-n256-i3-h5) | PushT | 256 | 3 | 5 | 3296.775991 | 3299.306632 | NA | 3 | 90 | all warmups converged |
| [arch-dino-h200-grid-n64-i3-h3](#arch-dino-h200-grid-n64-i3-h3) | PushT | 64 | 3 | 3 | 396.21965 | 397.405273 | NA | 3 | 90 | all warmups converged |
| [arch-dino-h200-grid-n64-i3-h7](#arch-dino-h200-grid-n64-i3-h7) | PushT | 64 | 3 | 7 | 1305.642082 | 1307.12689 | NA | 3 | 90 | all warmups converged |
| [arch-dino-h200-grid-n64-i1-h5](#arch-dino-h200-grid-n64-i1-h5) | PushT | 64 | 1 | 5 | 285.516507 | 291.736245 | NA | 3 | 90 | all warmups converged |
| [arch-dino-h200-grid-n64-i6-h5](#arch-dino-h200-grid-n64-i6-h5) | PushT | 64 | 6 | 5 | 1697.153701 | 1698.485635 | NA | 3 | 90 | all warmups converged |
| [arch-td-h200-grid-n64-i3-h5](#arch-td-h200-grid-n64-i3-h5) | cheetah-run | 64 | 3 | 5 | 11.274813 | 11.992161 | NA | 3 | 300 | all warmups converged |
| [arch-td-h200-grid-n256-i3-h5](#arch-td-h200-grid-n256-i3-h5) | cheetah-run | 256 | 3 | 5 | 12.038036 | 12.661685 | NA | 3 | 300 | all warmups converged |
| [arch-td-h200-grid-n1024-i3-h5](#arch-td-h200-grid-n1024-i3-h5) | cheetah-run | 1024 | 3 | 5 | 11.365821 | 12.245371 | NA | 3 | 300 | all warmups converged |
| [arch-td-h200-grid-n64-i3-h3](#arch-td-h200-grid-n64-i3-h3) | cheetah-run | 64 | 3 | 3 | 8.4507 | 8.943869 | NA | 3 | 300 | all warmups converged |
| [arch-td-h200-grid-n64-i3-h7](#arch-td-h200-grid-n64-i3-h7) | cheetah-run | 64 | 3 | 7 | 13.714029 | 14.532029 | NA | 3 | 300 | all warmups converged |
| [arch-td-h200-grid-n64-i1-h5](#arch-td-h200-grid-n64-i1-h5) | cheetah-run | 64 | 1 | 5 | 5.545216 | 5.917233 | NA | 3 | 300 | descriptive; warmup gate failed |
| [arch-td-h200-grid-n64-i6-h5](#arch-td-h200-grid-n64-i6-h5) | cheetah-run | 64 | 6 | 5 | 20.023661 | 21.057 | NA | 3 | 300 | all warmups converged |
| [arch-td-h200-orig30-n64-i3-h5](#arch-td-h200-orig30-n64-i3-h5) | cheetah-run | 64 | 3 | 5 | 10.554457 | 11.73453 | NA | 3 | 90 | all warmups converged |
| [arch-td-h200-orig30-n256-i3-h5](#arch-td-h200-orig30-n256-i3-h5) | cheetah-run | 256 | 3 | 5 | 10.377337 | 11.882392 | NA | 3 | 90 | all warmups converged |
| [arch-td-h200-orig30-n1024-i3-h5](#arch-td-h200-orig30-n1024-i3-h5) | cheetah-run | 1024 | 3 | 5 | 10.645176 | 11.339824 | NA | 3 | 90 | all warmups converged |
| [arch-td-h200-orig30-n64-i3-h3](#arch-td-h200-orig30-n64-i3-h3) | cheetah-run | 64 | 3 | 3 | 8.729485 | 8.933706 | NA | 3 | 90 | all warmups converged |
| [arch-td-h200-orig30-n64-i3-h7](#arch-td-h200-orig30-n64-i3-h7) | cheetah-run | 64 | 3 | 7 | 12.314414 | 14.322825 | NA | 3 | 90 | all warmups converged |
| [arch-td-h200-orig30-n64-i1-h5](#arch-td-h200-orig30-n64-i1-h5) | cheetah-run | 64 | 1 | 5 | 5.297699 | 5.440699 | NA | 3 | 90 | all warmups converged |
| [arch-td-h200-orig30-n64-i6-h5](#arch-td-h200-orig30-n64-i6-h5) | cheetah-run | 64 | 6 | 5 | 18.676477 | 20.664419 | NA | 3 | 90 | descriptive; warmup gate failed |
| [arch-td-h200-diag300-n64-i3-h5](#arch-td-h200-diag300-n64-i3-h5) | cheetah-run | 64 | 3 | 5 | 9.351227 | 10.334131 | NA | 3 | 900 | all warmups converged |
| [arch-td-h200-diag300-n256-i3-h5](#arch-td-h200-diag300-n256-i3-h5) | cheetah-run | 256 | 3 | 5 | 10.160018 | 11.582434 | NA | 3 | 900 | all warmups converged |
| [arch-td-h200-diag300-n1024-i3-h5](#arch-td-h200-diag300-n1024-i3-h5) | cheetah-run | 1024 | 3 | 5 | 10.253962 | 11.725429 | NA | 3 | 900 | all warmups converged |
| [arch-td-h200-diag300-n64-i3-h3](#arch-td-h200-diag300-n64-i3-h3) | cheetah-run | 64 | 3 | 3 | 7.666795 | 8.724723 | NA | 3 | 900 | all warmups converged |
| [arch-td-h200-diag300-n64-i3-h7](#arch-td-h200-diag300-n64-i3-h7) | cheetah-run | 64 | 3 | 7 | 12.969281 | 14.311777 | NA | 3 | 900 | all warmups converged |
| [arch-td-h200-diag300-n64-i1-h5](#arch-td-h200-diag300-n64-i1-h5) | cheetah-run | 64 | 1 | 5 | 5.065066 | 5.494144 | NA | 3 | 900 | descriptive; warmup gate failed |
| [arch-td-h200-diag300-n64-i6-h5](#arch-td-h200-diag300-n64-i6-h5) | cheetah-run | 64 | 6 | 5 | 17.881542 | 20.269892 | NA | 3 | 900 | all warmups converged |

H200 rows come from raw architecture captures. Three TD eager grids are kept separate (`orig30`, 100-call `grid`, and 300-call `diag300`); they have documented measured-window stationarity failures and are not a fully validated stable scaling curve. Stage shares come from one instrumented process per configuration. No H200 decision or stage energy was measured.

## Configuration register

| Dataset | Branch | Model | Task | GPU | N | I | H | Elites | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| td-reach-a40-n1024-i6-h3 | mjbove2 | TD-MPC2 | Reach-v2 | A40 | 1024 | 6 | 3 | 64 | measured |
| td-reach-a40-n256-i6-h3 | mjbove2 | TD-MPC2 | Reach-v2 | A40 | 256 | 6 | 3 | 64 | measured |
| td-reach-a40-n512-i12-h3 | mjbove2 | TD-MPC2 | Reach-v2 | A40 | 512 | 12 | 3 | 64 | measured |
| td-reach-a40-n512-i3-h3 | mjbove2 | TD-MPC2 | Reach-v2 | A40 | 512 | 3 | 3 | 64 | measured |
| td-reach-a40-n512-i6-h3 | mjbove2 | TD-MPC2 | Reach-v2 | A40 | 512 | 6 | 3 | 64 | measured |
| td-candidate-control-a40-n512 | mjbove2 | TD-MPC2 | Reach-v2 | A40 | 512 | 6 | 3 | 64 | separate candidate-study control; recorded 20-call warmup |
| cyz4-cheetah-a40-n1024-i6-h3 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A40 | 1024 | 6 | 3 | 64 | measured |
| cyz4-cheetah-a40-n256-i6-h3 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A40 | 256 | 6 | 3 | 64 | measured |
| cyz4-cheetah-a40-n512-i12-h3 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A40 | 512 | 12 | 3 | 64 | measured |
| cyz4-cheetah-a40-n512-i3-h3 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A40 | 512 | 3 | 3 | 64 | measured |
| cyz4-cheetah-a40-n512-i6-h3 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A40 | 512 | 6 | 3 | 64 | measured |
| cyz4-candidate-control-a40-n512 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A40 | 512 | 6 | 3 | 64 | separate candidate-study control; recorded 20-call warmup |
| tyler-a40-nov17-comparison | tyler | DINO-WM | Reach-v3 | A40 | 64 | 3 | 3 | 8 | measured |
| tyler-a40-nov17-candidates16 | tyler | DINO-WM | Reach-v3 | A40 | 16 | 3 | 3 | 8 | measured |
| tyler-a40-nov17-candidates256 | tyler | DINO-WM | Reach-v3 | A40 | 256 | 3 | 3 | 8 | measured |
| tyler-a40-nov17-iterations1 | tyler | DINO-WM | Reach-v3 | A40 | 64 | 1 | 3 | 8 | measured |
| tyler-a40-nov17-iterations6 | tyler | DINO-WM | Reach-v3 | A40 | 64 | 6 | 3 | 8 | measured |
| tyler-a40-nov17-native | tyler | DINO-WM | Reach-v3 | A40 | 300 | 10 | 5 | 30 | measured |
| tyler-a40-dec01-comparison | tyler | DINO-WM | Reach-v3 | A40 | 64 | 3 | 3 | 8 | measured |
| vpal-a40-dino-component | vpal2 | DINO-WM | PushT | A40 | NA | NA | 5 | NA | component-only; no full-decision denominator |
| vpal-a40-td-component | vpal2 | TD-MPC2 | cheetah-run | A40 | NA | NA | 3 | NA | component-only; no full-decision denominator |
| arch-dino-a40-baseline | architecture-lifan3 | DINO-WM | PushT | A40 | 64 | 3 | 5 | 8 | raw platform-study capture; three independent processes; unpaired native baseline |
| arch-dino-h200-baseline | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 3 | 5 | 8 | raw platform-study capture; three independent processes; unpaired native baseline |
| arch-td-a40-baseline | architecture-lifan3 | TD-MPC2 | cheetah-run | A40 | 64 | 3 | 5 | 8 | raw platform-study capture; three independent processes; unpaired native baseline |
| arch-td-h200-baseline | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 5 | 8 | raw platform-study capture; three independent processes; unpaired native baseline |
| arch-dino-h200-grid-n16-i3-h5 | architecture-lifan3 | DINO-WM | PushT | H200 | 16 | 3 | 5 | 8 | raw separate scaling collection |
| arch-dino-h200-grid-n64-i3-h5 | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 3 | 5 | 8 | raw separate scaling collection |
| arch-dino-h200-grid-n256-i3-h5 | architecture-lifan3 | DINO-WM | PushT | H200 | 256 | 3 | 5 | 8 | raw separate scaling collection |
| arch-dino-h200-grid-n64-i3-h3 | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 3 | 3 | 8 | raw separate scaling collection |
| arch-dino-h200-grid-n64-i3-h7 | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 3 | 7 | 8 | raw separate scaling collection |
| arch-dino-h200-grid-n64-i1-h5 | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 1 | 5 | 8 | raw separate scaling collection |
| arch-dino-h200-grid-n64-i6-h5 | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 6 | 5 | 8 | raw separate scaling collection |
| arch-td-h200-grid-n64-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 5 | 8 | 100-call extended grid; warmup-accepted; measured-window stationarity not established |
| arch-td-h200-grid-n256-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 256 | 3 | 5 | 8 | 100-call extended grid; warmup-accepted; measured-window stationarity not established |
| arch-td-h200-grid-n1024-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 1024 | 3 | 5 | 8 | 100-call extended grid; warmup-accepted; measured-window stationarity not established |
| arch-td-h200-grid-n64-i3-h3 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 3 | 8 | 100-call extended grid; warmup-accepted; measured-window stationarity not established |
| arch-td-h200-grid-n64-i3-h7 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 7 | 8 | 100-call extended grid; warmup-accepted; measured-window stationarity not established |
| arch-td-h200-grid-n64-i1-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 1 | 5 | 8 | 100-call extended grid; warmup-accepted; measured-window stationarity not established; warmup gate failed in at least one block (descriptive only) |
| arch-td-h200-grid-n64-i6-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 6 | 5 | 8 | 100-call extended grid; warmup-accepted; measured-window stationarity not established |
| arch-td-h200-orig30-n64-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 5 | 8 | original 30-call grid; warmup-accepted; superseded by 100-call extension |
| arch-td-h200-orig30-n256-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 256 | 3 | 5 | 8 | original 30-call grid; warmup-accepted; superseded by 100-call extension |
| arch-td-h200-orig30-n1024-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 1024 | 3 | 5 | 8 | original 30-call grid; warmup-accepted; superseded by 100-call extension |
| arch-td-h200-orig30-n64-i3-h3 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 3 | 8 | original 30-call grid; warmup-accepted; superseded by 100-call extension |
| arch-td-h200-orig30-n64-i3-h7 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 7 | 8 | original 30-call grid; warmup-accepted; superseded by 100-call extension |
| arch-td-h200-orig30-n64-i1-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 1 | 5 | 8 | original 30-call grid; warmup-accepted; superseded by 100-call extension |
| arch-td-h200-orig30-n64-i6-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 6 | 5 | 8 | original 30-call grid; warmup-accepted; superseded by 100-call extension; warmup gate failed in at least one block (descriptive only) |
| arch-td-h200-diag300-n64-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 5 | 8 | final 300-call diagnostic; 20/21 blocks passed warmup; see measured-stability.json |
| arch-td-h200-diag300-n256-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 256 | 3 | 5 | 8 | final 300-call diagnostic; 20/21 blocks passed warmup; see measured-stability.json |
| arch-td-h200-diag300-n1024-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 1024 | 3 | 5 | 8 | final 300-call diagnostic; 20/21 blocks passed warmup; see measured-stability.json |
| arch-td-h200-diag300-n64-i3-h3 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 3 | 8 | final 300-call diagnostic; 20/21 blocks passed warmup; see measured-stability.json |
| arch-td-h200-diag300-n64-i3-h7 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 7 | 8 | final 300-call diagnostic; 20/21 blocks passed warmup; see measured-stability.json |
| arch-td-h200-diag300-n64-i1-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 1 | 5 | 8 | final 300-call diagnostic; 20/21 blocks passed warmup; see measured-stability.json; warmup gate failed in at least one block (descriptive only) |
| arch-td-h200-diag300-n64-i6-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 6 | 5 | 8 | final 300-call diagnostic; 20/21 blocks passed warmup; see measured-stability.json |
| arch-td-a40-grid-n1024-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | A40 | 1024 | 3 | 5 | 8 | raw matched-platform scaling anchor |
| arch-td-a40-grid-n64-i6-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | A40 | 64 | 6 | 5 | 8 | raw matched-platform scaling anchor |
| arch-dino-a40-grid-n16-i3-h5 | architecture-lifan3 | DINO-WM | PushT | A40 | 16 | 3 | 5 | 8 | raw matched-platform scaling anchor |
| arch-dino-a40-grid-n64-i6-h5 | architecture-lifan3 | DINO-WM | PushT | A40 | 64 | 6 | 5 | 8 | raw matched-platform scaling anchor |
| arch-td-a40-n1024-counter | architecture-lifan3 | TD-MPC2 | cheetah-run | A40 | 1024 | 3 | 5 | 8 | first candidate dynamics invocation; no clean latency linked |
| tyler-a40-dec04-n64-i3 | tyler | DINO-WM | Reach-v3 | A40 | 64 | 3 | 3 | 8 | budgeted sweep; inspect stability and per-target completion |
| tyler-a40-dec04-n16-i3 | tyler | DINO-WM | Reach-v3 | A40 | 16 | 3 | 3 | 8 | budgeted sweep; inspect stability and per-target completion |
| tyler-a40-dec04-n64-i1 | tyler | DINO-WM | Reach-v3 | A40 | 64 | 1 | 3 | 8 | budgeted sweep; inspect stability and per-target completion |
| tyler-a40-dec04-n256-i3 | tyler | DINO-WM | Reach-v3 | A40 | 256 | 3 | 3 | 8 | budgeted sweep; inspect stability and per-target completion |
| tyler-a40-dec04-n64-i6 | tyler | DINO-WM | Reach-v3 | A40 | 64 | 6 | 3 | 8 | budgeted sweep; inspect stability and per-target completion |
| vpal-a40-dec-dino-pusht | vpal2 | DINO-WM | PushT | A40 | 64 | 3 | 3 | 30 | full ordinal counter/native join; GPU kernel timing domain |
| vpal-a40-dec-dino-reach | vpal2 | DINO-WM | Reach-v3 | A40 | 64 | 3 | 3 | 8 | full ordinal counter/native join; GPU kernel timing domain |
| vpal-dec03-energy-dino-a40-n64-first_step | vpal2 | DINO-WM | PushT | A40 | 64 | 3 | 5 | 8 | paired native/optimized energy study; one process, repeated ABBA blocks |
| vpal-dec03-energy-dino-a40-n64-warm_start | vpal2 | DINO-WM | PushT | A40 | 64 | 3 | 5 | 8 | paired native/optimized energy study; one process, repeated ABBA blocks |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-first_step | vpal2 | TD-MPC2 | cheetah-run | A40 | 512 | 6 | 3 | 64 | paired native/optimized energy study; one process, repeated ABBA blocks |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-warm_start | vpal2 | TD-MPC2 | cheetah-run | A40 | 512 | 6 | 3 | 64 | paired native/optimized energy study; one process, repeated ABBA blocks |
| vpal-dec03-energy-tdmpc2-a40-n64-first_step | vpal2 | TD-MPC2 | cheetah-run | A40 | 64 | 3 | 5 | 8 | paired native/optimized energy study; one process, repeated ABBA blocks |
| vpal-dec03-energy-tdmpc2-a40-n64-warm_start | vpal2 | TD-MPC2 | cheetah-run | A40 | 64 | 3 | 5 | 8 | paired native/optimized energy study; one process, repeated ABBA blocks |
| vpal-dec03-cheetah-isolated-n1024-i6-h3 | vpal2 | TD-MPC2 | cheetah-run | A40 | 1024 | 6 | 3 | NA | isolated stage bundles; no native-stage energy attribution |
| vpal-dec03-cheetah-isolated-n64-i3-h5 | vpal2 | TD-MPC2 | cheetah-run | A40 | 64 | 3 | 5 | NA | isolated stage bundles; no native-stage energy attribution |

| Collection | Precision / endpoint / fixture |
| --- | --- |
| mjbove2 Reach-v2 / cyz4 cheetah-run | Strict FP32; no TF32; 64 saved real observations; CPU state → CPU action; 24 proposals and all five Q networks. |
| Architecture | Strict FP32; no TF32; reset cheetah state or PushT validation episode 0; first physical CPU action. |
| Tyler November/December | FP32; no TF32; real Reach fixture and restored RNG; first physical CPU action. |
| Tyler October | FP32; no TF32; real Reach fixture; normalized CPU [5,4] sequence. |
| vpal2 historical A40 | Batch-1 encoding/rollout component profiles; no CEM planner; TF32 policy not in profile JSON. |
| vpal2 A100 planner | Released FP32/default path; simulator-shaped deterministic PushT arrays; selected five-action chunk. |

## Stage latency and shares

| Stage table | Task | GPU | Denominator ms |
| --- | --- | --- | --- |
| [cyz4-cheetah-a40-n512-i6-h3](#cyz4-cheetah-a40-n512-i6-h3) | cheetah-run | A40 | 29.572151 |
| [td-reach-a40-n512-i6-h3](#td-reach-a40-n512-i6-h3) | Reach-v2 | A40 | 29.279715 |
| [tyler-a40-dec01-comparison](#tyler-a40-dec01-comparison) | Reach-v3 | A40 | 3020.356691 |
| [tyler-a40-nov17-native](#tyler-a40-nov17-native) | Reach-v3 | A40 | 76237.302632 |
| [tyler-a40-nov17-comparison](#tyler-a40-nov17-comparison) | Reach-v3 | A40 | 3115.826343 |
| [arch-dino-a40-baseline](#arch-dino-a40-baseline) | PushT | A40 | 3075.630631 |
| [td-reach-a40-n1024-i6-h3](#td-reach-a40-n1024-i6-h3) | Reach-v2 | A40 | 29.806349 |
| [td-reach-a40-n256-i6-h3](#td-reach-a40-n256-i6-h3) | Reach-v2 | A40 | 29.340019 |
| [td-reach-a40-n512-i12-h3](#td-reach-a40-n512-i12-h3) | Reach-v2 | A40 | 55.751158 |
| [td-reach-a40-n512-i3-h3](#td-reach-a40-n512-i3-h3) | Reach-v2 | A40 | 16.221338 |
| [td-candidate-control-a40-n512](#td-candidate-control-a40-n512) | Reach-v2 | A40 | 29.485342 |
| [cyz4-cheetah-a40-n1024-i6-h3](#cyz4-cheetah-a40-n1024-i6-h3) | cheetah-run | A40 | 29.914672 |
| [cyz4-cheetah-a40-n256-i6-h3](#cyz4-cheetah-a40-n256-i6-h3) | cheetah-run | A40 | 29.522402 |
| [cyz4-cheetah-a40-n512-i12-h3](#cyz4-cheetah-a40-n512-i12-h3) | cheetah-run | A40 | 56.278371 |
| [cyz4-cheetah-a40-n512-i3-h3](#cyz4-cheetah-a40-n512-i3-h3) | cheetah-run | A40 | 16.356759 |
| [cyz4-candidate-control-a40-n512](#cyz4-candidate-control-a40-n512) | cheetah-run | A40 | 29.854502 |
| [arch-dino-h200-baseline](#arch-dino-h200-baseline) | PushT | H200 | 840.49918 |
| [arch-td-a40-baseline](#arch-td-a40-baseline) | cheetah-run | A40 | 23.75343 |
| [arch-td-h200-baseline](#arch-td-h200-baseline) | cheetah-run | H200 | 13.7775 |
| [arch-dino-h200-grid-n16-i3-h5](#arch-dino-h200-grid-n16-i3-h5) | PushT | H200 | 225.519712 |
| [arch-dino-h200-grid-n64-i3-h5](#arch-dino-h200-grid-n64-i3-h5) | PushT | H200 | 849.298532 |
| [arch-dino-h200-grid-n256-i3-h5](#arch-dino-h200-grid-n256-i3-h5) | PushT | H200 | 3293.96732 |
| [arch-dino-h200-grid-n64-i3-h3](#arch-dino-h200-grid-n64-i3-h3) | PushT | H200 | 395.374259 |
| [arch-dino-h200-grid-n64-i3-h7](#arch-dino-h200-grid-n64-i3-h7) | PushT | H200 | 1305.867512 |
| [arch-dino-h200-grid-n64-i1-h5](#arch-dino-h200-grid-n64-i1-h5) | PushT | H200 | 285.287678 |
| [arch-dino-h200-grid-n64-i6-h5](#arch-dino-h200-grid-n64-i6-h5) | PushT | H200 | 1698.123609 |
| [arch-td-h200-grid-n64-i3-h5](#arch-td-h200-grid-n64-i3-h5) | cheetah-run | H200 | 15.089274 |
| [arch-td-h200-grid-n256-i3-h5](#arch-td-h200-grid-n256-i3-h5) | cheetah-run | H200 | 17.409658 |
| [arch-td-h200-grid-n1024-i3-h5](#arch-td-h200-grid-n1024-i3-h5) | cheetah-run | H200 | 15.607377 |
| [arch-td-h200-grid-n64-i3-h3](#arch-td-h200-grid-n64-i3-h3) | cheetah-run | H200 | 11.316491 |
| [arch-td-h200-grid-n64-i3-h7](#arch-td-h200-grid-n64-i3-h7) | cheetah-run | H200 | 18.390955 |
| [arch-td-h200-grid-n64-i1-h5](#arch-td-h200-grid-n64-i1-h5) | cheetah-run | H200 | 7.920701 |
| [arch-td-h200-grid-n64-i6-h5](#arch-td-h200-grid-n64-i6-h5) | cheetah-run | H200 | 29.624617 |
| [arch-td-h200-orig30-n64-i3-h5](#arch-td-h200-orig30-n64-i3-h5) | cheetah-run | H200 | 13.764485 |
| [arch-td-h200-orig30-n256-i3-h5](#arch-td-h200-orig30-n256-i3-h5) | cheetah-run | H200 | 16.1746 |
| [arch-td-h200-orig30-n1024-i3-h5](#arch-td-h200-orig30-n1024-i3-h5) | cheetah-run | H200 | 13.920763 |
| [arch-td-h200-orig30-n64-i3-h3](#arch-td-h200-orig30-n64-i3-h3) | cheetah-run | H200 | 11.202703 |
| [arch-td-h200-orig30-n64-i3-h7](#arch-td-h200-orig30-n64-i3-h7) | cheetah-run | H200 | 19.046615 |
| [arch-td-h200-orig30-n64-i1-h5](#arch-td-h200-orig30-n64-i1-h5) | cheetah-run | H200 | 6.621876 |
| [arch-td-h200-orig30-n64-i6-h5](#arch-td-h200-orig30-n64-i6-h5) | cheetah-run | H200 | 27.173637 |
| [arch-td-h200-diag300-n64-i3-h5](#arch-td-h200-diag300-n64-i3-h5) | cheetah-run | H200 | 12.366388 |
| [arch-td-h200-diag300-n256-i3-h5](#arch-td-h200-diag300-n256-i3-h5) | cheetah-run | H200 | 15.951582 |
| [arch-td-h200-diag300-n1024-i3-h5](#arch-td-h200-diag300-n1024-i3-h5) | cheetah-run | H200 | 16.012733 |
| [arch-td-h200-diag300-n64-i3-h3](#arch-td-h200-diag300-n64-i3-h3) | cheetah-run | H200 | 10.228795 |
| [arch-td-h200-diag300-n64-i3-h7](#arch-td-h200-diag300-n64-i3-h7) | cheetah-run | H200 | 16.567368 |
| [arch-td-h200-diag300-n64-i1-h5](#arch-td-h200-diag300-n64-i1-h5) | cheetah-run | H200 | 7.925136 |
| [arch-td-h200-diag300-n64-i6-h5](#arch-td-h200-diag300-n64-i6-h5) | cheetah-run | H200 | 26.629994 |
| [arch-td-a40-grid-n1024-i3-h5](#arch-td-a40-grid-n1024-i3-h5) | cheetah-run | A40 | 23.800605 |
| [arch-td-a40-grid-n64-i6-h5](#arch-td-a40-grid-n64-i6-h5) | cheetah-run | A40 | 42.126942 |
| [arch-dino-a40-grid-n16-i3-h5](#arch-dino-a40-grid-n16-i3-h5) | PushT | A40 | 787.311018 |
| [arch-dino-a40-grid-n64-i6-h5](#arch-dino-a40-grid-n64-i6-h5) | PushT | A40 | 6111.05993 |
| [tyler-a40-dec04-n64-i3](#tyler-a40-dec04-n64-i3) | Reach-v3 | A40 | 3106.746651 |
| [tyler-a40-dec04-n16-i3](#tyler-a40-dec04-n16-i3) | Reach-v3 | A40 | 803.400732 |
| [tyler-a40-dec04-n64-i1](#tyler-a40-dec04-n64-i1) | Reach-v3 | A40 | 1036.062585 |
| [tyler-a40-dec04-n256-i3](#tyler-a40-dec04-n256-i3) | Reach-v3 | A40 | 12372.940228 |
| [tyler-a40-dec04-n64-i6](#tyler-a40-dec04-n64-i6) | Reach-v3 | A40 | 6186.889747 |
| [vpal-a40-dec-dino-pusht](#vpal-a40-dec-dino-pusht) | PushT | A40 | 1524.451627 |
| [vpal-a40-dec-dino-reach](#vpal-a40-dec-dino-reach) | Reach-v3 | A40 | 2767.877758 |

### cyz4-cheetah-a40-n512-i6-h3

TD-MPC2 / cheetah-run / A40 — N=512, I=6, H=3, E=64.

**Total: 29.572151 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.056966 | 0.192635 | not_applicable |
| Encode observation | 0.2266 | 0.766261 | unknown |
| Prepare proposals | 2.641089 | 8.931002 | unknown |
| Sample candidates | 0.634459 | 2.145461 | unknown |
| Roll out and score | 14.048196 | 47.504816 | unknown |
| Estimate tail | 9.531756 | 32.232204 | mixed |
| Update distribution | 2.204813 | 7.455707 | unknown |
| Select action | 0.182409 | 0.616825 | unknown |
| Action D2H | 0.045863 | 0.155088 | not_applicable |

### td-reach-a40-n512-i6-h3

TD-MPC2 / Reach-v2 / A40 — N=512, I=6, H=3, E=64.

**Total: 29.279715 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.055319 | 0.188932 | not_applicable |
| Encode observation | 0.225212 | 0.769173 | unknown |
| Prepare proposals | 2.597558 | 8.871528 | unknown |
| Sample candidates | 0.629089 | 2.148548 | unknown |
| Roll out and score | 13.873817 | 47.383716 | unknown |
| Estimate tail | 9.469417 | 32.341221 | mixed |
| Update distribution | 2.208484 | 7.542709 | unknown |
| Select action | 0.177062 | 0.604726 | unknown |
| Action D2H | 0.043758 | 0.149447 | not_applicable |

### tyler-a40-dec01-comparison

DINO-WM / Reach-v3 / A40 — N=64, I=3, H=3, E=8.

**Total: 3020.356691 ms.** exclusive synchronized wall total including unattributed host/instrumentation. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-reachv3/2026-12-characterization/captures/dino_wm/reach_v3/a40/run-24795404/diagnostics/stages.jsonl)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Prepare inputs | 1.60206 | 0.053042 | unknown |
| Encode goal | 5.587356 | 0.18499 | unknown |
| Initialize search | 0.113169 | 0.003747 | unknown |
| Sample candidates | 0.359141 | 0.011891 | unknown |
| Encode candidate histories | 468.082297 | 15.497583 | unknown |
| Predict candidate futures | 2535.392915 | 83.943493 | unknown |
| Rollout assembly (unresolved split) | 6.775974 | 0.224343 | unknown |
| Score and refit | 1.264128 | 0.041854 | unknown |
| Return action | 0.060357 | 0.001998 | unknown |
| Unattributed host/instrumentation | 1.119294 | 0.037058 | unknown |

### tyler-a40-nov17-native

DINO-WM / Reach-v3 / A40 — N=300, I=10, H=5, E=30.

**Total: 76237.302632 ms.** exclusive synchronized wall total including unattributed host/instrumentation. Sample: 1 process(es), 1 call(s). [source](evidence/dino-wm-reachv3/2026-11-a40/run-24054897/diagnostics/stages.jsonl)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Prepare inputs | 2.800793 | 0.003674 | unknown |
| Encode goal | 5.711723 | 0.007492 | unknown |
| Initialize search | 0.144792 | 0.00019 | unknown |
| Sample candidates | 1.2905 | 0.001693 | unknown |
| Encode candidate histories | 7499.365132 | 9.836871 | unknown |
| Predict candidate futures | 68570.061311 | 89.942927 | unknown |
| Rollout assembly (unresolved split) | 143.908808 | 0.188764 | unknown |
| Score and refit | 10.835931 | 0.014213 | unknown |
| Return action | 0.106239 | 0.000139 | unknown |
| Unattributed host/instrumentation | 3.077403 | 0.004037 | unknown |

### tyler-a40-nov17-comparison

DINO-WM / Reach-v3 / A40 — N=64, I=3, H=3, E=8.

**Total: 3115.826343 ms.** exclusive synchronized wall total including unattributed host/instrumentation. Sample: 1 process(es), 1 call(s). [source](evidence/dino-wm-reachv3/2026-11-a40/run-24054897/diagnostics/stages.jsonl)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Prepare inputs | 1.578178 | 0.05065 | unknown |
| Encode goal | 5.314543 | 0.170566 | unknown |
| Initialize search | 0.123792 | 0.003973 | unknown |
| Sample candidates | 0.335139 | 0.010756 | unknown |
| Encode candidate histories | 491.289284 | 15.767544 | unknown |
| Predict candidate futures | 2608.304107 | 83.711472 | unknown |
| Rollout assembly (unresolved split) | 6.650909 | 0.213456 | unknown |
| Score and refit | 1.196174 | 0.03839 | unknown |
| Return action | 0.051958 | 0.001668 | unknown |
| Unattributed host/instrumentation | 0.982259 | 0.031525 | unknown |

### arch-dino-a40-baseline

DINO-WM / PushT / A40 — N=64, I=3, H=5, E=8.

**Total: 3075.630631 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 0.7% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-pusht/captures/platform-study-2026-11/study-dino-xGYFkRqf/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Preprocess | 1.015883 | 0.03303 | unknown |
| Encode observation | 488.48725 | 15.882507 | unknown |
| Rollout (exclusive) | 4.796787 | 0.155961 | unknown |
| Encode actions | 0.135851 | 0.004417 | unknown |
| Predictor | 2577.812469 | 83.814111 | unknown |
| Goal scoring (exclusive) | 0.380928 | 0.012385 | unknown |
| Uninstrumented planner work | 3.001464 | 0.097589 | unknown |

### td-reach-a40-n1024-i6-h3

TD-MPC2 / Reach-v2 / A40 — N=1024, I=6, H=3, E=64.

**Total: 29.806349 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.055351 | 0.185701 | not_applicable |
| Encode observation | 0.228921 | 0.768027 | unknown |
| Prepare proposals | 2.633296 | 8.83468 | unknown |
| Sample candidates | 0.639954 | 2.147041 | unknown |
| Roll out and score | 14.051625 | 47.143059 | unknown |
| Estimate tail | 10.147972 | 34.046342 | unknown |
| Update distribution | 1.824403 | 6.120853 | unknown |
| Select action | 0.18069 | 0.606215 | unknown |
| Action D2H | 0.044138 | 0.148081 | not_applicable |

### td-reach-a40-n256-i6-h3

TD-MPC2 / Reach-v2 / A40 — N=256, I=6, H=3, E=64.

**Total: 29.340019 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.056784 | 0.193536 | not_applicable |
| Encode observation | 0.228284 | 0.778063 | unknown |
| Prepare proposals | 2.62805 | 8.957222 | unknown |
| Sample candidates | 0.630261 | 2.148126 | unknown |
| Roll out and score | 13.828608 | 47.13224 | unknown |
| Estimate tail | 9.514633 | 32.428856 | unknown |
| Update distribution | 2.229328 | 7.598249 | unknown |
| Select action | 0.179257 | 0.610964 | unknown |
| Action D2H | 0.044815 | 0.152745 | not_applicable |

### td-reach-a40-n512-i12-h3

TD-MPC2 / Reach-v2 / A40 — N=512, I=12, H=3, E=64.

**Total: 55.751158 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.057518 | 0.10317 | not_applicable |
| Encode observation | 0.231982 | 0.416102 | unknown |
| Prepare proposals | 2.632454 | 4.721792 | unknown |
| Sample candidates | 1.255572 | 2.2521 | unknown |
| Roll out and score | 27.884886 | 50.016695 | unknown |
| Estimate tail | 19.040427 | 34.152522 | unknown |
| Update distribution | 4.426212 | 7.939228 | unknown |
| Select action | 0.178517 | 0.320204 | unknown |
| Action D2H | 0.043591 | 0.078188 | not_applicable |

### td-reach-a40-n512-i3-h3

TD-MPC2 / Reach-v2 / A40 — N=512, I=3, H=3, E=64.

**Total: 16.221338 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.053964 | 0.332671 | not_applicable |
| Encode observation | 0.221594 | 1.366062 | unknown |
| Prepare proposals | 2.602428 | 16.043237 | unknown |
| Sample candidates | 0.311683 | 1.921437 | unknown |
| Roll out and score | 6.969809 | 42.966921 | unknown |
| Estimate tail | 4.739914 | 29.22024 | unknown |
| Update distribution | 1.101686 | 6.791583 | unknown |
| Select action | 0.175479 | 1.081782 | unknown |
| Action D2H | 0.044782 | 0.276065 | not_applicable |

### td-candidate-control-a40-n512

TD-MPC2 / Reach-v2 / A40 — N=512, I=6, H=3, E=64.

**Total: 29.485342 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; separate candidate study. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-candidates/stage_blocks.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.054651 | 0.185349 | unknown |
| Encode observation | 0.241607 | 0.819414 | unknown |
| Prepare proposals | 2.611007 | 8.85527 | unknown |
| Sample candidates | 0.629794 | 2.135957 | unknown |
| Roll out and score | 13.970073 | 47.379721 | unknown |
| Estimate tail | 9.540919 | 32.358178 | unknown |
| Update distribution | 2.216011 | 7.515635 | unknown |
| Select action | 0.177072 | 0.600544 | unknown |
| Action D2H | 0.044208 | 0.149933 | unknown |

### cyz4-cheetah-a40-n1024-i6-h3

TD-MPC2 / cheetah-run / A40 — N=1024, I=6, H=3, E=64.

**Total: 29.914672 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.054627 | 0.182609 | not_applicable |
| Encode observation | 0.225576 | 0.754064 | unknown |
| Prepare proposals | 2.65984 | 8.891423 | unknown |
| Sample candidates | 0.633287 | 2.116978 | unknown |
| Roll out and score | 14.096805 | 47.123381 | unknown |
| Estimate tail | 10.211408 | 34.135114 | mixed |
| Update distribution | 1.808976 | 6.047118 | unknown |
| Select action | 0.179234 | 0.599151 | unknown |
| Action D2H | 0.04492 | 0.150161 | not_applicable |

### cyz4-cheetah-a40-n256-i6-h3

TD-MPC2 / cheetah-run / A40 — N=256, I=6, H=3, E=64.

**Total: 29.522402 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.057364 | 0.194306 | not_applicable |
| Encode observation | 0.227703 | 0.77129 | unknown |
| Prepare proposals | 2.66628 | 9.031378 | unknown |
| Sample candidates | 0.636348 | 2.155474 | unknown |
| Roll out and score | 13.909455 | 47.114916 | unknown |
| Estimate tail | 9.562823 | 32.391751 | unknown |
| Update distribution | 2.235881 | 7.573505 | unknown |
| Select action | 0.181237 | 0.613895 | unknown |
| Action D2H | 0.045312 | 0.153483 | not_applicable |

### cyz4-cheetah-a40-n512-i12-h3

TD-MPC2 / cheetah-run / A40 — N=512, I=12, H=3, E=64.

**Total: 56.278371 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.059107 | 0.105026 | not_applicable |
| Encode observation | 0.233313 | 0.414569 | unknown |
| Prepare proposals | 2.661103 | 4.728465 | unknown |
| Sample candidates | 1.268087 | 2.253241 | unknown |
| Roll out and score | 28.286117 | 50.26108 | unknown |
| Estimate tail | 19.132655 | 33.996462 | unknown |
| Update distribution | 4.414418 | 7.843899 | unknown |
| Select action | 0.178927 | 0.317932 | unknown |
| Action D2H | 0.044643 | 0.079326 | not_applicable |

### cyz4-cheetah-a40-n512-i3-h3

TD-MPC2 / cheetah-run / A40 — N=512, I=3, H=3, E=64.

**Total: 16.356759 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.055958 | 0.34211 | not_applicable |
| Encode observation | 0.225929 | 1.381255 | unknown |
| Prepare proposals | 2.624899 | 16.047793 | unknown |
| Sample candidates | 0.314766 | 1.92438 | unknown |
| Roll out and score | 7.043371 | 43.060923 | unknown |
| Estimate tail | 4.768404 | 29.152498 | unknown |
| Update distribution | 1.103701 | 6.747677 | unknown |
| Select action | 0.175411 | 1.072408 | unknown |
| Action D2H | 0.04432 | 0.270956 | not_applicable |

### cyz4-candidate-control-a40-n512

TD-MPC2 / cheetah-run / A40 — N=512, I=6, H=3, E=64.

**Total: 29.854502 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; separate candidate study. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/candidate-scaling/stage_blocks.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.056122 | 0.187984 | unknown |
| Encode observation | 0.227806 | 0.763054 | unknown |
| Prepare proposals | 2.655573 | 8.895052 | unknown |
| Sample candidates | 0.639886 | 2.143349 | unknown |
| Roll out and score | 14.160464 | 47.431585 | unknown |
| Estimate tail | 9.663704 | 32.369336 | unknown |
| Update distribution | 2.22885 | 7.465707 | unknown |
| Select action | 0.177755 | 0.595404 | unknown |
| Action D2H | 0.044342 | 0.148528 | unknown |

### arch-dino-h200-baseline

DINO-WM / PushT / H200 — N=64, I=3, H=5, E=8.

**Total: 840.49918 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 0.2% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-pusht/captures/platform-study-2026-11/study-dino-RWfRJjq8/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Preprocess | 1.918933 | 0.228309 | unknown |
| Encode observation | 168.567914 | 20.05569 | unknown |
| Rollout (exclusive) | 1.662079 | 0.197749 | unknown |
| Encode actions | 0.111125 | 0.013221 | unknown |
| Predictor | 666.419759 | 79.288567 | unknown |
| Goal scoring (exclusive) | 0.147531 | 0.017553 | unknown |
| Uninstrumented planner work | 1.671838 | 0.19891 | unknown |

### arch-td-a40-baseline

TD-MPC2 / cheetah-run / A40 — N=64, I=3, H=5, E=8.

**Total: 23.75343 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 33.7% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-aPWzYZgY/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.203093 | 0.855006 | unknown |
| Policy prior (pi) | 4.247893 | 17.883283 | unknown |
| Latent dynamics (next) | 5.101909 | 21.478621 | unknown |
| Trajectory scoring (exclusive) | 5.511168 | 23.201567 | unknown |
| Reward head | 3.339605 | 14.059466 | unknown |
| Terminal Q ensemble | 2.726571 | 11.47864 | unknown |
| Uninstrumented planner work | 2.62319 | 11.043417 | unknown |

### arch-td-h200-baseline

TD-MPC2 / cheetah-run / H200 — N=64, I=3, H=5, E=8.

**Total: 13.7775 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 36.6% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-MJl1bzxg/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.141227 | 1.025053 | unknown |
| Policy prior (pi) | 2.635712 | 19.130553 | unknown |
| Latent dynamics (next) | 2.535989 | 18.406745 | unknown |
| Trajectory scoring (exclusive) | 2.979008 | 21.622268 | unknown |
| Reward head | 1.686037 | 12.237614 | unknown |
| Terminal Q ensemble | 2.04176 | 14.819524 | unknown |
| Uninstrumented planner work | 1.757767 | 12.758242 | unknown |

### arch-dino-h200-grid-n16-i3-h5

DINO-WM / PushT / H200 — N=16, I=3, H=5, E=8.

**Total: 225.519712 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 0.4% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/samples-16/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Preprocess | 0.87104 | 0.386237 | unknown |
| Encode observation | 50.610742 | 22.441826 | unknown |
| Rollout (exclusive) | 0.628661 | 0.278761 | unknown |
| Encode actions | 0.105845 | 0.046934 | unknown |
| Predictor | 171.283573 | 75.950599 | unknown |
| Goal scoring (exclusive) | 0.087915 | 0.038983 | unknown |
| Uninstrumented planner work | 1.931936 | 0.85666 | unknown |

### arch-dino-h200-grid-n64-i3-h5

DINO-WM / PushT / H200 — N=64, I=3, H=5, E=8.

**Total: 849.298532 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 0.1% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/baseline/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Preprocess | 0.848757 | 0.099936 | unknown |
| Encode observation | 170.097408 | 20.027988 | unknown |
| Rollout (exclusive) | 1.696149 | 0.199712 | unknown |
| Encode actions | 0.108501 | 0.012775 | unknown |
| Predictor | 674.168185 | 79.379412 | unknown |
| Goal scoring (exclusive) | 0.145472 | 0.017128 | unknown |
| Uninstrumented planner work | 2.23406 | 0.263048 | unknown |

### arch-dino-h200-grid-n256-i3-h5

DINO-WM / PushT / H200 — N=256, I=3, H=5, E=8.

**Total: 3293.96732 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 0.0% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/samples-256/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Preprocess | 0.889547 | 0.027005 | unknown |
| Encode observation | 615.568541 | 18.687755 | unknown |
| Rollout (exclusive) | 5.966995 | 0.181149 | unknown |
| Encode actions | 0.113856 | 0.003457 | unknown |
| Predictor | 2668.323639 | 81.006379 | unknown |
| Goal scoring (exclusive) | 0.320256 | 0.009723 | unknown |
| Uninstrumented planner work | 2.784487 | 0.084533 | unknown |

### arch-dino-h200-grid-n64-i3-h3

DINO-WM / PushT / H200 — N=64, I=3, H=3, E=8.

**Total: 395.374259 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds -0.2% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/horizon-3/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Preprocess | 0.813248 | 0.205691 | unknown |
| Encode observation | 169.767018 | 42.938308 | unknown |
| Rollout (exclusive) | 0.74355 | 0.188062 | unknown |
| Encode actions | 0.035456 | 0.008968 | unknown |
| Predictor | 221.837173 | 56.108148 | unknown |
| Goal scoring (exclusive) | 0.145888 | 0.036899 | unknown |
| Uninstrumented planner work | 2.031926 | 0.513925 | unknown |

### arch-dino-h200-grid-n64-i3-h7

DINO-WM / PushT / H200 — N=64, I=3, H=7, E=8.

**Total: 1305.867512 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 0.1% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/horizon-7/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Preprocess | 0.947808 | 0.072581 | unknown |
| Encode observation | 171.968566 | 13.168914 | unknown |
| Rollout (exclusive) | 3.033345 | 0.232286 | unknown |
| Encode actions | 0.182219 | 0.013954 | unknown |
| Predictor | 1127.19912 | 86.318031 | unknown |
| Goal scoring (exclusive) | 0.148469 | 0.011369 | unknown |
| Uninstrumented planner work | 2.387986 | 0.182866 | unknown |

### arch-dino-h200-grid-n64-i1-h5

DINO-WM / PushT / H200 — N=64, I=1, H=5, E=8.

**Total: 285.287678 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds -0.0% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/iterations-1/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Preprocess | 0.801397 | 0.280908 | unknown |
| Encode observation | 58.524299 | 20.514135 | unknown |
| Rollout (exclusive) | 0.566959 | 0.198732 | unknown |
| Encode actions | 0.037205 | 0.013041 | unknown |
| Predictor | 223.998645 | 78.516761 | unknown |
| Goal scoring (exclusive) | 0.048864 | 0.017128 | unknown |
| Uninstrumented planner work | 1.310309 | 0.459294 | unknown |

### arch-dino-h200-grid-n64-i6-h5

DINO-WM / PushT / H200 — N=64, I=6, H=5, E=8.

**Total: 1698.123609 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 0.1% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/iterations-6/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Preprocess | 0.807317 | 0.047542 | unknown |
| Encode observation | 338.243454 | 19.918659 | unknown |
| Rollout (exclusive) | 3.397301 | 0.200062 | unknown |
| Encode actions | 0.217259 | 0.012794 | unknown |
| Predictor | 1351.71641 | 79.60059 | unknown |
| Goal scoring (exclusive) | 0.292053 | 0.017199 | unknown |
| Uninstrumented planner work | 3.449814 | 0.203154 | unknown |

### arch-td-h200-grid-n64-i3-h5

TD-MPC2 / cheetah-run / H200 — N=64, I=3, H=5, E=8.

**Total: 15.089274 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 35.6% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zG2rlnxp/baseline/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.142464 | 0.944141 | unknown |
| Policy prior (pi) | 2.783253 | 18.445243 | unknown |
| Latent dynamics (next) | 2.824331 | 18.717472 | unknown |
| Trajectory scoring (exclusive) | 3.322603 | 22.019631 | unknown |
| Reward head | 1.888683 | 12.516723 | unknown |
| Terminal Q ensemble | 2.113643 | 14.007583 | unknown |
| Uninstrumented planner work | 2.014298 | 13.349207 | unknown |

### arch-td-h200-grid-n256-i3-h5

TD-MPC2 / cheetah-run / H200 — N=256, I=3, H=5, E=8.

**Total: 17.409658 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 35.6% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zG2rlnxp/samples-256/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.163957 | 0.941761 | unknown |
| Policy prior (pi) | 3.209632 | 18.435928 | unknown |
| Latent dynamics (next) | 3.222251 | 18.508409 | unknown |
| Trajectory scoring (exclusive) | 3.821792 | 21.952138 | unknown |
| Reward head | 2.225685 | 12.784199 | unknown |
| Terminal Q ensemble | 2.398261 | 13.775465 | unknown |
| Uninstrumented planner work | 2.368079 | 13.602101 | unknown |

### arch-td-h200-grid-n1024-i3-h5

TD-MPC2 / cheetah-run / H200 — N=1024, I=3, H=5, E=8.

**Total: 15.607377 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 39.2% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zG2rlnxp/samples-1024/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.15888 | 1.01798 | unknown |
| Policy prior (pi) | 2.926837 | 18.75291 | unknown |
| Latent dynamics (next) | 2.857504 | 18.308675 | unknown |
| Trajectory scoring (exclusive) | 3.357291 | 21.510921 | unknown |
| Reward head | 1.976064 | 12.66109 | unknown |
| Terminal Q ensemble | 2.206571 | 14.137998 | unknown |
| Uninstrumented planner work | 2.12423 | 13.610426 | unknown |

### arch-td-h200-grid-n64-i3-h3

TD-MPC2 / cheetah-run / H200 — N=64, I=3, H=3, E=8.

**Total: 11.316491 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 33.4% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zG2rlnxp/horizon-3/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.145419 | 1.285016 | unknown |
| Policy prior (pi) | 2.235691 | 19.756042 | unknown |
| Latent dynamics (next) | 1.737131 | 15.350436 | unknown |
| Trajectory scoring (exclusive) | 2.244971 | 19.838045 | unknown |
| Reward head | 1.138101 | 10.057016 | unknown |
| Terminal Q ensemble | 2.057408 | 18.180618 | unknown |
| Uninstrumented planner work | 1.757771 | 15.532828 | unknown |

### arch-td-h200-grid-n64-i3-h7

TD-MPC2 / cheetah-run / H200 — N=64, I=3, H=7, E=8.

**Total: 18.390955 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 36.2% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zG2rlnxp/horizon-7/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.188555 | 1.025258 | unknown |
| Policy prior (pi) | 3.418048 | 18.585484 | unknown |
| Latent dynamics (next) | 3.86608 | 21.021638 | unknown |
| Trajectory scoring (exclusive) | 4.226112 | 22.979296 | unknown |
| Reward head | 2.536491 | 13.792055 | unknown |
| Terminal Q ensemble | 1.995776 | 10.851943 | unknown |
| Uninstrumented planner work | 2.159893 | 11.744325 | unknown |

### arch-td-h200-grid-n64-i1-h5

TD-MPC2 / cheetah-run / H200 — N=64, I=1, H=5, E=8.

**Total: 7.920701 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 37.3% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zG2rlnxp/iterations-1/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.154912 | 1.955786 | unknown |
| Policy prior (pi) | 2.19328 | 27.690479 | unknown |
| Latent dynamics (next) | 1.497739 | 18.909168 | unknown |
| Trajectory scoring (exclusive) | 1.185344 | 14.96514 | unknown |
| Reward head | 0.650731 | 8.215569 | unknown |
| Terminal Q ensemble | 0.746837 | 9.42893 | unknown |
| Uninstrumented planner work | 1.491858 | 18.834928 | unknown |

### arch-td-h200-grid-n64-i6-h5

TD-MPC2 / cheetah-run / H200 — N=64, I=6, H=5, E=8.

**Total: 29.624617 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 38.2% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zG2rlnxp/iterations-6/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.178656 | 0.603066 | unknown |
| Policy prior (pi) | 4.499851 | 15.189566 | unknown |
| Latent dynamics (next) | 5.577824 | 18.828342 | unknown |
| Trajectory scoring (exclusive) | 7.311296 | 24.679799 | unknown |
| Reward head | 4.066731 | 13.727539 | unknown |
| Terminal Q ensemble | 4.577216 | 15.450718 | unknown |
| Uninstrumented planner work | 3.413044 | 11.520971 | unknown |

### arch-td-h200-orig30-n64-i3-h5

TD-MPC2 / cheetah-run / H200 — N=64, I=3, H=5, E=8.

**Total: 13.764485 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 19.0% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-0EsB7MhJ/baseline/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.143157 | 1.040049 | unknown |
| Policy prior (pi) | 2.610453 | 18.965137 | unknown |
| Latent dynamics (next) | 2.639296 | 19.174681 | unknown |
| Trajectory scoring (exclusive) | 2.983989 | 21.678903 | unknown |
| Reward head | 1.6936 | 12.304129 | unknown |
| Terminal Q ensemble | 1.927061 | 14.000243 | unknown |
| Uninstrumented planner work | 1.766927 | 12.836858 | unknown |

### arch-td-h200-orig30-n256-i3-h5

TD-MPC2 / cheetah-run / H200 — N=256, I=3, H=5, E=8.

**Total: 16.1746 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 56.5% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-0EsB7MhJ/samples-256/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.157632 | 0.974565 | unknown |
| Policy prior (pi) | 3.044075 | 18.820092 | unknown |
| Latent dynamics (next) | 3.130368 | 19.353604 | unknown |
| Trajectory scoring (exclusive) | 3.522549 | 21.778278 | unknown |
| Reward head | 2.102624 | 12.999542 | unknown |
| Terminal Q ensemble | 2.214144 | 13.689019 | unknown |
| Uninstrumented planner work | 2.003208 | 12.3849 | unknown |

### arch-td-h200-orig30-n1024-i3-h5

TD-MPC2 / cheetah-run / H200 — N=1024, I=3, H=5, E=8.

**Total: 13.920763 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 18.1% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-0EsB7MhJ/samples-1024/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.142699 | 1.025078 | unknown |
| Policy prior (pi) | 2.671392 | 19.189983 | unknown |
| Latent dynamics (next) | 2.603392 | 18.701504 | unknown |
| Trajectory scoring (exclusive) | 2.932459 | 21.065358 | unknown |
| Reward head | 1.801899 | 12.943965 | unknown |
| Terminal Q ensemble | 2.011968 | 14.453001 | unknown |
| Uninstrumented planner work | 1.756955 | 12.621112 | unknown |

### arch-td-h200-orig30-n64-i3-h3

TD-MPC2 / cheetah-run / H200 — N=64, I=3, H=3, E=8.

**Total: 11.202703 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 31.8% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-0EsB7MhJ/horizon-3/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.154187 | 1.376335 | unknown |
| Policy prior (pi) | 2.192736 | 19.573277 | unknown |
| Latent dynamics (next) | 1.659573 | 14.814044 | unknown |
| Trajectory scoring (exclusive) | 2.193952 | 19.58413 | unknown |
| Reward head | 1.145867 | 10.228484 | unknown |
| Terminal Q ensemble | 2.138144 | 19.085966 | unknown |
| Uninstrumented planner work | 1.718244 | 15.337764 | unknown |

### arch-td-h200-orig30-n64-i3-h7

TD-MPC2 / cheetah-run / H200 — N=64, I=3, H=7, E=8.

**Total: 19.046615 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 57.3% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-0EsB7MhJ/horizon-7/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.149184 | 0.783257 | unknown |
| Policy prior (pi) | 3.585248 | 18.823545 | unknown |
| Latent dynamics (next) | 4.076192 | 21.401136 | unknown |
| Trajectory scoring (exclusive) | 4.293845 | 22.543877 | unknown |
| Reward head | 2.571691 | 13.502088 | unknown |
| Terminal Q ensemble | 2.2104 | 11.605212 | unknown |
| Uninstrumented planner work | 2.160055 | 11.340884 | unknown |

### arch-td-h200-orig30-n64-i1-h5

TD-MPC2 / cheetah-run / H200 — N=64, I=1, H=5, E=8.

**Total: 6.621876 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 32.8% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-0EsB7MhJ/iterations-1/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.1392 | 2.102123 | unknown |
| Policy prior (pi) | 1.929365 | 29.136234 | unknown |
| Latent dynamics (next) | 1.201867 | 18.149942 | unknown |
| Trajectory scoring (exclusive) | 0.943765 | 14.252234 | unknown |
| Reward head | 0.537312 | 8.114196 | unknown |
| Terminal Q ensemble | 0.685013 | 10.344702 | unknown |
| Uninstrumented planner work | 1.185353 | 17.900567 | unknown |

### arch-td-h200-orig30-n64-i6-h5

TD-MPC2 / cheetah-run / H200 — N=64, I=6, H=5, E=8.

**Total: 27.173637 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 36.0% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-0EsB7MhJ/iterations-6/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.154688 | 0.569258 | unknown |
| Policy prior (pi) | 4.060896 | 14.944249 | unknown |
| Latent dynamics (next) | 5.123851 | 18.855962 | unknown |
| Trajectory scoring (exclusive) | 6.70144 | 24.66155 | unknown |
| Reward head | 3.823936 | 14.072227 | unknown |
| Terminal Q ensemble | 4.349344 | 16.005748 | unknown |
| Uninstrumented planner work | 2.959482 | 10.891006 | unknown |

### arch-td-h200-diag300-n64-i3-h5

TD-MPC2 / cheetah-run / H200 — N=64, I=3, H=5, E=8.

**Total: 12.366388 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 33.2% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/baseline/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.125515 | 1.014966 | unknown |
| Policy prior (pi) | 2.390197 | 19.328177 | unknown |
| Latent dynamics (next) | 2.255765 | 18.241101 | unknown |
| Trajectory scoring (exclusive) | 2.636512 | 21.319984 | unknown |
| Reward head | 1.50976 | 12.208577 | unknown |
| Terminal Q ensemble | 1.798891 | 14.546613 | unknown |
| Uninstrumented planner work | 1.649748 | 13.340582 | unknown |

### arch-td-h200-diag300-n256-i3-h5

TD-MPC2 / cheetah-run / H200 — N=256, I=3, H=5, E=8.

**Total: 15.951582 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 55.8% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/samples-256/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.163883 | 1.027376 | unknown |
| Policy prior (pi) | 2.966741 | 18.598415 | unknown |
| Latent dynamics (next) | 3.005995 | 18.844493 | unknown |
| Trajectory scoring (exclusive) | 3.449472 | 21.62464 | unknown |
| Reward head | 2.127072 | 13.334552 | unknown |
| Terminal Q ensemble | 2.099189 | 13.159757 | unknown |
| Uninstrumented planner work | 2.13923 | 13.410768 | unknown |

### arch-td-h200-diag300-n1024-i3-h5

TD-MPC2 / cheetah-run / H200 — N=1024, I=3, H=5, E=8.

**Total: 16.012733 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 56.7% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/samples-1024/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.152384 | 0.951643 | unknown |
| Policy prior (pi) | 2.9632 | 18.505273 | unknown |
| Latent dynamics (next) | 3.026891 | 18.903023 | unknown |
| Trajectory scoring (exclusive) | 3.530006 | 22.04499 | unknown |
| Reward head | 2.140288 | 13.366163 | unknown |
| Terminal Q ensemble | 2.175989 | 13.589118 | unknown |
| Uninstrumented planner work | 2.023976 | 12.63979 | unknown |

### arch-td-h200-diag300-n64-i3-h3

TD-MPC2 / cheetah-run / H200 — N=64, I=3, H=3, E=8.

**Total: 10.228795 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 38.5% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/horizon-3/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.149803 | 1.464519 | unknown |
| Policy prior (pi) | 2.020064 | 19.748797 | unknown |
| Latent dynamics (next) | 1.502379 | 14.687738 | unknown |
| Trajectory scoring (exclusive) | 2.005099 | 19.602491 | unknown |
| Reward head | 1.048875 | 10.254137 | unknown |
| Terminal Q ensemble | 1.890848 | 18.48554 | unknown |
| Uninstrumented planner work | 1.611729 | 15.756778 | unknown |

### arch-td-h200-diag300-n64-i3-h7

TD-MPC2 / cheetah-run / H200 — N=64, I=3, H=7, E=8.

**Total: 16.567368 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 33.6% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/horizon-7/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.138112 | 0.833639 | unknown |
| Policy prior (pi) | 3.070571 | 18.533847 | unknown |
| Latent dynamics (next) | 3.430795 | 20.708145 | unknown |
| Trajectory scoring (exclusive) | 3.796011 | 22.912574 | unknown |
| Reward head | 2.264587 | 13.668958 | unknown |
| Terminal Q ensemble | 1.904384 | 11.494789 | unknown |
| Uninstrumented planner work | 1.96291 | 11.848048 | unknown |

### arch-td-h200-diag300-n64-i1-h5

TD-MPC2 / cheetah-run / H200 — N=64, I=1, H=5, E=8.

**Total: 7.925136 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 47.7% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/iterations-1/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.162219 | 2.046888 | unknown |
| Policy prior (pi) | 2.255243 | 28.456832 | unknown |
| Latent dynamics (next) | 1.500448 | 18.932773 | unknown |
| Trajectory scoring (exclusive) | 1.14592 | 14.459311 | unknown |
| Reward head | 0.674891 | 8.515824 | unknown |
| Terminal Q ensemble | 0.747552 | 9.432671 | unknown |
| Uninstrumented planner work | 1.438864 | 18.155701 | unknown |

### arch-td-h200-diag300-n64-i6-h5

TD-MPC2 / cheetah-run / H200 — N=64, I=6, H=5, E=8.

**Total: 26.629994 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 42.4% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/iterations-6/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.147275 | 0.553041 | unknown |
| Policy prior (pi) | 3.903403 | 14.657918 | unknown |
| Latent dynamics (next) | 4.882336 | 18.333974 | unknown |
| Trajectory scoring (exclusive) | 6.631616 | 24.902807 | unknown |
| Reward head | 3.734699 | 14.024407 | unknown |
| Terminal Q ensemble | 4.324917 | 16.240775 | unknown |
| Uninstrumented planner work | 3.005748 | 11.287079 | unknown |

### arch-td-a40-grid-n1024-i3-h5

TD-MPC2 / cheetah-run / A40 — N=1024, I=3, H=5, E=8.

**Total: 23.800605 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 35.7% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-mWw8oczH/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.246443 | 1.035447 | unknown |
| Policy prior (pi) | 4.194304 | 17.622678 | unknown |
| Latent dynamics (next) | 5.110443 | 21.471902 | unknown |
| Trajectory scoring (exclusive) | 5.201579 | 21.854817 | unknown |
| Reward head | 3.378859 | 14.196524 | unknown |
| Terminal Q ensemble | 3.244373 | 13.631474 | unknown |
| Uninstrumented planner work | 2.424605 | 10.187158 | unknown |

### arch-td-a40-grid-n64-i6-h5

TD-MPC2 / cheetah-run / A40 — N=64, I=6, H=5, E=8.

**Total: 42.126942 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 34.2% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-eFE77ooh/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode observation | 0.196608 | 0.466704 | unknown |
| Policy prior (pi) | 5.821099 | 13.817995 | unknown |
| Latent dynamics (next) | 9.169579 | 21.766542 | unknown |
| Trajectory scoring (exclusive) | 11.05408 | 26.23993 | unknown |
| Reward head | 6.729728 | 15.974879 | unknown |
| Terminal Q ensemble | 5.234688 | 12.425986 | unknown |
| Uninstrumented planner work | 3.921161 | 9.307964 | unknown |

### arch-dino-a40-grid-n16-i3-h5

DINO-WM / PushT / A40 — N=16, I=3, H=5, E=8.

**Total: 787.311018 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 0.2% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-pusht/captures/platform-study-2026-11/study-dino-faV5e9Wg/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Preprocess | 1.037152 | 0.131733 | unknown |
| Encode observation | 130.900649 | 16.626295 | unknown |
| Rollout (exclusive) | 1.424369 | 0.180916 | unknown |
| Encode actions | 0.118784 | 0.015087 | unknown |
| Predictor | 651.112109 | 82.700749 | unknown |
| Goal scoring (exclusive) | 0.162133 | 0.020593 | unknown |
| Uninstrumented planner work | 2.555821 | 0.324627 | unknown |

### arch-dino-a40-grid-n64-i6-h5

DINO-WM / PushT / A40 — N=64, I=6, H=5, E=8.

**Total: 6111.05993 ms.** mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; instrumented pass adds 0.2% overhead; not clean latency. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-pusht/captures/platform-study-2026-11/study-dino-r9pK7Hnx/first_step-0.json)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Preprocess | 1.145984 | 0.018753 | unknown |
| Encode observation | 964.559538 | 15.783834 | unknown |
| Rollout (exclusive) | 9.596569 | 0.157036 | unknown |
| Encode actions | 0.268971 | 0.004401 | unknown |
| Predictor | 5130.093241 | 83.947683 | unknown |
| Goal scoring (exclusive) | 0.763221 | 0.012489 | unknown |
| Uninstrumented planner work | 4.632406 | 0.075804 | unknown |

### tyler-a40-dec04-n64-i3

DINO-WM / Reach-v3 / A40 — N=64, I=3, H=3, E=8.

**Total: 3106.746651 ms.** exclusive synchronized wall; not clean total. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-reachv3/2026-12-sweep/captures/measurements-run-24885164/n64-i3/diagnostics/stages.jsonl)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode candidate histories | 487.454169 | 15.690181 | unknown |
| Encode goal | 5.560068 | 0.178968 | unknown |
| Initialize search | 0.127137 | 0.004092 | unknown |
| Predict candidate futures | 2602.172927 | 83.758775 | unknown |
| Prepare inputs | 1.824802 | 0.058737 | unknown |
| Return action | 0.061251 | 0.001972 | unknown |
| Rollout assembly (unresolved split) | 6.753955 | 0.217396 | unknown |
| Sample candidates | 0.365273 | 0.011757 | unknown |
| Score and refit | 1.256933 | 0.040458 | unknown |
| Unattributed host/instrumentation | 1.170134 | 0.037664 | unknown |

### tyler-a40-dec04-n16-i3

DINO-WM / Reach-v3 / A40 — N=16, I=3, H=3, E=8.

**Total: 803.400732 ms.** exclusive synchronized wall; not clean total. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-reachv3/2026-12-sweep/captures/measurements-run-24885164/n16-i3/diagnostics/stages.jsonl)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode candidate histories | 128.366102 | 15.977842 | unknown |
| Encode goal | 5.579505 | 0.694486 | unknown |
| Initialize search | 0.120609 | 0.015012 | unknown |
| Predict candidate futures | 661.999993 | 82.399725 | unknown |
| Prepare inputs | 1.665976 | 0.207365 | unknown |
| Return action | 0.048634 | 0.006054 | unknown |
| Rollout assembly (unresolved split) | 3.228421 | 0.401844 | unknown |
| Sample candidates | 0.335578 | 0.04177 | unknown |
| Score and refit | 1.001069 | 0.124604 | unknown |
| Unattributed host/instrumentation | 1.054845 | 0.131297 | unknown |

### tyler-a40-dec04-n64-i1

DINO-WM / Reach-v3 / A40 — N=64, I=1, H=3, E=8.

**Total: 1036.062585 ms.** exclusive synchronized wall; not clean total. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-reachv3/2026-12-sweep/captures/measurements-run-24885164/n64-i1/diagnostics/stages.jsonl)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode candidate histories | 160.830469 | 15.523239 | unknown |
| Encode goal | 5.629873 | 0.543391 | unknown |
| Initialize search | 0.111936 | 0.010804 | unknown |
| Predict candidate futures | 864.304026 | 83.42199 | unknown |
| Prepare inputs | 1.616641 | 0.156037 | unknown |
| Return action | 0.051723 | 0.004992 | unknown |
| Rollout assembly (unresolved split) | 2.36543 | 0.22831 | unknown |
| Sample candidates | 0.123585 | 0.011928 | unknown |
| Score and refit | 0.41109 | 0.039678 | unknown |
| Unattributed host/instrumentation | 0.617813 | 0.059631 | unknown |

### tyler-a40-dec04-n256-i3

DINO-WM / Reach-v3 / A40 — N=256, I=3, H=3, E=8.

**Total: 12372.940228 ms.** exclusive synchronized wall; not clean total. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-reachv3/2026-12-sweep/captures/measurements-run-24885164/n256-i3/diagnostics/stages.jsonl)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode candidate histories | 1904.561931 | 15.392962 | unknown |
| Encode goal | 5.767049 | 0.04661 | unknown |
| Initialize search | 0.117827 | 0.000952 | unknown |
| Predict candidate futures | 10434.720701 | 84.335013 | unknown |
| Prepare inputs | 1.839564 | 0.014868 | unknown |
| Return action | 0.079198 | 0.00064 | unknown |
| Rollout assembly (unresolved split) | 21.238345 | 0.171652 | unknown |
| Sample candidates | 0.405207 | 0.003275 | unknown |
| Score and refit | 2.94583 | 0.023809 | unknown |
| Unattributed host/instrumentation | 1.264575 | 0.01022 | unknown |

### tyler-a40-dec04-n64-i6

DINO-WM / Reach-v3 / A40 — N=64, I=6, H=3, E=8.

**Total: 6186.889747 ms.** exclusive synchronized wall; not clean total. Sample: 1 process(es), 3 call(s). [source](evidence/dino-wm-reachv3/2026-12-sweep/captures/measurements-run-24885164/n64-i6/diagnostics/stages.jsonl)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Encode candidate histories | 971.282569 | 15.699044 | unknown |
| Encode goal | 5.785522 | 0.093513 | unknown |
| Initialize search | 0.128427 | 0.002076 | unknown |
| Predict candidate futures | 5189.18456 | 83.873881 | unknown |
| Prepare inputs | 1.649409 | 0.02666 | unknown |
| Return action | 0.061134 | 0.000988 | unknown |
| Rollout assembly (unresolved split) | 13.709542 | 0.22159 | unknown |
| Sample candidates | 0.72591 | 0.011733 | unknown |
| Score and refit | 2.456144 | 0.039699 | unknown |
| Unattributed host/instrumentation | 1.906529 | 0.030816 | unknown |

### vpal-a40-dec-dino-pusht

DINO-WM / PushT / A40 — N=64, I=3, H=3, E=30.

**Total: 1524.451627 ms.** sum of captured native GPU kernel durations; excludes CPU gaps/copies. Sample: 1 process(es), 1 call(s). [source](evidence/dino-wm-pusht/counters/a40-n64-i3-h3/analysis/stage_roofline.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| wm/predict_final | 759.15789 | 49.798752 | unknown |
| wm/predict_step_2 | 426.618163 | 27.985025 | unknown |
| wm/predict_step_1 | 167.739462 | 11.003266 | unknown |
| wm/initial_encode | 165.406495 | 10.850229 | unknown |
| goal_encode | 2.787082 | 0.182825 | unknown |
| wm/final_concat_separate | 0.952674 | 0.062493 | unknown |
| wm/action_replace_concat_2 | 0.783747 | 0.051412 | unknown |
| wm/action_replace_concat_1 | 0.524768 | 0.034423 | unknown |
| cem/objective | 0.36397 | 0.023875 | unknown |
| cem/update_distribution | 0.04432 | 0.002907 | unknown |
| cem/sort_topk | 0.041152 | 0.002699 | unknown |
| cem/sample_actions | 0.019168 | 0.001257 | unknown |
| cem/expand_inputs | 0.010464 | 0.000686 | unknown |
| cem/init | 0.002272 | 0.000149 | unknown |

### vpal-a40-dec-dino-reach

DINO-WM / Reach-v3 / A40 — N=64, I=3, H=3, E=8.

**Total: 2767.877758 ms.** sum of captured native GPU kernel durations; excludes CPU gaps/copies. Sample: 1 process(es), 1 call(s). [source](evidence/dino-wm-reachv3/counters/a40-n64-i3-h3/analysis/stage_roofline.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| predict_window | 2288.79192 | 82.691221 | unknown |
| encode_observation | 470.899634 | 17.013021 | unknown |
| candidate_rollout | 4.523792 | 0.163439 | unknown |
| encode_goal | 2.798313 | 0.1011 | unknown |
| goal_scoring | 0.612162 | 0.022117 | unknown |
| elite_selection_and_distribution_update | 0.103777 | 0.003749 | unknown |
| encode_actions | 0.082368 | 0.002976 | unknown |
| candidate_sampling | 0.034112 | 0.001232 | unknown |
| encode_proprioception | 0.02944 | 0.001064 | unknown |
| candidate_preparation | 0.00224 | 0.000081 | unknown |

### Missing stage decompositions

| Workload / source | Missing evidence |
| --- | --- |
| H200, all workloads | Architecture PushT and cheetah-run have instrumented-pass stage shares (one process). No H200 counters, energy, or Reach-v2/Reach-v3 captures. |
| Architecture cheetah-run | Stage maps use exclusive CUDA-stream ranges plus an uninstrumented remainder; their timing domain differs from cyz4's CUDA-event groups. |
| Architecture PushT | Instrumented-pass denominators include profiling overhead; they are not clean latency. |
| vpal2 A40 historical | Original batch-1 profiles lack planner shares; newer DINO captures above provide complete native GPU kernel shares, excluding host gaps and copies. |
| vpal2 A100 | Clean planner calls and separate microbenchmarks; no measured planner-stage breakdown. |

## Hardware counters

TD Reach/cyz4 counter rows use I=6/H=3 and occurrence-weighted cold replay. Coverage is native kernel-time coverage, not FLOP/byte coverage. Architecture coverage describes one selected invocation; its copy reference is not a universal measured DRAM ceiling.

| Dataset | Stage | FLOP/B | TFLOP/s | DRAM GB/s | Coverage % | Roofline side | Applicable roof % | Class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| td-reach-a40-n256-i6-h3 | Encode observation | 0.469881 | 0.015636 | 33.276836 | 100 | memory-side | 5.924127 | unknown |
| td-reach-a40-n256-i6-h3 | Prepare proposals | 11.7465 | 0.536998 | 45.715574 | 100 | memory-side | 8.138541 | unknown |
| td-reach-a40-n256-i6-h3 | Sample candidates | 2.091951 | 0.015151 | 7.242553 | 100 | memory-side | 1.28936 | unknown |
| td-reach-a40-n256-i6-h3 | Roll out and score | 38.042963 | 3.668292 | 96.424993 | 100 | memory-side | 17.166113 | unknown |
| td-reach-a40-n256-i6-h3 | Estimate tail | 22.097981 | 3.498887 | 158.335146 | 100 | memory-side | 28.187703 | unknown |
| td-reach-a40-n256-i6-h3 | Update distribution | 0.012519 | 0.000086 | 6.905649 | 100 | memory-side | 1.229382 | unknown |
| td-reach-a40-n256-i6-h3 | Select action | 0.099441 | 0.000559 | 5.620651 | 100 | memory-side | 1.00062 | unknown |
| td-reach-a40-n512-i6-h3 | Encode observation | 0.470041 | 0.015354 | 32.665742 | 100 | memory-side | 5.815337 | unknown |
| td-reach-a40-n512-i6-h3 | Prepare proposals | 11.64037 | 0.538042 | 46.222111 | 100 | memory-side | 8.228717 | unknown |
| td-reach-a40-n512-i6-h3 | Sample candidates | 2.871434 | 0.031831 | 11.08547 | 100 | memory-side | 1.973497 | unknown |
| td-reach-a40-n512-i6-h3 | Roll out and score | 40.318238 | 5.561809 | 137.947713 | 100 | compute-side | 25.04058 | unknown |
| td-reach-a40-n512-i6-h3 | Estimate tail | 22.553058 | 5.745679 | 254.762728 | 100 | memory-side | 45.354277 | mixed |
| td-reach-a40-n512-i6-h3 | Update distribution | 0.012273 | 0.000085 | 6.90452 | 100 | memory-side | 1.229181 | unknown |
| td-reach-a40-n512-i6-h3 | Select action | 0.101137 | 0.000555 | 5.489409 | 100 | memory-side | 0.977255 | unknown |
| td-reach-a40-n1024-i6-h3 | Encode observation | 0.467895 | 0.015527 | 33.183731 | 100 | memory-side | 5.907552 | unknown |
| td-reach-a40-n1024-i6-h3 | Prepare proposals | 11.205293 | 0.536931 | 47.917601 | 100 | memory-side | 8.530558 | unknown |
| td-reach-a40-n1024-i6-h3 | Sample candidates | 3.538935 | 0.064511 | 18.228814 | 100 | memory-side | 3.245195 | unknown |
| td-reach-a40-n1024-i6-h3 | Roll out and score | 39.397362 | 7.335556 | 186.19409 | 98.327888 | memory-side | 33.147307 | unknown |
| td-reach-a40-n1024-i6-h3 | Estimate tail | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a40-n1024-i6-h3 | Update distribution | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a40-n1024-i6-h3 | Select action | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a40-n256-i6-h3 | Encode observation | 0.470455 | 0.015047 | 31.98317 | 100 | memory-side | 5.691992 | unknown |
| cyz4-cheetah-a40-n256-i6-h3 | Prepare proposals | 11.709435 | 0.526961 | 45.003131 | 100 | memory-side | 8.009133 | unknown |
| cyz4-cheetah-a40-n256-i6-h3 | Sample candidates | 2.659278 | 0.023864 | 8.973913 | 100 | memory-side | 1.597072 | unknown |
| cyz4-cheetah-a40-n256-i6-h3 | Roll out and score | 38.585728 | 3.703523 | 95.981684 | 100 | memory-side | 17.081702 | unknown |
| cyz4-cheetah-a40-n256-i6-h3 | Estimate tail | 22.29586 | 3.500936 | 157.021793 | 100 | memory-side | 27.944909 | unknown |
| cyz4-cheetah-a40-n256-i6-h3 | Update distribution | 0.016388 | 0.000115 | 6.992629 | 100 | memory-side | 1.244467 | unknown |
| cyz4-cheetah-a40-n256-i6-h3 | Select action | 0.100728 | 0.000561 | 5.573844 | 100 | memory-side | 0.991968 | unknown |
| cyz4-cheetah-a40-n512-i6-h3 | Encode observation | 0.47261 | 0.01511 | 31.971831 | 100 | memory-side | 5.689974 | unknown |
| cyz4-cheetah-a40-n512-i6-h3 | Prepare proposals | 11.664689 | 0.52638 | 45.125897 | 100 | memory-side | 8.030981 | unknown |
| cyz4-cheetah-a40-n512-i6-h3 | Sample candidates | 3.174635 | 0.048587 | 15.304721 | 100 | memory-side | 2.723756 | unknown |
| cyz4-cheetah-a40-n512-i6-h3 | Roll out and score | 40.70497 | 5.553506 | 136.433114 | 100 | compute-side | 24.386269 | unknown |
| cyz4-cheetah-a40-n512-i6-h3 | Estimate tail | 22.454829 | 5.729668 | 255.164176 | 100 | memory-side | 45.411147 | mixed |
| cyz4-cheetah-a40-n512-i6-h3 | Update distribution | 0.016354 | 0.000111 | 6.810746 | 100 | memory-side | 1.212097 | unknown |
| cyz4-cheetah-a40-n512-i6-h3 | Select action | 0.102049 | 0.00055 | 5.392265 | 100 | memory-side | 0.959653 | unknown |
| cyz4-cheetah-a40-n1024-i6-h3 | Encode observation | 0.469878 | 0.015089 | 32.112518 | 100 | memory-side | 5.715012 | unknown |
| cyz4-cheetah-a40-n1024-i6-h3 | Prepare proposals | 11.13594 | 0.524098 | 47.063622 | 100 | memory-side | 8.375835 | unknown |
| cyz4-cheetah-a40-n1024-i6-h3 | Sample candidates | 3.737358 | 0.095372 | 25.518672 | 100 | memory-side | 4.541516 | unknown |
| cyz4-cheetah-a40-n1024-i6-h3 | Roll out and score | 38.812211 | 7.246209 | 186.699207 | 100 | memory-side | 33.226549 | unknown |
| cyz4-cheetah-a40-n1024-i6-h3 | Estimate tail | 22.38795 | 7.170811 | 320.297787 | 100 | memory-side | 57.002868 | mixed |
| cyz4-cheetah-a40-n1024-i6-h3 | Update distribution | 0.016075 | 0.000107 | 6.679712 | 100 | memory-side | 1.188777 | unknown |
| cyz4-cheetah-a40-n1024-i6-h3 | Select action | 0.100161 | 0.000553 | 5.518313 | 100 | memory-side | 0.982085 | unknown |
| arch-td-a40-baseline | Candidate dynamics, N64 | 15.563568 | 1.727695 | 111.008916 | 100 | NA | NA | unknown |
| arch-td-a40-n1024-counter | Candidate dynamics, N1024 | 41.204149 | 8.082156 | 196.149087 | 100 | NA | NA | unknown |
| arch-dino-a40-baseline | Predictor, one early window | 21.961935 | 10.335176 | 470.594956 | 100 | NA | NA | mixed |
| vpal-a40-dec-dino-pusht | wm/predict_final | 21.892998 | 10.141981 | 463.252264 | 100 | memory-side | 82.470743 | unknown |
| vpal-a40-dec-dino-pusht | wm/predict_step_2 | 26.412691 | 11.376761 | 430.730881 | 100 | memory-side | 76.681106 | unknown |
| vpal-a40-dec-dino-pusht | wm/predict_step_1 | 31.114434 | 12.07873 | 388.203445 | 100 | memory-side | 69.110135 | unknown |
| vpal-a40-dec-dino-pusht | wm/initial_encode | 34.019861 | 12.130229 | 356.563143 | 100 | memory-side | 63.477353 | unknown |
| vpal-a40-dec-dino-pusht | goal_encode | 39.36666 | 3.751267 | 95.290468 | 100 | memory-side | 16.964139 | unknown |
| vpal-a40-dec-dino-pusht | wm/final_concat_separate | 0 | NA | 620.415052 | 100 | memory-side | NA | unknown |
| vpal-a40-dec-dino-pusht | wm/action_replace_concat_2 | 0.001777 | 0.001018 | 572.693357 | 100 | memory-side | 101.954055 | unknown |
| vpal-a40-dec-dino-pusht | wm/action_replace_concat_1 | 0.002714 | 0.001532 | 564.56821 | 100 | memory-side | 100.507571 | unknown |
| vpal-a40-dec-dino-pusht | cem/objective | 0.213552 | 0.118535 | 555.062152 | 100 | memory-side | 98.81525 | unknown |
| vpal-a40-dec-dino-pusht | cem/update_distribution | 0.098313 | 0.000837 | 8.510297 | 100 | memory-side | 1.51505 | unknown |
| vpal-a40-dec-dino-pusht | cem/sort_topk | 0 | NA | 4.669366 | 100 | memory-side | NA | unknown |
| vpal-a40-dec-dino-pusht | cem/sample_actions | 3.088658 | 0.018262 | 5.912633 | 100 | memory-side | 1.0526 | unknown |
| vpal-a40-dec-dino-pusht | cem/expand_inputs | 0 | NA | 191.276486 | 100 | memory-side | NA | unknown |
| vpal-a40-dec-dino-pusht | cem/init | 0 | NA | 1.889764 | 100 | memory-side | NA | unknown |
| vpal-a40-dec-dino-reach | predict_window | 21.9059 | 10.189902 | 465.167018 | 100 | memory-side | 82.811618 | unknown |
| vpal-a40-dec-dino-reach | encode_observation | 35.046939 | 12.836791 | 366.274237 | 100 | memory-side | 65.206176 | unknown |
| vpal-a40-dec-dino-reach | candidate_rollout | 0 | NA | 610.59283 | 100 | memory-side | NA | unknown |
| vpal-a40-dec-dino-reach | encode_goal | 39.213555 | 3.75726 | 95.815346 | 100 | memory-side | 17.057581 | unknown |
| vpal-a40-dec-dino-reach | goal_scoring | 0.173279 | 0.093309 | 538.487817 | 100 | memory-side | 95.864595 | unknown |
| vpal-a40-dec-dino-reach | elite_selection_and_distribution_update | 0.007483 | 0.000052 | 7.009714 | 100 | memory-side | 1.247908 | unknown |
| vpal-a40-dec-dino-reach | encode_actions | 0.461191 | 0.002958 | 6.412961 | 100 | memory-side | 1.141671 | unknown |
| vpal-a40-dec-dino-reach | candidate_sampling | 0.918715 | 0.004011 | 4.365887 | 100 | memory-side | 0.77724 | unknown |
| vpal-a40-dec-dino-reach | encode_proprioception | 0.775301 | 0.005448 | 7.026455 | 100 | memory-side | 1.250889 | unknown |
| vpal-a40-dec-dino-reach | candidate_preparation | 0 | NA | 2.196721 | 100 | memory-side | NA | unknown |

### Selected kernel evidence

These extrema identify individual measured kernels, not a stage time split. Classification denotes supporting evidence near an empirical reference, not a universal saturation threshold. Exact symbols and references are in [tables/kernel_evidence.csv](tables/kernel_evidence.csv).

| Dataset | Selected metric | Rate | Unit | Reference | Reference % | Interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| td-reach-a40-n256-i6-h3 | highest scalar FP32 rate in terminal Q | 9.752827 | TFLOP/s | 22.211182 | 43.909536 | unknown |
| td-reach-a40-n256-i6-h3 | highest DRAM rate in terminal Q | 481.450151 | GB/s | 561.717097 | 85.710432 | unknown |
| td-reach-a40-n512-i6-h3 | highest scalar FP32 rate in terminal Q | 18.347401 | TFLOP/s | 22.211182 | 82.604343 | compute-bound evidence |
| td-reach-a40-n512-i6-h3 | highest DRAM rate in terminal Q | 602.756364 | GB/s | 561.717097 | 107.306038 | memory-bound evidence |
| cyz4-cheetah-a40-n256-i6-h3 | highest scalar FP32 rate in terminal Q | 9.726131 | TFLOP/s | 22.773085 | 42.708888 | unknown |
| cyz4-cheetah-a40-n256-i6-h3 | highest DRAM rate in terminal Q | 483.927928 | GB/s | 561.897669 | 86.123854 | unknown |
| cyz4-cheetah-a40-n512-i6-h3 | highest scalar FP32 rate in terminal Q | 18.152133 | TFLOP/s | 22.773085 | 79.708712 | compute-bound evidence |
| cyz4-cheetah-a40-n512-i6-h3 | highest DRAM rate in terminal Q | 595.434862 | GB/s | 561.897669 | 105.968559 | memory-bound evidence |
| cyz4-cheetah-a40-n1024-i6-h3 | highest scalar FP32 rate in terminal Q | 19.005885 | TFLOP/s | 22.773085 | 83.457665 | compute-bound evidence |
| cyz4-cheetah-a40-n1024-i6-h3 | highest DRAM rate in terminal Q | 607.952259 | GB/s | 561.897669 | 108.196259 | memory-bound evidence |

Architecture PushT A40: one reported predictor GEMM reached **22.49 TFLOP/s** against **22.59 TFLOP/s** (compute-bound evidence). Reported softmax DRAM rate ~649 GB/s exceeds the logical-copy reference ~560.86 GB/s; this does not establish a calibrated whole-stage bandwidth limit. [source](evidence/cross-model-comparisons/platform-study/gpu-study-results.md#10-bounded-counter-evidence)

## GPU energy

GPU only. Tyler raw telemetry is integrated with clipped linear trapezoids; gaps >0.5 s are excluded. Coverage remains explicit. No settled idle subtraction is available for Tyler November/December. An energy observation is tied to its own power pass, not a timed-call measurement.

### Whole decisions

| Dataset | Target | Block | Arm | Case | J/unit | Unit | Above-idle J/unit | Window s | Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| td-reach-a40-n512-i6-h3 | decision | 0 | NA | NA | 3.645364 | decision | 1.414476 | 10.942839 | NA |
| td-reach-a40-n512-i6-h3 | decision | 1 | NA | NA | 3.783837 | decision | 1.553286 | 10.941185 | NA |
| td-reach-a40-n512-i6-h3 | decision | 2 | NA | NA | 3.784547 | decision | 1.553394 | 10.944133 | NA |
| cyz4-cheetah-a40-n512-i6-h3 | decision | 0 | NA | NA | 3.44698 | decision | 1.249893 | 10.921575 | NA |
| cyz4-cheetah-a40-n512-i6-h3 | decision | 1 | NA | NA | 3.647976 | decision | 1.447079 | 10.94052 | NA |
| cyz4-cheetah-a40-n512-i6-h3 | decision | 2 | NA | NA | 3.645027 | decision | 1.444713 | 10.93762 | NA |
| tyler-a40-nov17-native | decision | 0 | NA | NA | 21751.800918 | decision | NA | 75.868523 | 1 |
| tyler-a40-dec01-comparison | decision | 0 | NA | NA | 888.263382 | decision | NA | 6.1372 | 1 |
| tyler-a40-dec01-comparison | decision | 1 | NA | NA | 900.401277 | decision | NA | 6.130689 | 1 |
| tyler-a40-dec01-comparison | decision | 2 | NA | NA | 892.293309 | decision | NA | 6.125247 | 1 |
| tyler-a40-dec04-n64-i3 | decision | 0 | NA | NA | 899.199128 | decision | NA | 6.150627 | 1 |
| tyler-a40-dec04-n64-i3 | decision | 1 | NA | NA | 900.887765 | decision | NA | 6.157813 | 1 |
| tyler-a40-dec04-n64-i3 | decision | 2 | NA | NA | 900.662511 | decision | NA | 6.153984 | 0.997682 |
| tyler-a40-dec04-n16-i3 | decision | 0 | NA | NA | 235.068653 | decision | NA | 5.539094 | 1 |
| tyler-a40-dec04-n16-i3 | decision | 1 | NA | NA | 238.316255 | decision | NA | 5.557433 | 1 |
| tyler-a40-dec04-n16-i3 | decision | 2 | NA | NA | 234.303651 | decision | NA | 5.566912 | 0.99341 |
| tyler-a40-dec04-n64-i1 | decision | 0 | NA | NA | 298.619896 | decision | NA | 5.136151 | 1 |
| tyler-a40-dec04-n64-i1 | decision | 1 | NA | NA | 298.95258 | decision | NA | 5.140836 | 1 |
| tyler-a40-dec04-n64-i1 | decision | 2 | NA | NA | 302.260229 | decision | NA | 5.148779 | 0.999072 |
| tyler-a40-dec04-n256-i3 | decision | 0 | NA | NA | 3562.482963 | decision | NA | 12.288433 | 1 |
| tyler-a40-dec04-n256-i3 | decision | 1 | NA | NA | 3571.746616 | decision | NA | 12.286609 | 1 |
| tyler-a40-dec04-n256-i3 | decision | 2 | NA | NA | 3585.07278 | decision | NA | 12.301544 | 0.997696 |
| tyler-a40-dec04-n64-i6 | decision | 0 | NA | NA | 1786.698973 | decision | NA | 6.154336 | 1 |
| tyler-a40-dec04-n64-i6 | decision | 1 | NA | NA | 1817.944307 | decision | NA | 6.152682 | 1 |
| tyler-a40-dec04-n64-i6 | decision | 2 | NA | NA | 1782.247033 | decision | NA | 6.149415 | 0.992351 |
| vpal-dec03-energy-dino-a40-n64-first_step | decision | 0 | native | first_step | 867.569 | decision | 601.83242 | NA | NA |
| vpal-dec03-energy-dino-a40-n64-first_step | decision | 1 | optimized | first_step | 778.814167 | decision | 540.418051 | NA | NA |
| vpal-dec03-energy-dino-a40-n64-first_step | decision | 2 | optimized | first_step | 780.371 | decision | 541.268809 | NA | NA |
| vpal-dec03-energy-dino-a40-n64-first_step | decision | 3 | native | first_step | 885.924 | decision | 618.066997 | NA | NA |
| vpal-dec03-energy-dino-a40-n64-first_step | decision | 4 | native | first_step | 893.1454 | decision | 624.03048 | NA | NA |
| vpal-dec03-energy-dino-a40-n64-first_step | decision | 5 | optimized | first_step | 798.038545 | decision | 556.969355 | NA | NA |
| vpal-dec03-energy-dino-a40-n64-warm_start | decision | 0 | native | warm_start | 871.659 | decision | 601.016482 | NA | NA |
| vpal-dec03-energy-dino-a40-n64-warm_start | decision | 1 | optimized | warm_start | 782.665667 | decision | 539.861752 | NA | NA |
| vpal-dec03-energy-dino-a40-n64-warm_start | decision | 2 | optimized | warm_start | 784.449167 | decision | 540.924248 | NA | NA |
| vpal-dec03-energy-dino-a40-n64-warm_start | decision | 3 | native | warm_start | 889.1107 | decision | 615.418914 | NA | NA |
| vpal-dec03-energy-dino-a40-n64-warm_start | decision | 4 | native | warm_start | 899.6253 | decision | 621.487652 | NA | NA |
| vpal-dec03-energy-dino-a40-n64-warm_start | decision | 5 | optimized | warm_start | 806.722909 | decision | 551.453208 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-first_step | decision | 0 | native | first_step | 3.241732 | decision | 1.365974 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-first_step | decision | 1 | optimized | first_step | 2.126631 | decision | 1.435725 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-first_step | decision | 2 | optimized | first_step | 2.15075 | decision | 1.459907 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-first_step | decision | 3 | native | first_step | 3.405167 | decision | 1.532075 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-first_step | decision | 4 | native | first_step | 3.39427 | decision | 1.525643 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-first_step | decision | 5 | optimized | first_step | 2.128147 | decision | 1.437522 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-warm_start | decision | 0 | native | warm_start | 3.338823 | decision | 1.432315 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-warm_start | decision | 1 | optimized | warm_start | 2.131603 | decision | 1.431091 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-warm_start | decision | 2 | optimized | warm_start | 2.133478 | decision | 1.433087 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-warm_start | decision | 3 | native | warm_start | 3.404755 | decision | 1.499439 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-warm_start | decision | 4 | native | warm_start | 3.36711 | decision | 1.464464 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-warm_start | decision | 5 | optimized | warm_start | 2.151758 | decision | 1.445001 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-first_step | decision | 0 | native | first_step | 1.619081 | decision | 0.231821 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-first_step | decision | 1 | optimized | first_step | 0.481632 | decision | 0.203954 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-first_step | decision | 2 | optimized | first_step | 0.489147 | decision | 0.211505 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-first_step | decision | 3 | native | first_step | 1.675842 | decision | 0.288009 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-first_step | decision | 4 | native | first_step | 1.697856 | decision | 0.280835 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-first_step | decision | 5 | optimized | first_step | 0.492594 | decision | 0.214544 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-warm_start | decision | 0 | native | warm_start | 1.676656 | decision | 0.242391 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-warm_start | decision | 1 | optimized | warm_start | 0.488363 | decision | 0.204657 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-warm_start | decision | 2 | optimized | warm_start | 0.497657 | decision | 0.21404 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-warm_start | decision | 3 | native | warm_start | 1.680523 | decision | 0.269955 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-warm_start | decision | 4 | native | warm_start | 1.677919 | decision | 0.261544 | NA | NA |
| vpal-dec03-energy-tdmpc2-a40-n64-warm_start | decision | 5 | optimized | warm_start | 0.492336 | decision | 0.208828 | NA | NA |

### Isolated stages and components

Bundles replay all occurrences of one stage from a captured decision. Tyler fixtures replay one selected invocation. Nested predictor/attention/GEMM fixtures overlap. **Isolated energy rows do not form an additive decomposition of native decision energy.**

| Dataset | Target | Block | Arm | Case | J/unit | Unit | Above-idle J/unit | Window s | Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| td-reach-a40-n512-i6-h3 | Encode observation | mean of 3 consecutive blocks | NA | NA | 0.011606 | bundle | 0.000528 | NA | NA |
| td-reach-a40-n512-i6-h3 | Prepare proposals | mean of 3 consecutive blocks | NA | NA | 0.189149 | bundle | 0.017837 | NA | NA |
| td-reach-a40-n512-i6-h3 | Sample candidates | mean of 3 consecutive blocks | NA | NA | 0.030824 | bundle | 0.001877 | NA | NA |
| td-reach-a40-n512-i6-h3 | Roll out and score | mean of 3 consecutive blocks | NA | NA | 1.564848 | bundle | 0.682318 | NA | NA |
| td-reach-a40-n512-i6-h3 | Estimate tail | mean of 3 consecutive blocks | NA | NA | 1.264926 | bundle | 0.534676 | NA | NA |
| td-reach-a40-n512-i6-h3 | Update distribution | mean of 3 consecutive blocks | NA | NA | 0.138669 | bundle | 0.010326 | NA | NA |
| td-reach-a40-n512-i6-h3 | Select action | mean of 3 consecutive blocks | NA | NA | 0.011163 | bundle | 0.00062 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Encode observation | mean of 3 consecutive blocks | NA | NA | 0.011724 | bundle | 0.000443 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Prepare proposals | mean of 3 consecutive blocks | NA | NA | 0.186793 | bundle | 0.014986 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Sample candidates | mean of 3 consecutive blocks | NA | NA | 0.030209 | bundle | 0.001967 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Roll out and score | mean of 3 consecutive blocks | NA | NA | 1.589747 | bundle | 0.702759 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Estimate tail | mean of 3 consecutive blocks | NA | NA | 1.271118 | bundle | 0.543591 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Update distribution | mean of 3 consecutive blocks | NA | NA | 0.134897 | bundle | 0.010013 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Select action | mean of 3 consecutive blocks | NA | NA | 0.011061 | bundle | 0.000662 | NA | NA |
| tyler-a40-dec01-comparison | history_encoder | 0 | NA | NA | 48.292893 | selected isolated invocation | NA | 5.001519 | 1 |
| tyler-a40-dec01-comparison | history_encoder | 1 | NA | NA | 48.287516 | selected isolated invocation | NA | 5.003816 | 1 |
| tyler-a40-dec01-comparison | history_encoder | 2 | NA | NA | 48.301496 | selected isolated invocation | NA | 5.005139 | 1 |
| tyler-a40-dec01-comparison | predictor_early | 0 | NA | NA | 83.007717 | selected isolated invocation | NA | 5.141135 | 1 |
| tyler-a40-dec01-comparison | predictor_early | 1 | NA | NA | 82.705819 | selected isolated invocation | NA | 5.14123 | 1 |
| tyler-a40-dec01-comparison | predictor_early | 2 | NA | NA | 83.085255 | selected isolated invocation | NA | 5.142287 | 1 |
| tyler-a40-dec01-comparison | predictor_late | 0 | NA | NA | 82.642866 | selected isolated invocation | NA | 5.149742 | 1 |
| tyler-a40-dec01-comparison | predictor_late | 1 | NA | NA | 82.653478 | selected isolated invocation | NA | 5.151082 | 1 |
| tyler-a40-dec01-comparison | predictor_late | 2 | NA | NA | 82.675438 | selected isolated invocation | NA | 5.153257 | 1 |
| tyler-a40-dec01-comparison | predictor_attention | 0 | NA | NA | 11.130603 | selected isolated invocation | NA | 5.027848 | 1 |
| tyler-a40-dec01-comparison | predictor_attention | 1 | NA | NA | 11.048684 | selected isolated invocation | NA | 5.028901 | 1 |
| tyler-a40-dec01-comparison | predictor_attention | 2 | NA | NA | 11.086821 | selected isolated invocation | NA | 5.031339 | 1 |
| tyler-a40-dec01-comparison | predictor_gemm | 0 | NA | NA | 1.122492 | selected isolated invocation | NA | 5.002554 | 1 |
| tyler-a40-dec01-comparison | predictor_gemm | 1 | NA | NA | 1.131642 | selected isolated invocation | NA | 5.002039 | 1 |
| tyler-a40-dec01-comparison | predictor_gemm | 2 | NA | NA | 1.130485 | selected isolated invocation | NA | 5.002262 | 0.997661 |
| tyler-a40-dec04-n64-i3 | history_encoder | 0 | NA | NA | 48.172448 | selected isolated invocation | NA | 5.026014 | 1 |
| tyler-a40-dec04-n64-i3 | history_encoder | 1 | NA | NA | 48.59637 | selected isolated invocation | NA | 5.038991 | 1 |
| tyler-a40-dec04-n64-i3 | history_encoder | 2 | NA | NA | 48.581281 | selected isolated invocation | NA | 5.040313 | 1 |
| tyler-a40-dec04-n64-i3 | predictor_early | 0 | NA | NA | 83.687465 | selected isolated invocation | NA | 5.168426 | 1 |
| tyler-a40-dec04-n64-i3 | predictor_early | 1 | NA | NA | 83.522341 | selected isolated invocation | NA | 5.166252 | 1 |
| tyler-a40-dec04-n64-i3 | predictor_early | 2 | NA | NA | 83.790158 | selected isolated invocation | NA | 5.166993 | 1 |
| tyler-a40-dec04-n64-i3 | predictor_late | 0 | NA | NA | 83.388759 | selected isolated invocation | NA | 5.178263 | 1 |
| tyler-a40-dec04-n64-i3 | predictor_late | 1 | NA | NA | 83.955673 | selected isolated invocation | NA | 5.182721 | 1 |
| tyler-a40-dec04-n64-i3 | predictor_late | 2 | NA | NA | 83.738692 | selected isolated invocation | NA | 5.183923 | 1 |
| tyler-a40-dec04-n64-i3 | predictor_attention | 0 | NA | NA | 11.133417 | selected isolated invocation | NA | 5.020355 | 1 |
| tyler-a40-dec04-n64-i3 | predictor_attention | 1 | NA | NA | 11.192083 | selected isolated invocation | NA | 5.022185 | 1 |
| tyler-a40-dec04-n64-i3 | predictor_attention | 2 | NA | NA | 11.240727 | selected isolated invocation | NA | 5.022412 | 1 |
| tyler-a40-dec04-n16-i3 | history_encoder | 0 | NA | NA | 12.786136 | selected isolated invocation | NA | 5.006075 | 1 |
| tyler-a40-dec04-n16-i3 | history_encoder | 1 | NA | NA | 12.960475 | selected isolated invocation | NA | 5.027487 | 1 |
| tyler-a40-dec04-n16-i3 | history_encoder | 2 | NA | NA | 12.962921 | selected isolated invocation | NA | 5.030344 | 1 |
| tyler-a40-dec04-n16-i3 | predictor_early | 0 | NA | NA | 21.93619 | selected isolated invocation | NA | 5.071813 | 1 |
| tyler-a40-dec04-n16-i3 | predictor_early | 1 | NA | NA | 21.984535 | selected isolated invocation | NA | 5.069358 | 1 |
| tyler-a40-dec04-n16-i3 | predictor_early | 2 | NA | NA | 21.912503 | selected isolated invocation | NA | 5.069144 | 1 |
| tyler-a40-dec04-n16-i3 | predictor_late | 0 | NA | NA | 21.962089 | selected isolated invocation | NA | 5.071294 | 1 |
| tyler-a40-dec04-n16-i3 | predictor_late | 1 | NA | NA | 21.969926 | selected isolated invocation | NA | 5.073059 | 1 |
| tyler-a40-dec04-n16-i3 | predictor_late | 2 | NA | NA | 21.962725 | selected isolated invocation | NA | 5.001426 | 1 |
| tyler-a40-dec04-n16-i3 | predictor_attention | 0 | NA | NA | 2.909754 | selected isolated invocation | NA | 5.001156 | 1 |
| tyler-a40-dec04-n16-i3 | predictor_attention | 1 | NA | NA | 2.929115 | selected isolated invocation | NA | 5.001817 | 1 |
| tyler-a40-dec04-n16-i3 | predictor_attention | 2 | NA | NA | 2.930613 | selected isolated invocation | NA | 5.002718 | 1 |
| tyler-a40-dec04-n16-i3 | predictor_gemm | 0 | NA | NA | 0.291509 | selected isolated invocation | NA | 5.000815 | 0.993327 |
| tyler-a40-dec04-n64-i1 | history_encoder | 0 | NA | NA | 48.738638 | selected isolated invocation | NA | 5.047945 | 1 |
| tyler-a40-dec04-n64-i1 | history_encoder | 1 | NA | NA | 48.794565 | selected isolated invocation | NA | 5.06223 | 1 |
| tyler-a40-dec04-n64-i1 | history_encoder | 2 | NA | NA | 48.849916 | selected isolated invocation | NA | 5.063027 | 1 |
| tyler-a40-dec04-n64-i1 | predictor_early | 0 | NA | NA | 83.21977 | selected isolated invocation | NA | 5.18186 | 1 |
| tyler-a40-dec04-n64-i1 | predictor_early | 1 | NA | NA | 83.976748 | selected isolated invocation | NA | 5.176638 | 1 |
| tyler-a40-dec04-n64-i1 | predictor_early | 2 | NA | NA | 84.240164 | selected isolated invocation | NA | 5.174139 | 1 |
| tyler-a40-dec04-n64-i1 | predictor_late | 0 | NA | NA | 83.482171 | selected isolated invocation | NA | 5.178937 | 1 |
| tyler-a40-dec04-n64-i1 | predictor_late | 1 | NA | NA | 83.793028 | selected isolated invocation | NA | 5.180446 | 1 |
| tyler-a40-dec04-n64-i1 | predictor_late | 2 | NA | NA | 84.053555 | selected isolated invocation | NA | 5.182495 | 1 |
| tyler-a40-dec04-n64-i1 | predictor_attention | 0 | NA | NA | 11.200075 | selected isolated invocation | NA | 5.016135 | 1 |
| tyler-a40-dec04-n64-i1 | predictor_attention | 1 | NA | NA | 11.178625 | selected isolated invocation | NA | 5.018059 | 1 |
| tyler-a40-dec04-n64-i1 | predictor_attention | 2 | NA | NA | 11.21597 | selected isolated invocation | NA | 5.018411 | 1 |
| tyler-a40-dec04-n256-i3 | history_encoder | 0 | NA | NA | 189.017299 | selected isolated invocation | NA | 5.06401 | 1 |
| tyler-a40-dec04-n256-i3 | history_encoder | 1 | NA | NA | 189.543957 | selected isolated invocation | NA | 5.061592 | 1 |
| tyler-a40-dec04-n256-i3 | history_encoder | 2 | NA | NA | 189.897588 | selected isolated invocation | NA | 5.06602 | 1 |
| tyler-a40-dec04-n256-i3 | predictor_early | 0 | NA | NA | 330.061135 | selected isolated invocation | NA | 5.78709 | 1 |
| tyler-a40-dec04-n256-i3 | predictor_early | 1 | NA | NA | 330.528753 | selected isolated invocation | NA | 5.794821 | 1 |
| tyler-a40-dec04-n256-i3 | predictor_early | 2 | NA | NA | 330.801397 | selected isolated invocation | NA | 5.798761 | 1 |
| tyler-a40-dec04-n256-i3 | predictor_late | 0 | NA | NA | 333.764509 | selected isolated invocation | NA | 5.808917 | 1 |
| tyler-a40-dec04-n256-i3 | predictor_late | 1 | NA | NA | 333.593768 | selected isolated invocation | NA | 5.809089 | 1 |
| tyler-a40-dec04-n256-i3 | predictor_late | 2 | NA | NA | 333.070455 | selected isolated invocation | NA | 5.809757 | 1 |
| tyler-a40-dec04-n256-i3 | predictor_attention | 0 | NA | NA | 43.615804 | selected isolated invocation | NA | 5.105226 | 0.991717 |
| tyler-a40-dec04-n64-i6 | history_encoder | 0 | NA | NA | 48.42895 | selected isolated invocation | NA | 5.043676 | 1 |
| tyler-a40-dec04-n64-i6 | history_encoder | 1 | NA | NA | 48.598853 | selected isolated invocation | NA | 5.043149 | 1 |
| tyler-a40-dec04-n64-i6 | history_encoder | 2 | NA | NA | 48.746634 | selected isolated invocation | NA | 5.046413 | 1 |
| tyler-a40-dec04-n64-i6 | predictor_early | 0 | NA | NA | 83.07329 | selected isolated invocation | NA | 5.168902 | 1 |
| tyler-a40-dec04-n64-i6 | predictor_early | 1 | NA | NA | 83.496085 | selected isolated invocation | NA | 5.169677 | 1 |
| tyler-a40-dec04-n64-i6 | predictor_early | 2 | NA | NA | 83.438059 | selected isolated invocation | NA | 5.171652 | 1 |
| tyler-a40-dec04-n64-i6 | predictor_late | 0 | NA | NA | 83.68427 | selected isolated invocation | NA | 5.183458 | 1 |
| tyler-a40-dec04-n64-i6 | predictor_late | 1 | NA | NA | 83.823987 | selected isolated invocation | NA | 5.18653 | 1 |
| tyler-a40-dec04-n64-i6 | predictor_late | 2 | NA | NA | 84.091344 | selected isolated invocation | NA | 5.185905 | 1 |
| tyler-a40-dec04-n64-i6 | predictor_attention | 0 | NA | NA | 11.168287 | selected isolated invocation | NA | 5.021443 | 0.996252 |
| vpal-dec03-cheetah-isolated-n1024-i6-h3 | Encode observation | NA | NA | NA | 0.012604 | bundle of all stage occurrences per decision | 0.000606 | NA | NA |
| vpal-dec03-cheetah-isolated-n1024-i6-h3 | Prepare proposals | NA | NA | NA | 0.201437 | bundle of all stage occurrences per decision | 0.018562 | NA | NA |
| vpal-dec03-cheetah-isolated-n1024-i6-h3 | Sample candidates | NA | NA | NA | 0.03266 | bundle of all stage occurrences per decision | 0.002549 | NA | NA |
| vpal-dec03-cheetah-isolated-n1024-i6-h3 | Roll out and score | NA | NA | NA | 2.324295 | bundle of all stage occurrences per decision | 1.3793 | NA | NA |
| vpal-dec03-cheetah-isolated-n1024-i6-h3 | Estimate tail | NA | NA | NA | 1.973086 | bundle of all stage occurrences per decision | 1.173067 | NA | NA |
| vpal-dec03-cheetah-isolated-n1024-i6-h3 | Update distribution | NA | NA | NA | 0.144054 | bundle of all stage occurrences per decision | 0.01047 | NA | NA |
| vpal-dec03-cheetah-isolated-n1024-i6-h3 | Select action | NA | NA | NA | 0.01139 | bundle of all stage occurrences per decision | 0.000678 | NA | NA |
| vpal-dec03-cheetah-isolated-n64-i3-h5 | Encode observation | NA | NA | NA | 0.012024 | bundle of all stage occurrences per decision | 0.000483 | NA | NA |
| vpal-dec03-cheetah-isolated-n64-i3-h5 | Prepare proposals | NA | NA | NA | 0.326722 | bundle of all stage occurrences per decision | 0.028942 | NA | NA |
| vpal-dec03-cheetah-isolated-n64-i3-h5 | Sample candidates | NA | NA | NA | 0.015127 | bundle of all stage occurrences per decision | 0.000979 | NA | NA |
| vpal-dec03-cheetah-isolated-n64-i3-h5 | Roll out and score | NA | NA | NA | 0.84273 | bundle of all stage occurrences per decision | 0.125151 | NA | NA |
| vpal-dec03-cheetah-isolated-n64-i3-h5 | Estimate tail | NA | NA | NA | 0.422573 | bundle of all stage occurrences per decision | 0.070398 | NA | NA |
| vpal-dec03-cheetah-isolated-n64-i3-h5 | Update distribution | NA | NA | NA | 0.070891 | bundle of all stage occurrences per decision | 0.005295 | NA | NA |
| vpal-dec03-cheetah-isolated-n64-i3-h5 | Select action | NA | NA | NA | 0.010953 | bundle of all stage occurrences per decision | 0.000679 | NA | NA |

## Measured interventions

Paired-pass baselines differ from clean baselines above. No energy savings are inferred from latency reductions.

| Dataset | Intervention | Baseline ms | Optimized ms | Reduction % | Processes | Pairs | Baseline J | Optimized J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| td-reach-a40-n512-i6-h3 | torch.inference_mode | 25.487606 | 23.974281 | 5.937493 | 3 | NA | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | torch.inference_mode | 25.713347 | 24.033856 | 6.531592 | 3 | NA | NA | NA |
| tyler-a40-nov17-comparison | within-decision visual/proprio history reuse | 3109.442431 | 2783.127996 | 10.494307 | 3 | 30 | NA | NA |
| tyler-a40-dec01-comparison | within-decision visual/proprio history reuse | 3063.664684 | 2743.822569 | 10.439854 | 3 | 30 | NA | NA |
| arch-td-a40-baseline | CUDA graph replay | 17.624879 | 3.508866 | 80.091404 | 3 | NA | NA | NA |
| arch-td-a40-grid-n1024-i3-h5 | CUDA graph replay | 18.060979 | 9.661596 | 46.505688 | 3 | NA | NA | NA |
| arch-td-a40-grid-n64-i6-h5 | CUDA graph replay | 31.250327 | 6.33967 | 79.713267 | 3 | NA | NA | NA |
| arch-td-h200-baseline | CUDA graph replay | 10.611801 | 3.097818 | 70.807799 | 3 | NA | NA | NA |
| arch-dino-a40-baseline | within-decision history reuse | 3091.2113 | 2765.424192 | 10.539141 | 3 | NA | NA | NA |
| arch-dino-h200-baseline | within-decision history reuse | 847.564587 | 739.271754 | 12.776942 | 3 | NA | NA | NA |
| vpal-dec03-energy-dino-a40-n64-first_step | history reuse | 3045.808699 | 2724.631097 | 10.544904 | 1 | 1 | 882.2128 | 785.741237 |
| vpal-dec03-energy-dino-a40-n64-warm_start | history reuse | 3051.29076 | 2731.980248 | 10.464768 | 1 | 1 | 886.798333 | 791.279247 |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-first_step | CUDA graph | 23.746207 | 8.683697 | 63.431226 | 1 | 1 | 3.347056 | 2.135176 |
| vpal-dec03-energy-tdmpc2-a40-n512-i6-h3-warm_start | CUDA graph | 23.79975 | 8.674173 | 63.553513 | 1 | 1 | 3.370229 | 2.138946 |
| vpal-dec03-energy-tdmpc2-a40-n64-first_step | CUDA graph | 18.078917 | 3.499444 | 80.64351 | 1 | 1 | 1.66426 | 0.487791 |
| vpal-dec03-energy-tdmpc2-a40-n64-warm_start | CUDA graph | 17.976745 | 3.494277 | 80.562235 | 1 | 1 | 1.678366 | 0.492785 |

## Memory

Separate-pass allocated peaks; capacity is not DRAM traffic. Raw bytes and additional memory fields are in [tables/memory.csv](tables/memory.csv).

| Dataset | Block | Cached | Peak allocated MiB |
| --- | --- | --- | --- |
| td-reach-a40-n256-i6-h3 | NA | NA | 52.684082 |
| td-reach-a40-n512-i6-h3 | NA | NA | 67.134277 |
| td-reach-a40-n1024-i6-h3 | NA | NA | 94.440918 |
| cyz4-cheetah-a40-n256-i6-h3 | NA | NA | 52.717285 |
| cyz4-cheetah-a40-n512-i6-h3 | NA | NA | 67.196777 |
| cyz4-cheetah-a40-n1024-i6-h3 | NA | NA | 94.577637 |
| tyler-a40-nov17-comparison | 0 | False | 4062.428223 |
| tyler-a40-nov17-candidates16 | 0 | False | 1150.851562 |
| tyler-a40-nov17-candidates256 | 0 | False | 15703.738281 |
| tyler-a40-nov17-iterations1 | 0 | False | 3946.433594 |
| tyler-a40-nov17-iterations6 | 0 | False | 4062.428223 |
| tyler-a40-nov17-comparison | 0 | True | 4118.435547 |
| tyler-a40-nov17-comparison | 1 | False | 4062.428223 |
| tyler-a40-nov17-candidates16 | 1 | False | 1150.851562 |
| tyler-a40-nov17-candidates256 | 1 | False | 15703.738281 |
| tyler-a40-nov17-iterations1 | 1 | False | 3946.433594 |
| tyler-a40-nov17-iterations6 | 1 | False | 4062.428223 |
| tyler-a40-nov17-comparison | 1 | True | 4118.435547 |
| tyler-a40-nov17-comparison | 2 | False | 4062.428223 |
| tyler-a40-nov17-candidates16 | 2 | False | 1150.851562 |
| tyler-a40-nov17-candidates256 | 2 | False | 15703.738281 |
| tyler-a40-nov17-iterations1 | 2 | False | 3946.433594 |
| tyler-a40-nov17-iterations6 | 2 | False | 4062.428223 |
| tyler-a40-nov17-comparison | 2 | True | 4118.435547 |
| tyler-a40-nov17-native | 0 | False | 18735.078613 |
| tyler-a40-nov17-comparison | 0 | False | 4061.428223 |
| tyler-a40-nov17-native | 0 | False | 18735.078613 |
| tyler-a40-dec01-comparison | 0 | False | 4062.428223 |
| tyler-a40-dec01-comparison | 1 | False | 4062.428223 |
| tyler-a40-dec01-comparison | 2 | False | 4062.428223 |
| tyler-a40-dec01-comparison | 0 | False | 4062.428223 |
| tyler-a40-dec01-comparison | 0 | True | 4118.435547 |
| tyler-a40-dec01-comparison | 1 | False | 4062.428223 |
| tyler-a40-dec01-comparison | 1 | True | 4118.435547 |
| tyler-a40-dec01-comparison | 2 | False | 4062.428223 |
| tyler-a40-dec01-comparison | 2 | True | 4118.435547 |
| vpal-a40-dino-component | NA | NA | 588.361816 |
| vpal-a40-td-component | NA | NA | 70.016602 |
| arch-dino-a40-baseline | NA | NA | 4065.158691 |
| arch-dino-h200-baseline | NA | NA | 4088.158203 |
| arch-td-a40-baseline | NA | NA | 41.732422 |
| arch-td-h200-baseline | NA | NA | 65.607422 |
| arch-dino-h200-grid-n16-i3-h5 | NA | NA | 1177.800293 |
| arch-dino-h200-grid-n64-i3-h5 | NA | NA | 4088.158691 |
| arch-dino-h200-grid-n256-i3-h5 | NA | NA | 15729.482422 |
| arch-dino-h200-grid-n64-i3-h3 | NA | NA | 3952.828613 |
| arch-dino-h200-grid-n64-i3-h7 | NA | NA | 4165.492188 |
| arch-dino-h200-grid-n64-i1-h5 | NA | NA | 3972.163574 |
| arch-dino-h200-grid-n64-i6-h5 | NA | NA | 4088.158691 |
| arch-td-h200-grid-n64-i3-h5 | NA | NA | 65.607422 |
| arch-td-h200-grid-n256-i3-h5 | NA | NA | 76.619141 |
| arch-td-h200-grid-n1024-i3-h5 | NA | NA | 118.584961 |
| arch-td-h200-grid-n64-i3-h3 | NA | NA | 65.599609 |
| arch-td-h200-grid-n64-i3-h7 | NA | NA | 65.615723 |
| arch-td-h200-grid-n64-i1-h5 | NA | NA | 65.604004 |
| arch-td-h200-grid-n64-i6-h5 | NA | NA | 65.607422 |
| arch-td-h200-orig30-n64-i3-h5 | NA | NA | 65.607422 |
| arch-td-h200-orig30-n256-i3-h5 | NA | NA | 76.619141 |
| arch-td-h200-orig30-n1024-i3-h5 | NA | NA | 118.584961 |
| arch-td-h200-orig30-n64-i3-h3 | NA | NA | 65.599609 |
| arch-td-h200-orig30-n64-i3-h7 | NA | NA | 65.615723 |
| arch-td-h200-orig30-n64-i1-h5 | NA | NA | 65.604004 |
| arch-td-h200-orig30-n64-i6-h5 | NA | NA | 65.607422 |
| arch-td-h200-diag300-n64-i3-h5 | NA | NA | 65.607422 |
| arch-td-h200-diag300-n256-i3-h5 | NA | NA | 76.619141 |
| arch-td-h200-diag300-n1024-i3-h5 | NA | NA | 118.584961 |
| arch-td-h200-diag300-n64-i3-h3 | NA | NA | 65.599609 |
| arch-td-h200-diag300-n64-i3-h7 | NA | NA | 65.615723 |
| arch-td-h200-diag300-n64-i1-h5 | NA | NA | 65.604004 |
| arch-td-h200-diag300-n64-i6-h5 | NA | NA | 65.607422 |
| arch-td-a40-grid-n1024-i3-h5 | NA | NA | 94.709961 |
| arch-td-a40-grid-n64-i6-h5 | NA | NA | 41.732422 |
| arch-dino-a40-grid-n16-i3-h5 | NA | NA | 1154.800293 |
| arch-dino-a40-grid-n64-i6-h5 | NA | NA | 4065.158691 |
| tyler-a40-dec04-n64-i3 | 0 | False | 4062.428223 |
| tyler-a40-dec04-n64-i3 | 1 | False | 4062.428223 |
| tyler-a40-dec04-n64-i3 | 2 | False | 4062.428223 |
| tyler-a40-dec04-n16-i3 | 0 | False | 1152.073242 |
| tyler-a40-dec04-n16-i3 | 1 | False | 1152.073242 |
| tyler-a40-dec04-n16-i3 | 2 | False | 1152.073242 |
| tyler-a40-dec04-n64-i1 | 0 | False | 3946.433594 |
| tyler-a40-dec04-n64-i1 | 1 | False | 3946.433594 |
| tyler-a40-dec04-n64-i1 | 2 | False | 3946.433594 |
| tyler-a40-dec04-n256-i3 | 0 | False | 15703.738281 |
| tyler-a40-dec04-n256-i3 | 1 | False | 15703.738281 |
| tyler-a40-dec04-n256-i3 | 2 | False | 15703.738281 |
| tyler-a40-dec04-n64-i6 | 0 | False | 4062.428223 |
| tyler-a40-dec04-n64-i6 | 1 | False | 4062.428223 |
| tyler-a40-dec04-n64-i6 | 2 | False | 4062.428223 |

## Component-only measurements

No full-planner denominator; no stage share or compute/memory bound is assigned. Historical duplicate summaries remain in CSV and original snapshots, with `duplicate_summary=true`.

### dino-wm-pusht · component-profiles · model_profile · 22681545 · dino_wm_profile.json

DINO-WM PushT / A40; allow_tf32=NA. [source](evidence/dino-wm-pusht/component-profiles/model_profile/22681545/dino_wm_profile.json)

| Component / parameter sweep | Batch | Precision | Mean ms | Median ms | p95 ms | Repeats |
| --- | --- | --- | --- | --- | --- | --- |
| world_model_rollout | NA | NA | 25.613025 | 25.571327 | 25.672705 | 100 |

### tdmpc2-cheetah · component-profiles · model_profile · 22681492 · tdmpc2_wm_profile.json

TD-MPC2 Cheetah Run 5M / A40; allow_tf32=NA. [source](evidence/tdmpc2-cheetah/component-profiles/model_profile/22681492/tdmpc2_wm_profile.json)

| Component / parameter sweep | Batch | Precision | Mean ms | Median ms | p95 ms | Repeats |
| --- | --- | --- | --- | --- | --- | --- |
| world_model_rollout | NA | NA | 1.374942 | 1.370112 | 1.385472 | 1000 |

## Source inventory and gaps

Our retained evidence is organized by [model and workload](evidence/README.md). Original repositories and measurement branches are credited in [References](../../REFERENCES.md).

| Source | Detailed tables / limits |
| --- | --- |
| mjbove2 Reach | [report](evidence/tdmpc2-reachv2/2026-10-18-completion/report.md); A40 N1024 tail/update/action counters absent; new H200 sweep has no captures. |
| cyz4 cheetah | [report](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/completion/report.md); A40 all seven counter groups covered at N256/512/1024; A100 counters unavailable; no H200 captures. |
| cyz4 isolated energy / shapes | [energy](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/stage-energy/stage_energy_summary.csv); [shapes](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/stage-energy/stage_shapes_summary.csv). |
| Architecture | [report](evidence/cross-model-comparisons/platform-study/gpu-study-results.md); [raw capture index](evidence/cross-model-comparisons/platform-study/README.md). Profiler traces and `.ncu-rep` binaries are not committed. No energy or power measured. H200 TD native grid has documented instability. |
| Tyler | A40 November: one native clean process / one diagnostic stage call. December: three diagnostic calls; original December-1 counter probe rejected `--units`. New December sweep counters are retained separately above. No committed H200 capture. |
| vpal2 | [index](evidence/cross-model-comparisons/original-index.md); historical A40 components plus new full DINO counter captures, paired decision energy, and isolated TD energy; A100 eight planner sweep cells, N600/I30 absent. No H200 captures. |

Reproducibility command: `python3 docs/results/scripts/build_data_report.py`. The analysis checks timing totals, input consistency, and recorded acceptance gates. Missing and failed measurements remain explicit.
