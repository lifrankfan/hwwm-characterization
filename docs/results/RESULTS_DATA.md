# A40 and H200 consolidated results

Branch snapshot: 2026-12-03T02:32:21.270098+00:00. Target branch: `tdmpc2-profiling-mjbove2`.

All five requested branches were inspected. **A40/H200 coverage is not complete across branches.** Missing measurements remain NA. H200 numbers currently come from architecture's committed reports; its raw artifacts are inaccessible.

| Analysis file | Contents |
| --- | --- |
| [graph_stages.csv](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/graph_stages.csv) | Flat A40/H200 stage data: model, task, GPU, configuration, stage ms, compatible total ms, share, bound evidence, and source. No join required. |
| [overview.csv](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/overview.csv) | All retained planner latency configurations, with GPU/scope fields. |
| [coverage.csv](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/coverage.csv) | Branch × workload × GPU availability, including missing cells. |
| [A100_REFERENCE.md](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/A100_REFERENCE.md) | A100 tables, kept separate from the primary analysis. |
| [datasets.csv](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/datasets.csv) | Full identities, precision, horizon semantics, measurement boundaries, and sources. |

## Contents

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

## Coverage

| Branch | Workload | A40 | H200 | A100 reference |
| --- | --- | --- | --- | --- |
| mjbove2 | TD-MPC2 / Reach-v2 | Planner measurements | Pending; no measurements | Planner measurements |
| tdmpc2-profiling-cyz4 | TD-MPC2 / cheetah-run | Planner measurements | Not found | Planner measurements |
| architecture-lifan3 | TD-MPC2 / cheetah-run | Report values; raw unavailable | Report values; raw unavailable | Not found |
| architecture-lifan3 | DINO-WM / PushT | Report values; raw unavailable | Report values; raw unavailable | Not found |
| tyler | DINO-WM / Reach-v3 | Planner measurements | Not found | Planner measurements |
| vpal2 | DINO-WM / PushT | Component only | Not found | Planner measurements |
| vpal2 | TD-MPC2 / cheetah-run | Component only | Not found | Component only |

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

Clean latency is the mean of process-block medians unless the source specifies one process. Energy is shown only when measured for that exact dataset. An isolated component is not a planner decision.

### A40 overview

| Dataset | Task | N | I | H | Clean ms | p95 ms | GPU J/decision | Processes | Calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [td-reach-a40-n1024-i6-h3](#td-reach-a40-n1024-i6-h3) | Reach-v2 | 1024 | 6 | 3 | 25.700002 | 26.012751 | NA | 3 | 300 |
| [td-reach-a40-n256-i6-h3](#td-reach-a40-n256-i6-h3) | Reach-v2 | 256 | 6 | 3 | 25.590163 | 25.832984 | NA | 3 | 300 |
| [td-reach-a40-n512-i12-h3](#td-reach-a40-n512-i12-h3) | Reach-v2 | 512 | 12 | 3 | 48.562867 | 48.949483 | NA | 3 | 300 |
| [td-reach-a40-n512-i3-h3](#td-reach-a40-n512-i3-h3) | Reach-v2 | 512 | 3 | 3 | 14.2318 | 14.452896 | NA | 3 | 300 |
| [td-reach-a40-n512-i6-h3](#td-reach-a40-n512-i6-h3) | Reach-v2 | 512 | 6 | 3 | 25.487606 | 25.804022 | 3.737916 | 3 | 300 |
| [td-candidate-control-a40-n512](#td-candidate-control-a40-n512) | Reach-v2 | 512 | 6 | 3 | 25.692198 | 25.953436 | NA | 3 | 300 |
| [cyz4-cheetah-a40-n1024-i6-h3](#cyz4-cheetah-a40-n1024-i6-h3) | cheetah-run | 1024 | 6 | 3 | 25.741244 | 26.007012 | NA | 3 | 300 |
| [cyz4-cheetah-a40-n256-i6-h3](#cyz4-cheetah-a40-n256-i6-h3) | cheetah-run | 256 | 6 | 3 | 25.36741 | 25.621299 | NA | 3 | 300 |
| [cyz4-cheetah-a40-n512-i12-h3](#cyz4-cheetah-a40-n512-i12-h3) | cheetah-run | 512 | 12 | 3 | 49.19512 | 49.622148 | NA | 3 | 300 |
| [cyz4-cheetah-a40-n512-i3-h3](#cyz4-cheetah-a40-n512-i3-h3) | cheetah-run | 512 | 3 | 3 | 14.340533 | 14.55135 | NA | 3 | 300 |
| [cyz4-cheetah-a40-n512-i6-h3](#cyz4-cheetah-a40-n512-i6-h3) | cheetah-run | 512 | 6 | 3 | 25.713347 | 26.024369 | 3.579995 | 3 | 300 |
| [cyz4-candidate-control-a40-n512](#cyz4-candidate-control-a40-n512) | cheetah-run | 512 | 6 | 3 | 25.920818 | 26.142518 | NA | 3 | 300 |
| [tyler-a40-nov17-comparison](#tyler-a40-nov17-comparison) | Reach-v3 | 64 | 3 | 3 | 3082.412925 | 3086.766233 | NA | 3 | 30 |
| tyler-a40-nov17-candidates16 | Reach-v3 | 16 | 3 | 3 | 797.617941 | 798.503043 | NA | 3 | 30 |
| tyler-a40-nov17-candidates256 | Reach-v3 | 256 | 3 | 3 | 12422.853459 | 12450.685263 | NA | 3 | 30 |
| tyler-a40-nov17-iterations1 | Reach-v3 | 64 | 1 | 3 | 1041.407402 | 1043.051827 | NA | 3 | 30 |
| tyler-a40-nov17-iterations6 | Reach-v3 | 64 | 6 | 3 | 6216.793617 | 6226.677308 | NA | 3 | 30 |
| [tyler-a40-nov17-native](#tyler-a40-nov17-native) | Reach-v3 | 300 | 10 | 5 | 76016.784463 | 76335.198725 | 21751.800918 | 1 | 10 |
| [tyler-a40-dec01-comparison](#tyler-a40-dec01-comparison) | Reach-v3 | 64 | 3 | 3 | 3051.552158 | 3054.497062 | 893.652656 | 3 | 30 |
| [arch-dino-a40-baseline](#arch-dino-a40-baseline) | PushT | 64 | 3 | 5 | 3071.08 | 3081.19 | NA | 3 | 90 |
| arch-td-a40-baseline | cheetah-run | 64 | 3 | 5 | 17.56 | 17.8 | NA | 3 | 90 |
| arch-td-a40-grid-n1024-i3-h5 | cheetah-run | 1024 | 3 | 5 | 17.34 | NA | NA | 3 | NA |
| arch-td-a40-grid-n64-i6-h5 | cheetah-run | 64 | 6 | 5 | 31.27 | NA | NA | 3 | NA |
| arch-dino-a40-grid-n16-i3-h5 | PushT | 16 | 3 | 5 | 786.93 | NA | NA | 3 | NA |
| arch-dino-a40-grid-n64-i6-h5 | PushT | 64 | 6 | 5 | 6107.67 | NA | NA | 3 | NA |

### H200 overview

| Dataset | Task | N | I | H | Clean ms | p95 ms | GPU J/decision | Processes | Calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arch-dino-h200-baseline | PushT | 64 | 3 | 5 | 840.03 | 841.21 | NA | 3 | 90 |
| arch-td-h200-baseline | cheetah-run | 64 | 3 | 5 | 9.73 | 10.75 | NA | 3 | 90 |
| arch-dino-h200-grid-n16-i3-h5 | PushT | 16 | 3 | 5 | 224.56 | NA | NA | 3 | 90 |
| arch-dino-h200-grid-n64-i3-h5 | PushT | 64 | 3 | 5 | 849.63 | NA | NA | 3 | 90 |
| arch-dino-h200-grid-n256-i3-h5 | PushT | 256 | 3 | 5 | 3296.78 | NA | NA | 3 | 90 |
| arch-dino-h200-grid-n64-i3-h3 | PushT | 64 | 3 | 3 | 396.22 | NA | NA | 3 | 90 |
| arch-dino-h200-grid-n64-i3-h7 | PushT | 64 | 3 | 7 | 1305.64 | NA | NA | 3 | 90 |
| arch-dino-h200-grid-n64-i1-h5 | PushT | 64 | 1 | 5 | 285.52 | NA | NA | 3 | 90 |
| arch-dino-h200-grid-n64-i6-h5 | PushT | 64 | 6 | 5 | 1697.15 | NA | NA | 3 | 90 |
| arch-td-h200-grid-n64-i3-h5 | cheetah-run | 64 | 3 | 5 | 11.27 | NA | NA | 3 | NA |
| arch-td-h200-grid-n256-i3-h5 | cheetah-run | 256 | 3 | 5 | 12.04 | NA | NA | 3 | NA |
| arch-td-h200-grid-n1024-i3-h5 | cheetah-run | 1024 | 3 | 5 | 11.37 | NA | NA | 3 | NA |
| arch-td-h200-grid-n64-i3-h3 | cheetah-run | 64 | 3 | 3 | 8.45 | NA | NA | 3 | NA |
| arch-td-h200-grid-n64-i3-h7 | cheetah-run | 64 | 3 | 7 | 13.71 | NA | NA | 3 | NA |
| arch-td-h200-grid-n64-i6-h5 | cheetah-run | 64 | 6 | 5 | 20.02 | NA | NA | 3 | NA |

H200 rows are report-derived. The architecture TD eager grid has documented stationarity failures; those rows remain descriptive and are not a fully validated stable scaling curve. No H200 decision/stage energy or complete stage-share table was found.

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
| arch-dino-a40-baseline | architecture-lifan3 | DINO-WM | PushT | A40 | 64 | 3 | 5 | 8 | report-derived; raw owner-only directory unavailable |
| arch-dino-h200-baseline | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 3 | 5 | 8 | report-derived; raw owner-only directory unavailable |
| arch-td-a40-baseline | architecture-lifan3 | TD-MPC2 | cheetah-run | A40 | 64 | 3 | 5 | 8 | report-derived; raw owner-only directory unavailable |
| arch-td-h200-baseline | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 5 | 8 | report-derived; raw owner-only directory unavailable |
| arch-dino-h200-grid-n16-i3-h5 | architecture-lifan3 | DINO-WM | PushT | H200 | 16 | 3 | 5 | 8 | report-derived separate scaling collection |
| arch-dino-h200-grid-n64-i3-h5 | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 3 | 5 | 8 | report-derived separate scaling collection |
| arch-dino-h200-grid-n256-i3-h5 | architecture-lifan3 | DINO-WM | PushT | H200 | 256 | 3 | 5 | 8 | report-derived separate scaling collection |
| arch-dino-h200-grid-n64-i3-h3 | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 3 | 3 | 8 | report-derived separate scaling collection |
| arch-dino-h200-grid-n64-i3-h7 | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 3 | 7 | 8 | report-derived separate scaling collection |
| arch-dino-h200-grid-n64-i1-h5 | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 1 | 5 | 8 | report-derived separate scaling collection |
| arch-dino-h200-grid-n64-i6-h5 | architecture-lifan3 | DINO-WM | PushT | H200 | 64 | 6 | 5 | 8 | report-derived separate scaling collection |
| arch-td-h200-grid-n64-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 5 | 8 | reported original warmup-accepted grid; later stationarity concerns |
| arch-td-h200-grid-n256-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 256 | 3 | 5 | 8 | reported original warmup-accepted grid; later stationarity concerns |
| arch-td-h200-grid-n1024-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 1024 | 3 | 5 | 8 | reported original warmup-accepted grid; later stationarity concerns |
| arch-td-h200-grid-n64-i3-h3 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 3 | 8 | reported original warmup-accepted grid; later stationarity concerns |
| arch-td-h200-grid-n64-i3-h7 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 3 | 7 | 8 | reported original warmup-accepted grid; later stationarity concerns |
| arch-td-h200-grid-n64-i6-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | H200 | 64 | 6 | 5 | 8 | reported original warmup-accepted grid; later stationarity concerns |
| arch-td-a40-grid-n1024-i3-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | A40 | 1024 | 3 | 5 | 8 | report-derived matched-platform collection |
| arch-td-a40-grid-n64-i6-h5 | architecture-lifan3 | TD-MPC2 | cheetah-run | A40 | 64 | 6 | 5 | 8 | report-derived matched-platform collection |
| arch-dino-a40-grid-n16-i3-h5 | architecture-lifan3 | DINO-WM | PushT | A40 | 16 | 3 | 5 | 8 | report-derived matched-platform collection |
| arch-dino-a40-grid-n64-i6-h5 | architecture-lifan3 | DINO-WM | PushT | A40 | 64 | 6 | 5 | 8 | report-derived matched-platform collection |
| arch-td-a40-n1024-counter | architecture-lifan3 | TD-MPC2 | cheetah-run | A40 | 1024 | 3 | 5 | 8 | report-derived first candidate dynamics invocation; no clean latency linked |

| Collection | Precision / endpoint / fixture |
| --- | --- |
| mjbove2 Reach-v2 / cyz4 cheetah-run | Strict FP32; no TF32; 64 saved real observations; CPU state → CPU action; 24 proposals and all five Q networks. |
| Architecture | Strict FP32; no TF32; reset cheetah state or PushT validation episode 0; first physical CPU action. |
| Tyler November/December | FP32; no TF32; real Reach fixture and restored RNG; first physical CPU action. |
| Tyler October | FP32; no TF32; real Reach fixture; normalized CPU [5,4] sequence. |
| vpal2 A40 | Batch-1 encoding/rollout component profiles; no CEM planner; TF32 policy not in profile JSON. |
| vpal2 A100 planner | Released FP32/default path; simulator-shaped deterministic PushT arrays; selected five-action chunk. |

## Stage latency and shares

| Stage table | Task | GPU | Denominator ms |
| --- | --- | --- | --- |
| [cyz4-cheetah-a40-n512-i6-h3](#cyz4-cheetah-a40-n512-i6-h3) | cheetah-run | A40 | 29.572151 |
| [td-reach-a40-n512-i6-h3](#td-reach-a40-n512-i6-h3) | Reach-v2 | A40 | 29.279715 |
| [tyler-a40-dec01-comparison](#tyler-a40-dec01-comparison) | Reach-v3 | A40 | 3020.356691 |
| [tyler-a40-nov17-native](#tyler-a40-nov17-native) | Reach-v3 | A40 | 76237.302632 |
| [tyler-a40-nov17-comparison](#tyler-a40-nov17-comparison) | Reach-v3 | A40 | 3115.826343 |
| [arch-dino-a40-baseline](#arch-dino-a40-baseline) | PushT | A40 | NA |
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

### cyz4-cheetah-a40-n512-i6-h3

TD-MPC2 / cheetah-run / A40 — N=512, I=6, H=3, E=64.

**Total: 29.572151 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-cyz4/experiments/tdmpc2/cheetah/2026-11-18-cheetah-run/completion/stage_summary.csv)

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

**Total: 29.279715 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-mjbove2/experiments/tdmpc2/reachv2/2026-10-18-completion/stage_summary.csv)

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

**Total: 3020.356691 ms.** exclusive synchronized wall total including unattributed host/instrumentation. Sample: 1 process(es), 3 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tyler/characterization_final_results/captures/dino_wm/reach_v3/a40/run-24795404/diagnostics/stages.jsonl)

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

**Total: 76237.302632 ms.** exclusive synchronized wall total including unattributed host/instrumentation. Sample: 1 process(es), 1 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tyler/reach_a40/run-24054897/diagnostics/stages.jsonl)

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

**Total: 3115.826343 ms.** exclusive synchronized wall total including unattributed host/instrumentation. Sample: 1 process(es), 1 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tyler/reach_a40/run-24054897/diagnostics/stages.jsonl)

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

**Total: NA ms.** separate profiler kernel sum; complete compatible total unavailable. Sample: 1 process(es), NA call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/architecture-lifan3/docs/gpu-study-results.md)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Initial/goal encoding kernel sum | 485.33 | NA | unknown |
| Predictor kernel sum | 2307.05 | NA | mixed |

### td-reach-a40-n1024-i6-h3

TD-MPC2 / Reach-v2 / A40 — N=1024, I=6, H=3, E=64.

**Total: 29.806349 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-mjbove2/experiments/tdmpc2/reachv2/2026-10-18-completion/stage_summary.csv)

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

**Total: 29.340019 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-mjbove2/experiments/tdmpc2/reachv2/2026-10-18-completion/stage_summary.csv)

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

**Total: 55.751158 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-mjbove2/experiments/tdmpc2/reachv2/2026-10-18-completion/stage_summary.csv)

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

**Total: 16.221338 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-mjbove2/experiments/tdmpc2/reachv2/2026-10-18-completion/stage_summary.csv)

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

**Total: 29.485342 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; separate candidate study. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-mjbove2/experiments/tdmpc2/reachv2/2026-10-18-candidates/stage_blocks.csv)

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

**Total: 29.914672 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-cyz4/experiments/tdmpc2/cheetah/2026-11-18-cheetah-run/completion/stage_summary.csv)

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

**Total: 29.522402 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-cyz4/experiments/tdmpc2/cheetah/2026-11-18-cheetah-run/completion/stage_summary.csv)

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

**Total: 56.278371 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-cyz4/experiments/tdmpc2/cheetah/2026-11-18-cheetah-run/completion/stage_summary.csv)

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

**Total: 16.356759 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-cyz4/experiments/tdmpc2/cheetah/2026-11-18-cheetah-run/completion/stage_summary.csv)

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

**Total: 29.854502 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; separate candidate study. Sample: 3 process(es), 90 call(s). [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-cyz4/experiments/tdmpc2/cheetah/2026-11-18-cheetah-run/candidate-scaling/stage_blocks.csv)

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

### Missing stage decompositions

| Workload / source | Missing evidence |
| --- | --- |
| H200, all workloads | No accessible complete stage-share denominator. Architecture has reported clean latency and interventions only. |
| Architecture cheetah-run | Complete stage maps remain in inaccessible raw artifacts. cyz4 is a separate cheetah study/configuration. |
| Architecture PushT A40 | Two reported kernel sums retained; no compatible complete total. Do not divide them by clean latency. |
| vpal2 A40 | Component-only profiles; no full-planner stage shares. |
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
| arch-td-a40-baseline | Candidate dynamics, N64 | 15.563408 | 1.728 | 111.009 | 100 | NA | NA | unknown |
| arch-td-a40-n1024-counter | Candidate dynamics, N1024 | 41.203371 | 8.082 | 196.149 | 100 | NA | NA | unknown |
| arch-dino-a40-baseline | Predictor, one early window | 21.960958 | 10.335 | 470.595 | 100 | NA | NA | mixed |

### Selected kernel evidence

These extrema identify individual measured kernels, not a stage time split. Classification denotes supporting evidence near an empirical reference, not a universal saturation threshold. Exact symbols and references are in [kernel_evidence.csv](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/kernel_evidence.csv).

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

Architecture PushT A40: one reported predictor GEMM reached **22.49 TFLOP/s** against **22.59 TFLOP/s** (compute-bound evidence). Reported softmax DRAM rate ~649 GB/s exceeds the logical-copy reference ~560.86 GB/s; this does not establish a calibrated whole-stage bandwidth limit. [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/architecture-lifan3/docs/gpu-study-results.md#10-bounded-counter-evidence)

## GPU energy

GPU only. Tyler raw telemetry is integrated with clipped linear trapezoids; gaps >0.5 s are excluded. Coverage remains explicit. No settled idle subtraction is available for Tyler November/December. An energy observation is tied to its own power pass, not a timed-call measurement.

### Whole decisions

| Dataset | Target | Block | J/unit | Unit | Above-idle J/unit | Window s | Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| td-reach-a40-n512-i6-h3 | decision | 0 | 3.645364 | decision | 1.414476 | 10.942839 | NA |
| td-reach-a40-n512-i6-h3 | decision | 1 | 3.783837 | decision | 1.553286 | 10.941185 | NA |
| td-reach-a40-n512-i6-h3 | decision | 2 | 3.784547 | decision | 1.553394 | 10.944133 | NA |
| cyz4-cheetah-a40-n512-i6-h3 | decision | 0 | 3.44698 | decision | 1.249893 | 10.921575 | NA |
| cyz4-cheetah-a40-n512-i6-h3 | decision | 1 | 3.647976 | decision | 1.447079 | 10.94052 | NA |
| cyz4-cheetah-a40-n512-i6-h3 | decision | 2 | 3.645027 | decision | 1.444713 | 10.93762 | NA |
| tyler-a40-nov17-native | decision | 0 | 21751.800918 | decision | NA | 75.868523 | 1 |
| tyler-a40-dec01-comparison | decision | 0 | 888.263382 | decision | NA | 6.1372 | 1 |
| tyler-a40-dec01-comparison | decision | 1 | 900.401277 | decision | NA | 6.130689 | 1 |
| tyler-a40-dec01-comparison | decision | 2 | 892.293309 | decision | NA | 6.125247 | 1 |

### Isolated stages and components

Bundles replay all occurrences of one stage from a captured decision. Tyler fixtures replay one selected invocation. Nested predictor/attention/GEMM fixtures overlap. **Do not sum isolated energy rows into native decision energy.**

| Dataset | Target | Block | J/unit | Unit | Above-idle J/unit | Window s | Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| td-reach-a40-n512-i6-h3 | Encode observation | mean of 3 consecutive blocks | 0.011606 | bundle | 0.000528 | NA | NA |
| td-reach-a40-n512-i6-h3 | Prepare proposals | mean of 3 consecutive blocks | 0.189149 | bundle | 0.017837 | NA | NA |
| td-reach-a40-n512-i6-h3 | Sample candidates | mean of 3 consecutive blocks | 0.030824 | bundle | 0.001877 | NA | NA |
| td-reach-a40-n512-i6-h3 | Roll out and score | mean of 3 consecutive blocks | 1.564848 | bundle | 0.682318 | NA | NA |
| td-reach-a40-n512-i6-h3 | Estimate tail | mean of 3 consecutive blocks | 1.264926 | bundle | 0.534676 | NA | NA |
| td-reach-a40-n512-i6-h3 | Update distribution | mean of 3 consecutive blocks | 0.138669 | bundle | 0.010326 | NA | NA |
| td-reach-a40-n512-i6-h3 | Select action | mean of 3 consecutive blocks | 0.011163 | bundle | 0.00062 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Encode observation | mean of 3 consecutive blocks | 0.011724 | bundle | 0.000443 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Prepare proposals | mean of 3 consecutive blocks | 0.186793 | bundle | 0.014986 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Sample candidates | mean of 3 consecutive blocks | 0.030209 | bundle | 0.001967 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Roll out and score | mean of 3 consecutive blocks | 1.589747 | bundle | 0.702759 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Estimate tail | mean of 3 consecutive blocks | 1.271118 | bundle | 0.543591 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Update distribution | mean of 3 consecutive blocks | 0.134897 | bundle | 0.010013 | NA | NA |
| cyz4-cheetah-a40-n512-i6-h3 | Select action | mean of 3 consecutive blocks | 0.011061 | bundle | 0.000662 | NA | NA |
| tyler-a40-dec01-comparison | history_encoder | 0 | 48.292893 | selected isolated invocation | NA | 5.001519 | 1 |
| tyler-a40-dec01-comparison | history_encoder | 1 | 48.287516 | selected isolated invocation | NA | 5.003816 | 1 |
| tyler-a40-dec01-comparison | history_encoder | 2 | 48.301496 | selected isolated invocation | NA | 5.005139 | 1 |
| tyler-a40-dec01-comparison | predictor_early | 0 | 83.007717 | selected isolated invocation | NA | 5.141135 | 1 |
| tyler-a40-dec01-comparison | predictor_early | 1 | 82.705819 | selected isolated invocation | NA | 5.14123 | 1 |
| tyler-a40-dec01-comparison | predictor_early | 2 | 83.085255 | selected isolated invocation | NA | 5.142287 | 1 |
| tyler-a40-dec01-comparison | predictor_late | 0 | 82.642866 | selected isolated invocation | NA | 5.149742 | 1 |
| tyler-a40-dec01-comparison | predictor_late | 1 | 82.653478 | selected isolated invocation | NA | 5.151082 | 1 |
| tyler-a40-dec01-comparison | predictor_late | 2 | 82.675438 | selected isolated invocation | NA | 5.153257 | 1 |
| tyler-a40-dec01-comparison | predictor_attention | 0 | 11.130603 | selected isolated invocation | NA | 5.027848 | 1 |
| tyler-a40-dec01-comparison | predictor_attention | 1 | 11.048684 | selected isolated invocation | NA | 5.028901 | 1 |
| tyler-a40-dec01-comparison | predictor_attention | 2 | 11.086821 | selected isolated invocation | NA | 5.031339 | 1 |
| tyler-a40-dec01-comparison | predictor_gemm | 0 | 1.122492 | selected isolated invocation | NA | 5.002554 | 1 |
| tyler-a40-dec01-comparison | predictor_gemm | 1 | 1.131642 | selected isolated invocation | NA | 5.002039 | 1 |
| tyler-a40-dec01-comparison | predictor_gemm | 2 | 1.130485 | selected isolated invocation | NA | 5.002262 | 0.997661 |

## Measured interventions

Paired-pass baselines differ from clean baselines above. No energy savings are inferred from latency reductions.

| Dataset | Intervention | Baseline ms | Optimized ms | Reduction % | Processes | Pairs |
| --- | --- | --- | --- | --- | --- | --- |
| td-reach-a40-n512-i6-h3 | torch.inference_mode | 25.487606 | 23.974281 | 5.937493 | 3 | NA |
| cyz4-cheetah-a40-n512-i6-h3 | torch.inference_mode | 25.713347 | 24.033856 | 6.531592 | 3 | NA |
| tyler-a40-nov17-comparison | within-decision visual/proprio history reuse | 3109.442431 | 2783.127996 | 10.494307 | 3 | 30 |
| tyler-a40-dec01-comparison | within-decision visual/proprio history reuse | 3063.664684 | 2743.822569 | 10.439854 | 3 | 30 |
| arch-td-a40-baseline | CUDA graph replay | 17.62 | 3.51 | 80.09 | 3 | 90 |
| arch-td-h200-baseline | CUDA graph replay | 10.61 | 3.1 | 70.81 | 3 | 90 |
| arch-dino-a40-baseline | within-decision history reuse | 3091.21 | 2765.42 | 10.54 | 3 | 90 |
| arch-dino-h200-baseline | within-decision history reuse | 847.56 | 739.27 | 12.78 | 3 | 90 |
| arch-td-a40-grid-n1024-i3-h5 | CUDA graph replay | 18.06 | 9.66 | 46.511628 | 3 | 90 |
| arch-td-a40-grid-n64-i6-h5 | CUDA graph replay | 31.25 | 6.34 | 79.712 | 3 | 90 |

## Memory

Separate-pass allocated peaks; capacity is not DRAM traffic. Raw bytes and additional memory fields are in [memory.csv](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/memory.csv).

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
| arch-dino-a40-baseline | NA | NA | 4065.16 |
| arch-dino-h200-baseline | NA | NA | 4088.16 |
| arch-td-a40-baseline | NA | NA | 41.73 |
| arch-td-h200-baseline | NA | NA | 65.61 |
| arch-dino-h200-grid-n16-i3-h5 | NA | NA | 1177.8 |
| arch-dino-h200-grid-n64-i3-h5 | NA | NA | 4088.16 |
| arch-dino-h200-grid-n256-i3-h5 | NA | NA | 15729.48 |
| arch-dino-h200-grid-n64-i3-h3 | NA | NA | 3952.83 |
| arch-dino-h200-grid-n64-i3-h7 | NA | NA | 4165.49 |
| arch-dino-h200-grid-n64-i1-h5 | NA | NA | 3972.16 |
| arch-dino-h200-grid-n64-i6-h5 | NA | NA | 4088.16 |

## Component-only measurements

No full-planner denominator; no stage share or compute/memory bound is assigned. Historical duplicate summaries remain in CSV and original snapshots, with `duplicate_summary=true`.

### model_profile · 22681492 · tdmpc2 · tdmpc2_wm_profile.json

TD-MPC2 Cheetah Run 5M / A40; allow_tf32=NA. [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/vpal2/results/raw/model_profile/22681492/tdmpc2/tdmpc2_wm_profile.json)

| Component / parameter sweep | Batch | Precision | Mean ms | Median ms | p95 ms | Repeats |
| --- | --- | --- | --- | --- | --- | --- |
| world_model_rollout | NA | NA | 1.374942 | 1.370112 | 1.385472 | 1000 |

### model_profile · 22681545 · dino_wm · dino_wm_profile.json

DINO-WM PushT / A40; allow_tf32=NA. [source](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/vpal2/results/raw/model_profile/22681545/dino_wm/dino_wm_profile.json)

| Component / parameter sweep | Batch | Precision | Mean ms | Median ms | p95 ms | Repeats |
| --- | --- | --- | --- | --- | --- | --- |
| world_model_rollout | NA | NA | 25.613025 | 25.571327 | 25.672705 | 100 |

## Source inventory and gaps

| Branch | Commit | Files | MB | Copy |
| --- | --- | --- | --- | --- |
| architecture-lifan3 | e48c1ac6db38f0760e99dbd318b7ebbdd7dda65e | 39 | 0.301357 | [snapshot](https://github.com/lifrankfan/hwwm-characterization/tree/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/architecture-lifan3/) |
| vpal2 | d9e41bf972ccd0ce2c29e0e9d269f7a4c9f769b8 | 194 | 9.265054 | [snapshot](https://github.com/lifrankfan/hwwm-characterization/tree/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/vpal2/) |
| tyler | c687610abdbbf9dd33128555ded389b530210d8d | 1138 | 126.336625 | [snapshot](https://github.com/lifrankfan/hwwm-characterization/tree/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tyler/) |
| tdmpc2-profiling-cyz4 | 2422de32c970c0444079175834a3891287172c58 | 2909 | 292.510765 | [snapshot](https://github.com/lifrankfan/hwwm-characterization/tree/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-cyz4/) |
| tdmpc2-profiling-mjbove2 | efa8f587858cfedaeebad2c310f49ce6fe94d6a7 | 163 | 73.453625 | [snapshot](https://github.com/lifrankfan/hwwm-characterization/tree/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-mjbove2/) |

All report inputs are available on `tdmpc2-profiling-mjbove2`, including [mjbove2's committed Reach-v2 results](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-mjbove2/experiments/tdmpc2/reachv2). Imported files retain original bytes and paths. [source_manifest.json](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/source_manifest.json) records Git blob IDs, SHA-256, branch tips, and unavailable sources.

| Source | Detailed tables / limits |
| --- | --- |
| mjbove2 Reach | [report](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-mjbove2/experiments/tdmpc2/reachv2/2026-10-18-completion/report.md); A40 N1024 tail/update/action counters absent; new H200 sweep has no captures. |
| cyz4 cheetah | [report](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-cyz4/experiments/tdmpc2/cheetah/2026-11-18-cheetah-run/completion/report.md); A40 all seven counter groups covered at N256/512/1024; A100 counters unavailable; no H200 captures. |
| cyz4 isolated energy / shapes | [energy](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-cyz4/experiments/tdmpc2/cheetah/2026-11-18-cheetah-run/stage-energy/stage_energy_summary.csv); [shapes](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/tdmpc2-profiling-cyz4/experiments/tdmpc2/cheetah/2026-11-18-cheetah-run/stage-energy/stage_shapes_summary.csv). |
| Architecture | [report](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/architecture-lifan3/docs/gpu-study-results.md); raw directory `/u/lfan2/hwwm-characterization/results` denied access. No integrated energy. H200 TD native grid has documented instability. |
| Tyler | A40 November: one native clean process / one diagnostic stage call. December: three diagnostic calls; counter probe rejected `--units`, run remains partial. No committed H200 capture. |
| vpal2 | [index](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/sources/vpal2/results/README.md); A40 component-only; A100 eight planner sweep cells, N600/I30 absent. No H200 captures. |

Rebuild from `tdmpc2-profiling-mjbove2`: `python3 docs/results/build_data_report.py`. [validation.json](https://github.com/lifrankfan/hwwm-characterization/blob/dc87aa4b9882cf90aacc431a76f3691ba5e31a06/docs/results/validation.json) contains numerical checks and consumed-input hashes. Source records with failed or missing evidence remain explicit.
