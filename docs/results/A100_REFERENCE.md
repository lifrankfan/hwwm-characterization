# A100 reference data

Our collection covers measurements from October through December 2026.

Retained for reference; excluded from the primary A40/H200 graph data. [Primary report](RESULTS_DATA.md).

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

### A100 overview

| Dataset | Task | N | I | H | Clean ms | p95 ms | GPU J/decision | Processes | Calls | Acceptance / timing status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [td-reach-a100-n1024-i6-h3](#td-reach-a100-n1024-i6-h3) | Reach-v2 | 1024 | 6 | 3 | 24.754558 | 25.03692 | NA | 3 | 300 | measured |
| [td-reach-a100-n256-i6-h3](#td-reach-a100-n256-i6-h3) | Reach-v2 | 256 | 6 | 3 | 24.916309 | 25.187879 | NA | 3 | 300 | measured |
| [td-reach-a100-n512-i12-h3](#td-reach-a100-n512-i12-h3) | Reach-v2 | 512 | 12 | 3 | 47.154489 | 47.747969 | NA | 3 | 300 | measured |
| [td-reach-a100-n512-i3-h3](#td-reach-a100-n512-i3-h3) | Reach-v2 | 512 | 3 | 3 | 13.946107 | 14.197335 | NA | 3 | 300 | measured |
| [td-reach-a100-n512-i6-h3](#td-reach-a100-n512-i6-h3) | Reach-v2 | 512 | 6 | 3 | 25.093054 | 25.430288 | 3.724871 | 3 | 300 | measured |
| [td-candidate-control-a100-n512](#td-candidate-control-a100-n512) | Reach-v2 | 512 | 6 | 3 | 25.040456 | 25.383621 | NA | 3 | 300 | measured |
| [cyz4-cheetah-a100-n1024-i6-h3](#cyz4-cheetah-a100-n1024-i6-h3) | cheetah-run | 1024 | 6 | 3 | 25.384493 | 25.766371 | NA | 3 | 300 | measured |
| [cyz4-cheetah-a100-n256-i6-h3](#cyz4-cheetah-a100-n256-i6-h3) | cheetah-run | 256 | 6 | 3 | 25.175811 | 25.593086 | NA | 3 | 300 | measured |
| [cyz4-cheetah-a100-n512-i12-h3](#cyz4-cheetah-a100-n512-i12-h3) | cheetah-run | 512 | 12 | 3 | 47.672564 | 48.256048 | NA | 3 | 300 | measured |
| [cyz4-cheetah-a100-n512-i3-h3](#cyz4-cheetah-a100-n512-i3-h3) | cheetah-run | 512 | 3 | 3 | 14.155152 | 14.366879 | NA | 3 | 300 | measured |
| [cyz4-cheetah-a100-n512-i6-h3](#cyz4-cheetah-a100-n512-i6-h3) | cheetah-run | 512 | 6 | 3 | 25.077913 | 25.439263 | 3.645027 | 3 | 300 | measured |
| [cyz4-candidate-control-a100-n512](#cyz4-candidate-control-a100-n512) | cheetah-run | 512 | 6 | 3 | 25.093866 | 25.478258 | NA | 3 | 300 | measured |
| tyler-a100-oct-n150 | Reach-v3 | 150 | 10 | 5 | 25934.611906 | 25942.310314 | 9656.160824 | 1 | 10 | measured |
| [tyler-a100-oct-n300](#tyler-a100-oct-n300) | Reach-v3 | 300 | 10 | 5 | 51821.47001 | 51825.754344 | 16982.360859 | 3 | 30 | measured |
| tyler-a100-oct-n450 | Reach-v3 | 450 | 10 | 5 | 77682.160217 | 77702.734813 | 28725.126008 | 1 | 10 | measured |
| [tyler-a100-nov16-comparison](#tyler-a100-nov16-comparison) | Reach-v3 | 64 | 3 | 3 | 2201.339713 | 2204.114041 | NA | 3 | 30 | warmup/drift/replay/source checks passed |
| tyler-a100-nov16-candidates16 | Reach-v3 | 16 | 3 | 3 | 569.068807 | 571.644695 | NA | 3 | 30 | warmup/drift/replay/source checks passed |
| tyler-a100-nov16-candidates256 | Reach-v3 | 256 | 3 | 3 | 8588.283971 | 8593.086508 | NA | 3 | 30 | warmup/drift/replay/source checks passed |
| tyler-a100-nov16-iterations1 | Reach-v3 | 64 | 1 | 3 | 739.136688 | 739.68646 | NA | 3 | 30 | warmup/drift/replay/source checks passed |
| tyler-a100-nov16-iterations6 | Reach-v3 | 64 | 6 | 3 | 4397.518865 | 4401.704997 | NA | 3 | 30 | warmup/drift/replay/source checks passed |
| [tyler-a100-nov16-native](#tyler-a100-nov16-native) | Reach-v3 | 300 | 10 | 5 | 51870.183164 | 51890.276021 | 16831.101848 | 3 | 30 | warmup/drift/replay/source checks passed |
| vpal-pusht-a100-n100-i5 | PushT | 100 | 5 | 5 | 2930.063506 | 3392.851542 | 1114.192388 | 1 | 30 | measured |
| vpal-pusht-a100-n100-i10 | PushT | 100 | 10 | 5 | 5847.714065 | 5880.035984 | 2217.429981 | 1 | 30 | measured |
| vpal-pusht-a100-n100-i30 | PushT | 100 | 30 | 5 | 17497.21375 | 18497.376814 | 6494.169851 | 1 | 30 | measured |
| vpal-pusht-a100-n300-i5 | PushT | 300 | 5 | 5 | 8602.084685 | 8609.73767 | 3173.640472 | 1 | 30 | measured |
| vpal-pusht-a100-n300-i10 | PushT | 300 | 10 | 5 | 17175.870683 | 17187.314509 | 6304.13752 | 1 | 30 | measured |
| vpal-pusht-a100-n300-i30 | PushT | 300 | 30 | 5 | 51511.754905 | 52752.015897 | 18942.015592 | 1 | 30 | measured |
| vpal-pusht-a100-n600-i5 | PushT | 600 | 5 | 5 | 17290.192746 | 17581.104835 | 6257.487432 | 1 | 30 | measured |
| vpal-pusht-a100-n600-i10 | PushT | 600 | 10 | 5 | 34491.287636 | 36927.14958 | 11932.172396 | 1 | 30 | measured |

## Configuration register

| Dataset | Branch | Model | Task | GPU | N | I | H | Elites | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| td-reach-a100-n1024-i6-h3 | mjbove2 | TD-MPC2 | Reach-v2 | A100 | 1024 | 6 | 3 | 64 | measured |
| td-reach-a100-n256-i6-h3 | mjbove2 | TD-MPC2 | Reach-v2 | A100 | 256 | 6 | 3 | 64 | measured |
| td-reach-a100-n512-i12-h3 | mjbove2 | TD-MPC2 | Reach-v2 | A100 | 512 | 12 | 3 | 64 | measured |
| td-reach-a100-n512-i3-h3 | mjbove2 | TD-MPC2 | Reach-v2 | A100 | 512 | 3 | 3 | 64 | measured |
| td-reach-a100-n512-i6-h3 | mjbove2 | TD-MPC2 | Reach-v2 | A100 | 512 | 6 | 3 | 64 | measured |
| td-candidate-control-a100-n512 | mjbove2 | TD-MPC2 | Reach-v2 | A100 | 512 | 6 | 3 | 64 | separate candidate-study control; recorded 20-call warmup |
| cyz4-cheetah-a100-n1024-i6-h3 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A100 | 1024 | 6 | 3 | 64 | measured |
| cyz4-cheetah-a100-n256-i6-h3 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A100 | 256 | 6 | 3 | 64 | measured |
| cyz4-cheetah-a100-n512-i12-h3 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A100 | 512 | 12 | 3 | 64 | measured |
| cyz4-cheetah-a100-n512-i3-h3 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A100 | 512 | 3 | 3 | 64 | measured |
| cyz4-cheetah-a100-n512-i6-h3 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A100 | 512 | 6 | 3 | 64 | measured |
| cyz4-candidate-control-a100-n512 | tdmpc2-profiling-cyz4 | TD-MPC2 | cheetah-run | A100 | 512 | 6 | 3 | 64 | separate candidate-study control; recorded 20-call warmup |
| tyler-a100-oct-n150 | tyler | DINO-WM | Reach-v3 | A100 | 150 | 10 | 5 | 30 | measured |
| tyler-a100-oct-n300 | tyler | DINO-WM | Reach-v3 | A100 | 300 | 10 | 5 | 30 | measured |
| tyler-a100-oct-n450 | tyler | DINO-WM | Reach-v3 | A100 | 450 | 10 | 5 | 30 | measured |
| tyler-a100-nov16-comparison | tyler | DINO-WM | Reach-v3 | A100 | 64 | 3 | 3 | 8 | measured |
| tyler-a100-nov16-candidates16 | tyler | DINO-WM | Reach-v3 | A100 | 16 | 3 | 3 | 8 | measured |
| tyler-a100-nov16-candidates256 | tyler | DINO-WM | Reach-v3 | A100 | 256 | 3 | 3 | 8 | measured |
| tyler-a100-nov16-iterations1 | tyler | DINO-WM | Reach-v3 | A100 | 64 | 1 | 3 | 8 | measured |
| tyler-a100-nov16-iterations6 | tyler | DINO-WM | Reach-v3 | A100 | 64 | 6 | 3 | 8 | measured |
| tyler-a100-nov16-native | tyler | DINO-WM | Reach-v3 | A100 | 300 | 10 | 5 | 30 | measured |
| vpal-pusht-a100-n100-i5 | vpal2 | DINO-WM | PushT | A100 | 100 | 5 | 5 | 30 | measured |
| vpal-pusht-a100-n100-i10 | vpal2 | DINO-WM | PushT | A100 | 100 | 10 | 5 | 30 | measured |
| vpal-pusht-a100-n100-i30 | vpal2 | DINO-WM | PushT | A100 | 100 | 30 | 5 | 30 | measured |
| vpal-pusht-a100-n300-i5 | vpal2 | DINO-WM | PushT | A100 | 300 | 5 | 5 | 30 | measured |
| vpal-pusht-a100-n300-i10 | vpal2 | DINO-WM | PushT | A100 | 300 | 10 | 5 | 30 | measured |
| vpal-pusht-a100-n300-i30 | vpal2 | DINO-WM | PushT | A100 | 300 | 30 | 5 | 30 | measured |
| vpal-pusht-a100-n600-i5 | vpal2 | DINO-WM | PushT | A100 | 600 | 5 | 5 | 30 | measured |
| vpal-pusht-a100-n600-i10 | vpal2 | DINO-WM | PushT | A100 | 600 | 10 | 5 | 30 | measured |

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
| [td-reach-a100-n1024-i6-h3](#td-reach-a100-n1024-i6-h3) | Reach-v2 | A100 | 28.460108 |
| [td-reach-a100-n256-i6-h3](#td-reach-a100-n256-i6-h3) | Reach-v2 | A100 | 28.332896 |
| [td-reach-a100-n512-i12-h3](#td-reach-a100-n512-i12-h3) | Reach-v2 | A100 | 54.988058 |
| [td-reach-a100-n512-i3-h3](#td-reach-a100-n512-i3-h3) | Reach-v2 | A100 | 15.965562 |
| [td-reach-a100-n512-i6-h3](#td-reach-a100-n512-i6-h3) | Reach-v2 | A100 | 29.01543 |
| [td-candidate-control-a100-n512](#td-candidate-control-a100-n512) | Reach-v2 | A100 | 28.77277 |
| [cyz4-cheetah-a100-n1024-i6-h3](#cyz4-cheetah-a100-n1024-i6-h3) | cheetah-run | A100 | 29.285128 |
| [cyz4-cheetah-a100-n256-i6-h3](#cyz4-cheetah-a100-n256-i6-h3) | cheetah-run | A100 | 28.888076 |
| [cyz4-cheetah-a100-n512-i12-h3](#cyz4-cheetah-a100-n512-i12-h3) | cheetah-run | A100 | 54.498911 |
| [cyz4-cheetah-a100-n512-i3-h3](#cyz4-cheetah-a100-n512-i3-h3) | cheetah-run | A100 | 16.047355 |
| [cyz4-cheetah-a100-n512-i6-h3](#cyz4-cheetah-a100-n512-i6-h3) | cheetah-run | A100 | 28.864662 |
| [cyz4-candidate-control-a100-n512](#cyz4-candidate-control-a100-n512) | cheetah-run | A100 | 29.269401 |
| [tyler-a100-oct-n300](#tyler-a100-oct-n300) | Reach-v3 | A100 | 51824.697414 |
| [tyler-a100-nov16-native](#tyler-a100-nov16-native) | Reach-v3 | A100 | 51897.328964 |
| [tyler-a100-nov16-comparison](#tyler-a100-nov16-comparison) | Reach-v3 | A100 | 2207.538006 |

### td-reach-a100-n1024-i6-h3

TD-MPC2 / Reach-v2 / A100 — N=1024, I=6, H=3, E=64.

**Total: 28.460108 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.055974 | 0.196674 | not_applicable |
| Encode observation | 0.225494 | 0.792316 | unknown |
| Prepare proposals | 2.554504 | 8.975735 | unknown |
| Sample candidates | 0.606666 | 2.131636 | unknown |
| Roll out and score | 13.23047 | 46.48777 | unknown |
| Estimate tail | 9.667217 | 33.967605 | unknown |
| Update distribution | 1.907068 | 6.700848 | unknown |
| Select action | 0.16824 | 0.591143 | unknown |
| Action D2H | 0.044475 | 0.156273 | not_applicable |

### td-reach-a100-n256-i6-h3

TD-MPC2 / Reach-v2 / A100 — N=256, I=6, H=3, E=64.

**Total: 28.332896 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.055726 | 0.196681 | not_applicable |
| Encode observation | 0.22617 | 0.798258 | unknown |
| Prepare proposals | 2.560634 | 9.037671 | unknown |
| Sample candidates | 0.609376 | 2.150772 | unknown |
| Roll out and score | 13.309055 | 46.973858 | unknown |
| Estimate tail | 9.215988 | 32.527519 | unknown |
| Update distribution | 2.137472 | 7.544136 | unknown |
| Select action | 0.174632 | 0.616357 | unknown |
| Action D2H | 0.043844 | 0.154747 | not_applicable |

### td-reach-a100-n512-i12-h3

TD-MPC2 / Reach-v2 / A100 — N=512, I=12, H=3, E=64.

**Total: 54.988058 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.059154 | 0.107576 | not_applicable |
| Encode observation | 0.232302 | 0.422459 | unknown |
| Prepare proposals | 2.612897 | 4.751754 | unknown |
| Sample candidates | 1.259924 | 2.291268 | unknown |
| Roll out and score | 27.306694 | 49.659318 | unknown |
| Estimate tail | 18.905099 | 34.380372 | unknown |
| Update distribution | 4.387147 | 7.978363 | unknown |
| Select action | 0.179234 | 0.32595 | unknown |
| Action D2H | 0.045607 | 0.082939 | not_applicable |

### td-reach-a100-n512-i3-h3

TD-MPC2 / Reach-v2 / A100 — N=512, I=3, H=3, E=64.

**Total: 15.965562 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.054941 | 0.344123 | not_applicable |
| Encode observation | 0.225406 | 1.411825 | unknown |
| Prepare proposals | 2.581638 | 16.17004 | unknown |
| Sample candidates | 0.311293 | 1.949779 | unknown |
| Roll out and score | 6.772691 | 42.420624 | unknown |
| Estimate tail | 4.709832 | 29.499947 | unknown |
| Update distribution | 1.089803 | 6.825963 | unknown |
| Select action | 0.176001 | 1.102382 | unknown |
| Action D2H | 0.043956 | 0.275317 | not_applicable |

### td-reach-a100-n512-i6-h3

TD-MPC2 / Reach-v2 / A100 — N=512, I=6, H=3, E=64.

**Total: 29.01543 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.05733 | 0.197586 | not_applicable |
| Encode observation | 0.232079 | 0.799845 | unknown |
| Prepare proposals | 2.61252 | 9.003898 | unknown |
| Sample candidates | 0.625071 | 2.15427 | unknown |
| Roll out and score | 13.606529 | 46.894115 | unknown |
| Estimate tail | 9.470041 | 32.637949 | unknown |
| Update distribution | 2.190108 | 7.548081 | unknown |
| Select action | 0.176183 | 0.607204 | unknown |
| Action D2H | 0.045569 | 0.157051 | not_applicable |

### td-candidate-control-a100-n512

TD-MPC2 / Reach-v2 / A100 — N=512, I=6, H=3, E=64.

**Total: 28.77277 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; separate candidate study. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-reachv2/2026-10-18-candidates/stage_blocks.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.05567 | 0.19348 | unknown |
| Encode observation | 0.223835 | 0.77794 | unknown |
| Prepare proposals | 2.592918 | 9.011708 | unknown |
| Sample candidates | 0.620651 | 2.157079 | unknown |
| Roll out and score | 13.529753 | 47.022768 | unknown |
| Estimate tail | 9.355758 | 32.516012 | unknown |
| Update distribution | 2.174401 | 7.557148 | unknown |
| Select action | 0.175704 | 0.61066 | unknown |
| Action D2H | 0.044081 | 0.153204 | unknown |

### cyz4-cheetah-a100-n1024-i6-h3

TD-MPC2 / cheetah-run / A100 — N=1024, I=6, H=3, E=64.

**Total: 29.285128 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.0556 | 0.189859 | not_applicable |
| Encode observation | 0.226101 | 0.772068 | unknown |
| Prepare proposals | 2.624534 | 8.962004 | unknown |
| Sample candidates | 0.625979 | 2.137533 | unknown |
| Roll out and score | 13.679424 | 46.711163 | unknown |
| Estimate tail | 9.767754 | 33.353974 | unknown |
| Update distribution | 2.084176 | 7.11684 | unknown |
| Select action | 0.177386 | 0.60572 | unknown |
| Action D2H | 0.044174 | 0.150839 | not_applicable |

### cyz4-cheetah-a100-n256-i6-h3

TD-MPC2 / cheetah-run / A100 — N=256, I=6, H=3, E=64.

**Total: 28.888076 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.055702 | 0.19282 | not_applicable |
| Encode observation | 0.224598 | 0.777478 | unknown |
| Prepare proposals | 2.629409 | 9.102056 | unknown |
| Sample candidates | 0.625268 | 2.16445 | unknown |
| Roll out and score | 13.562621 | 46.948855 | unknown |
| Estimate tail | 9.382228 | 32.477858 | unknown |
| Update distribution | 2.187266 | 7.571518 | unknown |
| Select action | 0.176686 | 0.611621 | unknown |
| Action D2H | 0.044298 | 0.153345 | not_applicable |

### cyz4-cheetah-a100-n512-i12-h3

TD-MPC2 / cheetah-run / A100 — N=512, I=12, H=3, E=64.

**Total: 54.498911 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.057102 | 0.104776 | not_applicable |
| Encode observation | 0.22887 | 0.419953 | unknown |
| Prepare proposals | 2.619124 | 4.805828 | unknown |
| Sample candidates | 1.244898 | 2.284262 | unknown |
| Roll out and score | 27.066848 | 49.664934 | unknown |
| Estimate tail | 18.720987 | 34.351122 | unknown |
| Update distribution | 4.33971 | 7.962929 | unknown |
| Select action | 0.177207 | 0.325157 | unknown |
| Action D2H | 0.044165 | 0.081039 | not_applicable |

### cyz4-cheetah-a100-n512-i3-h3

TD-MPC2 / cheetah-run / A100 — N=512, I=3, H=3, E=64.

**Total: 16.047355 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.057631 | 0.359133 | not_applicable |
| Encode observation | 0.225711 | 1.406528 | unknown |
| Prepare proposals | 2.614767 | 16.294068 | unknown |
| Sample candidates | 0.314155 | 1.957673 | unknown |
| Roll out and score | 6.796474 | 42.352612 | unknown |
| Estimate tail | 4.714729 | 29.380097 | unknown |
| Update distribution | 1.103186 | 6.874567 | unknown |
| Select action | 0.175812 | 1.095582 | unknown |
| Action D2H | 0.044891 | 0.279741 | not_applicable |

### cyz4-cheetah-a100-n512-i6-h3

TD-MPC2 / cheetah-run / A100 — N=512, I=6, H=3, E=64.

**Total: 28.864662 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; not clean total. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/completion/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.057312 | 0.198555 | not_applicable |
| Encode observation | 0.230196 | 0.797501 | unknown |
| Prepare proposals | 2.613071 | 9.052836 | unknown |
| Sample candidates | 0.624158 | 2.162359 | unknown |
| Roll out and score | 13.572093 | 47.019753 | unknown |
| Estimate tail | 9.360525 | 32.429014 | unknown |
| Update distribution | 2.186705 | 7.575718 | unknown |
| Select action | 0.176677 | 0.612086 | unknown |
| Action D2H | 0.043926 | 0.152178 | not_applicable |

### cyz4-candidate-control-a100-n512

TD-MPC2 / cheetah-run / A100 — N=512, I=6, H=3, E=64.

**Total: 29.269401 ms.** sum of exclusive CUDA-event intervals including H2D/D2H; separate candidate study. Sample: 3 process(es), 90 call(s). [source](evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run/candidate-scaling/stage_blocks.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Observation H2D | 0.056457 | 0.192888 | unknown |
| Encode observation | 0.230538 | 0.787642 | unknown |
| Prepare proposals | 2.647453 | 9.045121 | unknown |
| Sample candidates | 0.631245 | 2.156671 | unknown |
| Roll out and score | 13.756843 | 47.000768 | unknown |
| Estimate tail | 9.518085 | 32.518894 | unknown |
| Update distribution | 2.207327 | 7.541416 | unknown |
| Select action | 0.177222 | 0.605486 | unknown |
| Action D2H | 0.04423 | 0.151114 | unknown |

### tyler-a100-oct-n300

DINO-WM / Reach-v3 / A100 — N=300, I=10, H=5, E=30.

**Total: 51824.697414 ms.** exclusive synchronized wall total including unattributed host/instrumentation. Sample: 1 process(es), 10 call(s). [source](evidence/dino-wm-reachv3/2026-10/tables/stage_summary.csv)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Prepare inputs | 1.750113 | 0.003377 | unknown |
| Encode goal | 5.698665 | 0.010996 | unknown |
| Initialize search | 0.135681 | 0.000262 | unknown |
| Sample candidates | 1.262007 | 0.002435 | unknown |
| Encode candidate histories | 5902.879747 | 11.39009 | unknown |
| Predict candidate futures | 45825.478926 | 88.424016 | unknown |
| Rollout assembly (unresolved split) | 78.680486 | 0.15182 | unknown |
| Score and refit | 6.129028 | 0.011826 | unknown |
| Return action | 0.068762 | 0.000133 | unknown |
| Unattributed host/instrumentation | 2.613998 | 0.005044 | unknown |

### tyler-a100-nov16-native

DINO-WM / Reach-v3 / A100 — N=300, I=10, H=5, E=30.

**Total: 51897.328964 ms.** exclusive synchronized wall total including unattributed host/instrumentation. Sample: 1 process(es), 1 call(s). [source](evidence/dino-wm-reachv3/2026-11-a100/run-24035479/diagnostics/stages.jsonl)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Prepare inputs | 2.33431 | 0.004498 | unknown |
| Encode goal | 5.819259 | 0.011213 | unknown |
| Initialize search | 0.143549 | 0.000277 | unknown |
| Sample candidates | 1.35449 | 0.00261 | unknown |
| Encode candidate histories | 5905.972311 | 11.380108 | unknown |
| Predict candidate futures | 45893.014272 | 88.430397 | unknown |
| Rollout assembly (unresolved split) | 79.263126 | 0.152731 | unknown |
| Score and refit | 6.260199 | 0.012063 | unknown |
| Return action | 0.098695 | 0.00019 | unknown |
| Unattributed host/instrumentation | 3.068754 | 0.005913 | unknown |

### tyler-a100-nov16-comparison

DINO-WM / Reach-v3 / A100 — N=64, I=3, H=3, E=8.

**Total: 2207.538006 ms.** exclusive synchronized wall total including unattributed host/instrumentation. Sample: 1 process(es), 1 call(s). [source](evidence/dino-wm-reachv3/2026-11-a100/run-24035479/diagnostics/stages.jsonl)

| Stage | Stage ms | Share % | Bound class |
| --- | --- | --- | --- |
| Prepare inputs | 1.565287 | 0.070906 | unknown |
| Encode goal | 5.331593 | 0.241518 | unknown |
| Initialize search | 0.115407 | 0.005228 | unknown |
| Sample candidates | 0.372158 | 0.016859 | unknown |
| Encode candidate histories | 392.663978 | 17.787416 | unknown |
| Predict candidate futures | 1800.626645 | 81.567187 | unknown |
| Rollout assembly (unresolved split) | 4.562652 | 0.206685 | unknown |
| Score and refit | 1.078634 | 0.048861 | unknown |
| Return action | 0.089759 | 0.004066 | unknown |
| Unattributed host/instrumentation | 1.131893 | 0.051274 | unknown |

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
| td-reach-a100-n256-i6-h3 | Encode observation | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n256-i6-h3 | Prepare proposals | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n256-i6-h3 | Sample candidates | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n256-i6-h3 | Roll out and score | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n256-i6-h3 | Estimate tail | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n256-i6-h3 | Update distribution | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n256-i6-h3 | Select action | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n512-i6-h3 | Encode observation | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n512-i6-h3 | Prepare proposals | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n512-i6-h3 | Sample candidates | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n512-i6-h3 | Roll out and score | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n512-i6-h3 | Estimate tail | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n512-i6-h3 | Update distribution | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n512-i6-h3 | Select action | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n1024-i6-h3 | Encode observation | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n1024-i6-h3 | Prepare proposals | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n1024-i6-h3 | Sample candidates | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n1024-i6-h3 | Roll out and score | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n1024-i6-h3 | Estimate tail | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n1024-i6-h3 | Update distribution | NA | NA | NA | 0 | NA | NA | unknown |
| td-reach-a100-n1024-i6-h3 | Select action | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n256-i6-h3 | Encode observation | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n256-i6-h3 | Prepare proposals | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n256-i6-h3 | Sample candidates | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n256-i6-h3 | Roll out and score | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n256-i6-h3 | Estimate tail | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n256-i6-h3 | Update distribution | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n256-i6-h3 | Select action | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n512-i6-h3 | Encode observation | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n512-i6-h3 | Prepare proposals | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n512-i6-h3 | Sample candidates | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n512-i6-h3 | Roll out and score | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n512-i6-h3 | Estimate tail | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n512-i6-h3 | Update distribution | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n512-i6-h3 | Select action | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n1024-i6-h3 | Encode observation | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n1024-i6-h3 | Prepare proposals | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n1024-i6-h3 | Sample candidates | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n1024-i6-h3 | Roll out and score | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n1024-i6-h3 | Estimate tail | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n1024-i6-h3 | Update distribution | NA | NA | NA | 0 | NA | NA | unknown |
| cyz4-cheetah-a100-n1024-i6-h3 | Select action | NA | NA | NA | 0 | NA | NA | unknown |

## GPU energy

GPU only. Tyler raw telemetry is integrated with clipped linear trapezoids; gaps >0.5 s are excluded. Coverage remains explicit. No settled idle subtraction is available for Tyler November/December. An energy observation is tied to its own power pass, not a timed-call measurement.

### Whole decisions

| Dataset | Target | Block | Arm | Case | J/unit | Unit | Above-idle J/unit | Window s | Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| td-reach-a100-n512-i6-h3 | decision | 0 | NA | NA | 3.693447 | decision | 1.598197 | 10.967481 | NA |
| td-reach-a100-n512-i6-h3 | decision | 1 | NA | NA | 3.736796 | decision | 1.63986 | 10.976306 | NA |
| td-reach-a100-n512-i6-h3 | decision | 2 | NA | NA | 3.744369 | decision | 1.647803 | 10.974373 | NA |
| cyz4-cheetah-a100-n512-i6-h3 | decision | 0 | NA | NA | 3.633351 | decision | 0.890654 | 10.933634 | NA |
| cyz4-cheetah-a100-n512-i6-h3 | decision | 1 | NA | NA | 3.65199 | decision | 0.910065 | 10.930555 | NA |
| cyz4-cheetah-a100-n512-i6-h3 | decision | 2 | NA | NA | 3.649739 | decision | 0.910297 | 10.920657 | NA |
| tyler-a100-oct-n150 | decision | scaling | NA | NA | 9656.160824 | decision | 6606.384223 | NA | NA |
| tyler-a100-oct-n300 | decision | clean-0 | NA | NA | 16984.417067 | decision | 12603.534163 | NA | NA |
| tyler-a100-oct-n300 | decision | clean-1 | NA | NA | 16951.49186 | decision | 12452.186083 | NA | NA |
| tyler-a100-oct-n300 | decision | clean-2 | NA | NA | 17011.173649 | decision | 12549.639784 | NA | NA |
| tyler-a100-oct-n450 | decision | scaling | NA | NA | 28725.126008 | decision | 19590.163613 | NA | NA |
| tyler-a100-nov16-native | decision | 0 | NA | NA | 16915.166581 | decision | NA | 51.821228 | 1 |
| tyler-a100-nov16-native | decision | 1 | NA | NA | 16784.299438 | decision | NA | 51.861634 | 1 |
| tyler-a100-nov16-native | decision | 2 | NA | NA | 16793.839524 | decision | NA | 51.880351 | 1 |
| vpal-pusht-a100-n100-i5 | decision | source summary | NA | NA | 1114.192388 | decision | 928.771508 | NA | NA |
| vpal-pusht-a100-n100-i10 | decision | source summary | NA | NA | 2217.429981 | decision | 1860.397384 | NA | NA |
| vpal-pusht-a100-n100-i30 | decision | source summary | NA | NA | 6494.169851 | decision | 5386.455266 | NA | NA |
| vpal-pusht-a100-n300-i5 | decision | source summary | NA | NA | 3173.640472 | decision | 2656.281708 | NA | NA |
| vpal-pusht-a100-n300-i10 | decision | source summary | NA | NA | 6304.13752 | decision | 5240.677016 | NA | NA |
| vpal-pusht-a100-n300-i30 | decision | source summary | NA | NA | 18942.015592 | decision | 15695.336925 | NA | NA |
| vpal-pusht-a100-n600-i5 | decision | source summary | NA | NA | 6257.487432 | decision | 5194.942766 | NA | NA |
| vpal-pusht-a100-n600-i10 | decision | source summary | NA | NA | 11932.172396 | decision | 9952.022698 | NA | NA |

### Isolated stages and components

Bundles replay all occurrences of one stage from a captured decision. Tyler fixtures replay one selected invocation. Nested predictor/attention/GEMM fixtures overlap. **Isolated energy rows do not form an additive decomposition of native decision energy.**

No isolated-stage energy in this GPU scope.

## Measured interventions

Paired-pass baselines differ from clean baselines above. No energy savings are inferred from latency reductions.

| Dataset | Intervention | Baseline ms | Optimized ms | Reduction % | Processes | Pairs | Baseline J | Optimized J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| td-reach-a100-n512-i6-h3 | torch.inference_mode | 25.093054 | 23.25821 | 7.312158 | 3 | NA | NA | NA |
| cyz4-cheetah-a100-n512-i6-h3 | torch.inference_mode | 25.077913 | 23.429193 | 6.57439 | 3 | NA | NA | NA |
| tyler-a100-nov16-comparison | within-decision visual/proprio history reuse | 2201.623574 | 1941.907729 | 11.79656 | 3 | 30 | NA | NA |

## Memory

Separate-pass allocated peaks; capacity is not DRAM traffic. Raw bytes and additional memory fields are in [tables/memory.csv](tables/memory.csv).

| Dataset | Block | Cached | Peak allocated MiB |
| --- | --- | --- | --- |
| td-reach-a100-n256-i6-h3 | NA | NA | 52.684082 |
| td-reach-a100-n512-i6-h3 | NA | NA | 67.134277 |
| td-reach-a100-n1024-i6-h3 | NA | NA | 94.440918 |
| cyz4-cheetah-a100-n256-i6-h3 | NA | NA | 52.717285 |
| cyz4-cheetah-a100-n512-i6-h3 | NA | NA | 67.196777 |
| cyz4-cheetah-a100-n1024-i6-h3 | NA | NA | 94.577637 |
| tyler-a100-nov16-comparison | 0 | False | 4062.428223 |
| tyler-a100-nov16-candidates16 | 0 | False | 1150.851562 |
| tyler-a100-nov16-candidates256 | 0 | False | 15703.738281 |
| tyler-a100-nov16-iterations1 | 0 | False | 3946.433594 |
| tyler-a100-nov16-iterations6 | 0 | False | 4062.428223 |
| tyler-a100-nov16-comparison | 0 | True | 4118.435547 |
| tyler-a100-nov16-comparison | 1 | False | 4062.428223 |
| tyler-a100-nov16-candidates16 | 1 | False | 1150.851562 |
| tyler-a100-nov16-candidates256 | 1 | False | 15703.738281 |
| tyler-a100-nov16-iterations1 | 1 | False | 3946.433594 |
| tyler-a100-nov16-iterations6 | 1 | False | 4062.428223 |
| tyler-a100-nov16-comparison | 1 | True | 4118.435547 |
| tyler-a100-nov16-comparison | 2 | False | 4062.428223 |
| tyler-a100-nov16-candidates16 | 2 | False | 1150.851562 |
| tyler-a100-nov16-candidates256 | 2 | False | 15703.738281 |
| tyler-a100-nov16-iterations1 | 2 | False | 3946.433594 |
| tyler-a100-nov16-iterations6 | 2 | False | 4062.428223 |
| tyler-a100-nov16-comparison | 2 | True | 4118.435547 |
| tyler-a100-nov16-native | 0 | False | 18735.078613 |
| tyler-a100-nov16-comparison | 0 | False | 4061.428223 |
| tyler-a100-nov16-native | 0 | False | 18735.078613 |
| tyler-a100-nov16-native | 1 | False | 18735.078613 |
| tyler-a100-nov16-native | 2 | False | 18735.078613 |
| vpal-pusht-a100-n100-i5 | NA | NA | 6291.34082 |
| vpal-pusht-a100-n100-i10 | NA | NA | 6291.34082 |
| vpal-pusht-a100-n100-i30 | NA | NA | 6291.34082 |
| vpal-pusht-a100-n300-i5 | NA | NA | 18418.761719 |
| vpal-pusht-a100-n300-i10 | NA | NA | 18418.761719 |
| vpal-pusht-a100-n300-i30 | NA | NA | 18418.761719 |
| vpal-pusht-a100-n600-i5 | NA | NA | 36610.844727 |
| vpal-pusht-a100-n600-i10 | NA | NA | 36610.844727 |

## Component-only measurements

No full-planner denominator; no stage share or compute/memory bound is assigned. Historical duplicate summaries remain in CSV and original snapshots, with `duplicate_summary=true`.

### dino-wm-pusht · component-profiles · model_characterization · 22682058 · dino_wm_full_characterization.json

DINO-WM PushT / A100; allow_tf32=True. [source](evidence/dino-wm-pusht/component-profiles/model_characterization/22682058/dino_wm_full_characterization.json)

| Component / parameter sweep | Batch | Precision | Mean ms | Median ms | p95 ms | Repeats |
| --- | --- | --- | --- | --- | --- | --- |
| components/visual_encoder | 1 | fp32 | 6.067774 | 6.055552 | 6.140096 | 100 |
| components/proprio_encoder | 1 | fp32 | 0.106605 | 0.104064 | 0.114592 | 200 |
| components/action_encoder | 1 | fp32 | 0.118189 | 0.11504 | 0.125696 | 200 |
| components/combined_context_encode | 1 | fp32 | 6.448297 | 6.411952 | 6.527072 | 100 |
| components/one_predictor_step | 1 | fp32 | 3.372144 | 3.36728 | 3.441664 | 200 |
| components/decode_one_frame | 1 | fp32 | 1.982643 | 1.976576 | 1.98656 | 100 |
| components/native_full_encode_rollout_h5 | 1 | fp32 | 24.546874 | 24.498576 | 24.7192 | 100 |
| components/native_full_encode_rollout_decode_final | 1 | fp32 | 29.315068 | 29.25632 | 29.633057 | 50 |
| components/input_h2d_transfer | 1 | fp32 | 0.085481 | 0.085056 | 0.085536 | 200 |
| horizon_sweep_latent_only/1 | 1 | fp32 | 6.882764 | 6.87272 | 6.9552 | 100 |
| horizon_sweep_latent_only/3 | 1 | fp32 | 13.999408 | 13.990944 | 14.106208 | 100 |
| horizon_sweep_latent_only/5 | 1 | fp32 | 21.251382 | 21.24008 | 21.388224 | 100 |
| horizon_sweep_latent_only/10 | 1 | fp32 | 38.669963 | 38.638639 | 38.815521 | 100 |
| batch_sweep_reused_context_h5/1 | 1 | fp32 | 21.122302 | 21.073809 | 21.375233 | 100 |
| batch_sweep_reused_context_h5/8 | 8 | fp32 | 77.081991 | 77.064781 | 77.160995 | 100 |
| batch_sweep_reused_context_h5/32 | 32 | fp32 | 288.537339 | 288.526031 | 288.651154 | 100 |
| batch_sweep_reused_context_h5/300 | 300 | fp32 | 2658.986336 | 2658.790649 | 2662.379639 | 30 |
| batch_sweep_full_encode_h5/1 | 1 | fp32 | 27.21495 | 27.13552 | 27.427551 | 50 |
| batch_sweep_full_encode_h5/8 | 8 | fp32 | 85.946888 | 85.941696 | 86.046303 | 50 |
| batch_sweep_full_encode_h5/32 | 32 | fp32 | 317.034909 | 317.034576 | 317.213867 | 50 |
| batch_sweep_full_encode_h5/300 | 300 | fp32 | 2903.845557 | 2903.767334 | 2904.807373 | 5 |
| precision_full_encode_rollout_h5/fp32 | 1 | fp32 | 24.749629 | 24.702864 | 25.01152 | 100 |
| precision_full_encode_rollout_h5/bf16 | 1 | bf16 | 30.475865 | 30.444528 | 30.869984 | 100 |

### dino-wm-pusht · component-profiles · model_characterization · 22682137 · dino_wm_full_characterization.json

DINO-WM PushT / A100; allow_tf32=True. [source](evidence/dino-wm-pusht/component-profiles/model_characterization/22682137/dino_wm_full_characterization.json)

| Component / parameter sweep | Batch | Precision | Mean ms | Median ms | p95 ms | Repeats |
| --- | --- | --- | --- | --- | --- | --- |
| components/visual_encoder | 1 | fp32 | 5.981177 | 5.974464 | 6.035456 | 100 |
| components/proprio_encoder | 1 | fp32 | 0.105587 | 0.104048 | 0.114944 | 200 |
| components/action_encoder | 1 | fp32 | 0.116672 | 0.11472 | 0.125952 | 200 |
| components/combined_context_encode | 1 | fp32 | 6.357982 | 6.331792 | 6.368768 | 100 |
| components/one_predictor_step | 1 | fp32 | 3.341896 | 3.339872 | 3.370048 | 200 |
| components/decode_one_frame | 1 | fp32 | 2.015434 | 2.012752 | 2.030432 | 100 |
| components/native_full_encode_rollout_h5 | 1 | fp32 | 24.59514 | 24.569536 | 24.775904 | 100 |
| components/native_full_encode_rollout_decode_final | 1 | fp32 | 29.52729 | 29.430016 | 29.905279 | 50 |
| components/input_h2d_transfer | 1 | fp32 | 0.085187 | 0.085056 | 0.08544 | 200 |
| horizon_sweep_latent_only/1 | 1 | fp32 | 6.891016 | 6.884048 | 6.94096 | 100 |
| horizon_sweep_latent_only/3 | 1 | fp32 | 13.984923 | 13.973744 | 14.018944 | 100 |
| horizon_sweep_latent_only/5 | 1 | fp32 | 21.058329 | 21.024224 | 21.168415 | 100 |
| horizon_sweep_latent_only/10 | 1 | fp32 | 39.095309 | 39.061169 | 39.352062 | 100 |
| batch_sweep_reused_context_h5/1 | 1 | fp32 | 21.264219 | 21.239616 | 21.433184 | 100 |
| batch_sweep_reused_context_h5/8 | 8 | fp32 | 77.161918 | 77.14045 | 77.275711 | 100 |
| batch_sweep_reused_context_h5/32 | 32 | fp32 | 288.647739 | 288.657745 | 288.752899 | 100 |
| batch_sweep_reused_context_h5/300 | 300 | fp32 | 2653.41429 | 2653.691528 | 2656.933838 | 30 |
| batch_sweep_full_encode_h5/1 | 1 | fp32 | 27.761665 | 27.769616 | 27.946783 | 50 |
| batch_sweep_full_encode_h5/8 | 8 | fp32 | 86.036107 | 86.012222 | 86.164131 | 50 |
| batch_sweep_full_encode_h5/32 | 32 | fp32 | 317.008481 | 316.999176 | 317.149506 | 50 |
| batch_sweep_full_encode_h5/300 | 300 | fp32 | 2894.53374 | 2894.676025 | 2894.914795 | 5 |
| precision_full_encode_rollout_h5/fp32 | 1 | fp32 | 24.66881 | 24.62368 | 24.898592 | 100 |
| precision_full_encode_rollout_h5/bf16 | 1 | bf16 | 30.551147 | 30.524224 | 30.881824 | 100 |

### tdmpc2-cheetah · component-profiles · model_characterization · 22681898 · tdmpc2_wm_full_characterization.json

TD-MPC2 Cheetah Run 5M / A100; allow_tf32=True. [source](evidence/tdmpc2-cheetah/component-profiles/model_characterization/22681898/tdmpc2_wm_full_characterization.json)

| Component / parameter sweep | Batch | Precision | Mean ms | Median ms | p95 ms | Repeats |
| --- | --- | --- | --- | --- | --- | --- |
| components/state_encoder | 1 | fp32 | 0.179648 | 0.177888 | 0.1896 | 1000 |
| components/one_dynamics_step | 1 | fp32 | 0.271353 | 0.268624 | 0.28048 | 1000 |
| components/reward_head | 1 | fp32 | 0.223966 | 0.221728 | 0.23312 | 1000 |
| components/policy_prior | 1 | fp32 | 0.546001 | 0.541952 | 0.558912 | 1000 |
| components/q_ensemble_all | 1 | fp32 | 0.689335 | 0.679056 | 0.811616 | 1000 |
| components/native_core_rollout_h3 | 1 | fp32 | 1.418308 | 1.415168 | 1.42912 | 1000 |
| components/input_h2d_transfer | 1 | fp32 | 0.028521 | 0.02768 | 0.031232 | 1000 |
| horizon_sweep/1 | 1 | fp32 | 0.629289 | 0.630176 | 0.637184 | 1000 |
| horizon_sweep/3 | 1 | fp32 | 1.496392 | 1.49592 | 1.513792 | 1000 |
| horizon_sweep/5 | 1 | fp32 | 2.377017 | 2.375296 | 2.391232 | 1000 |
| horizon_sweep/10 | 1 | fp32 | 4.530315 | 4.531744 | 4.574176 | 1000 |
| batch_sweep_h3/1 | 1 | fp32 | 1.50005 | 1.499152 | 1.513728 | 1000 |
| batch_sweep_h3/8 | 8 | fp32 | 1.619007 | 1.617584 | 1.639424 | 1000 |
| batch_sweep_h3/32 | 32 | fp32 | 1.607395 | 1.60536 | 1.629312 | 1000 |
| batch_sweep_h3/512 | 512 | fp32 | 1.593824 | 1.59056 | 1.60784 | 300 |
| precision_native_h3/fp32 | 1 | fp32 | 1.395716 | 1.39408 | 1.41184 | 1000 |
| precision_native_h3/bf16 | 1 | bf16 | 2.096549 | 2.094368 | 2.116544 | 1000 |

### tdmpc2-cheetah · component-profiles · model_characterization · 22682138 · tdmpc2_wm_full_characterization.json

TD-MPC2 Cheetah Run 5M / A100; allow_tf32=True. [source](evidence/tdmpc2-cheetah/component-profiles/model_characterization/22682138/tdmpc2_wm_full_characterization.json)

| Component / parameter sweep | Batch | Precision | Mean ms | Median ms | p95 ms | Repeats |
| --- | --- | --- | --- | --- | --- | --- |
| components/state_encoder | 1 | fp32 | 0.175373 | 0.173664 | 0.185728 | 1000 |
| components/one_dynamics_step | 1 | fp32 | 0.264785 | 0.262016 | 0.273824 | 1000 |
| components/reward_head | 1 | fp32 | 0.217777 | 0.215584 | 0.227232 | 1000 |
| components/policy_prior | 1 | fp32 | 0.541894 | 0.539552 | 0.554368 | 1000 |
| components/q_ensemble_all | 1 | fp32 | 0.67985 | 0.669776 | 0.791808 | 1000 |
| components/native_core_rollout_h3 | 1 | fp32 | 1.358149 | 1.352416 | 1.371872 | 1000 |
| components/input_h2d_transfer | 1 | fp32 | 0.027282 | 0.026944 | 0.029632 | 1000 |
| horizon_sweep/1 | 1 | fp32 | 0.606628 | 0.603392 | 0.61344 | 1000 |
| horizon_sweep/3 | 1 | fp32 | 1.427498 | 1.423904 | 1.442208 | 1000 |
| horizon_sweep/5 | 1 | fp32 | 2.279707 | 2.274816 | 2.313408 | 1000 |
| horizon_sweep/10 | 1 | fp32 | 4.343113 | 4.331312 | 4.435392 | 1000 |
| batch_sweep_h3/1 | 1 | fp32 | 1.444664 | 1.440752 | 1.461536 | 1000 |
| batch_sweep_h3/8 | 8 | fp32 | 1.562267 | 1.557264 | 1.582432 | 1000 |
| batch_sweep_h3/32 | 32 | fp32 | 1.549961 | 1.546128 | 1.57248 | 1000 |
| batch_sweep_h3/512 | 512 | fp32 | 1.524023 | 1.52024 | 1.549024 | 300 |
| precision_native_h3/fp32 | 1 | fp32 | 1.356419 | 1.351648 | 1.373344 | 1000 |
| precision_native_h3/bf16 | 1 | bf16 | 2.06007 | 2.054096 | 2.094944 | 1000 |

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
