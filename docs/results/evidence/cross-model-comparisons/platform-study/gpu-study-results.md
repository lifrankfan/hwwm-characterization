# GPU characterization results

## 1. Study status

The planned collections and bounded scientific follow-up have ended. Both models have supported intervention findings, but the original full-success criteria are not met: a stable full native TD-MPC2 H200 scaling grid was not obtained. The randomized host-control experiment completed all 42 processes and did not resolve this instability. This report closes the analysis with that negative result and bounded, workload-specific conclusions; it does not declare every research-plan requirement passed. The [research plan](gpu-research-plan.md) defines the scope and the [execution protocol](gpu-study-protocol.md) defines measurement boundaries. No further batches are scheduled under the stopped protocols.

## 2. Summary of findings

Each finding is scoped to the fixed workloads in [section 3](#3-workload-and-clean-baselines): one checkpoint and one replay observation per model, single environment, FP32. The findings identify implementation costs and residual workload costs; they do not establish that either planner is inherently unsuitable for GPUs. Latencies are mean block medians. The Data column links the primary retained files; the linked sections give full source lists, sibling blocks, and caveats.

### 2.1 Supported findings

| # | Finding | Key evidence | Sections | Data |
| --- | --- | --- | --- | --- |
| F1 | TD-MPC2 eager decision latency is largely submission overhead. | Exact graph replay: A40 17.62 → 3.51 ms (80.09% lower); H200 10.61 → 3.10 ms (70.81% lower). A40 launches fall from 1,147 individual launch APIs to one graph launch plus two. | [4](#4-td-mpc2-dispatch-intervention-and-residual-scaling), [9](#9-exact-intervention-validation) | [A40 paired CSV](run-index/research-summary/tdmpc2-a40-paired.csv), [H200 paired CSV](run-index/research-summary/tdmpc2-h200-paired.csv), [exact validation](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-jbPZ7fVL/first_step-0.json) |
| F2 | Eager TD-MPC2 hides added candidate work; graph replay exposes it. | A40, 64 → 1,024 candidates: eager 17.62 → 18.06 ms, graph 3.51 → 9.66 ms. | [4](#4-td-mpc2-dispatch-intervention-and-residual-scaling) | [A40 paired CSV](run-index/research-summary/tdmpc2-a40-paired.csv), [high-candidate raw block](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-kGWg4mlE/first_step-0.json) |
| F3 | DINO-WM repeats initial-observation encoding at every planning iteration; within-decision caching removes it. | A40 3091.21 → 2765.42 ms (10.54% lower); H200 847.56 → 739.27 ms (12.78% lower). Predictor kernel count stays 1,044; peak allocation rises about 56 MiB. Most cost remains. | [5](#5-dino-wm-reuse-intervention), [9](#9-exact-intervention-validation) | [A40 paired CSV](run-index/research-summary/dino-a40-paired.csv), [H200 paired CSV](run-index/research-summary/dino-h200-paired.csv), [native profile](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-xGYFkRqf/first_step-0.json), [cached profile](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-pp79VVT3/first_step-0.json), [exact validation](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-OUBlM4BI/first_step-0.json) |
| F4 | DINO-WM pays directly for candidates and for dependent depth. | H200: 16× candidates gives about 14.68× latency and 1177.80 → 15729.48 MiB; iterations 1 → 6 give 285.52 → 1697.15 ms; horizon 3 → 7 gives 396.22 → 1305.64 ms. | [6](#6-dino-scaling-across-candidates-and-serial-depth) | [H200 grid summary](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/grid-summary.csv) |
| F5 | Added dependent work costs latency in both planners after the interventions. | A40 TD-MPC2 graph, iterations 3 → 6: 3.51 → 6.34 ms. Native call counts give 9 dependent DINO predictions and 15 dependent TD-MPC2 transitions per baseline decision. | [4](#4-td-mpc2-dispatch-intervention-and-residual-scaling), [6](#6-dino-scaling-across-candidates-and-serial-depth), [8](#8-measured-shapes-and-sequential-dependencies) | [six-iteration raw block](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-61smAS0i/first_step-0.json), [DINO stage map](run-index/research-summary/dino-h200-first_step-stages.json), [TD-MPC2 stage map](run-index/research-summary/tdmpc2-a40-first_step-stages.json) |
| F6 | Platform ratios are consistent within each model. | A40 / H200: DINO-WM 3.50–3.61; eager TD-MPC2 1.53–1.56. These are platform ratios, not isolated GPU speedups. | [7](#7-matched-gpu-platform-comparisons) | [DINO cross-GPU CSV](run-index/research-summary/dino-cross-gpu.csv), [TD-MPC2 cross-GPU CSV](run-index/research-summary/tdmpc2-cross-gpu.csv) |
| F7 | TD-MPC2 dynamics execute more efficiently at larger batch. | A40 counter fixtures, 16× candidates: replay time grows about 3.19×, occupancy 15.77% → 32.54%, scalar rate 1.728 → 8.082 TFLOP/s. | [10](#10-bounded-counter-evidence) | [64-candidate counters](../../tdmpc2-cheetah/captures/platform-study-2026-11/counter-tdmpc2-next-VHVl81wH/summary.json), [1,024-candidate counters](../../tdmpc2-cheetah/captures/platform-study-2026-11/counter-tdmpc2-next-3oiapLdi/summary.json) |
| F8 | The DINO-WM predictor mixes efficient matrix kernels with costly attention intermediates. | A40 early-window capture: one GEMM at 22.49 TFLOP/s against a 22.59 reference; 117.208 GB of DRAM traffic; `[64,16,588,588]` attention scores, about 1.416 GB. | [8](#8-measured-shapes-and-sequential-dependencies), [10](#10-bounded-counter-evidence) | [predictor counters](../../dino-wm-pusht/captures/platform-study-2026-11/counter-dino-predict-ZWqjBHFu/summary.json), [DINO A40 stage map](run-index/research-summary/dino-a40-first_step-stages.json) |
| F9 | Both intervention effects are robust to call order. | The optimized call is faster in all 360 retained pairs across four model/device combinations. | [15](#15-scientific-follow-up-stability-beyond-warmup) | [order sensitivity CSV](run-index/research-summary/paired-order-sensitivity.csv) |
| F10 | Negative result: warmup convergence did not predict measurement-window stationarity for eager TD-MPC2 on H200, and single-thread pinning did not remedy it. | 20 of 21 blocks pass warmup, four also pass the measured-window diagnostic. Under pinning, 10 of 21 processes and 1 of 7 configurations pass both gates. Cause unidentified. | [14](#14-remaining-evidence), [15](#15-scientific-follow-up-stability-beyond-warmup) | [measured-window diagnostic](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/measured-stability.json), [host-control analysis](../../tdmpc2-cheetah/captures/platform-study-2026-11/host-stability-bCryy8jo/host-analysis.json), [per-process CSV](../../tdmpc2-cheetah/captures/platform-study-2026-11/host-stability-bCryy8jo/host-blocks.csv) |

### 2.2 Not established

- A complete stable native TD-MPC2 scaling curve on H200, or the cause of its timing variability.
- A pure serialization penalty at fixed arithmetic, or a whole-planner compute or bandwidth bound.
- Any benefit from changing attention execution; it was not tested.
- A model ranking, a universal architectural GPU mismatch, task quality, or energy efficiency.
- Publication-level novelty; see [section 13](#13-related-work-and-contribution-assessment) and [section 16](#16-final-scientific-disposition).

## 3. Workload and clean baselines

Each model uses one fixed checkpoint, one environment, 64 candidates, eight elites, horizon five, and three planning iterations. DINO-WM uses PushT validation episode zero, three history frames, and fixed goal frame 40. TD-MPC2 uses the cheetah-run reset observation, its 5M model, and 24 policy proposals. The boundary is CPU inputs to the first physical CPU action. There are no simulator steps inside timing.

Both models run FP32 with TF32 disabled. DINO-WM uses PyTorch 2.3.0/CUDA 12.1; TD-MPC2 uses PyTorch 2.7.1/CUDA 12.6. Within each model, these versions match across GPU types. Default device power limits are 300 W for A40 and 700 W for H200. CPU affinity, device identity, clocks, checkpoint hashes, and executed sources are retained per process. Host differences remain a confound for attributing cross-device whole-decision ratios solely to GPU hardware.

The [artifact manifest](run-index/research-summary/artifacts.json) separately identifies both world-model checkpoints, DINO's frozen encoder weights, its model configuration, and the files used for its fixed dataset observation. This supplements the per-process capture metadata: the frozen encoder is loaded separately through the pinned DINOv2 source revision, so the world-model checkpoint hash alone does not identify all weights. Retained world-model hashes have been checked against the available process and counter-fixture reports.

A [CPU reconstruction of TD-MPC2's reset fixture](run-index/research-summary/tdmpc2-reset-fixture.json) retains the 17 observation values and a byte-level hash from the same task/seed protocol. It supplements the environment and version metadata; the original timed reports identify the task/reset seed rather than storing input bytes.

The table uses first-step planning after warmup, with three independent process blocks and 30 clean calls per block. Mean block median and mean block p95 are descriptive summaries, not pooled quantiles or confidence intervals. All first-step warmup gates shown here passed. One separate TD-MPC2 H200 warm-start block failed convergence and remains marked in its source report.

| Model | GPU | Mean block median ms | Block median range ms | Mean block p95 ms | Separate-pass peak allocated MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| DINO-WM | A40 | 3071.08 | 3055.72–3084.56 | 3081.19 | 4065.16 |
| DINO-WM | H200 | 840.03 | 839.76–840.50 | 841.21 | 4088.16 |
| TD-MPC2 | A40 | 17.56 | 17.44–17.62 | 17.80 | 41.73 |
| TD-MPC2 | H200 | 9.73 | 9.12–10.12 | 10.75 | 65.61 |

Sources: [DINO A40 block zero](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-xGYFkRqf/first_step-0.json), [DINO H200 summary](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-RWfRJjq8/summary.json), [TD-MPC2 A40 summary](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-aPWzYZgY/summary.json), and [TD-MPC2 H200 summary](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-MJl1bzxg/summary.json). Sibling block-one and block-two files supply the remaining observations. Model latencies are not a task-matched model ranking.

The separate semantic-instrumentation pass adds approximately 0.66% wall time for DINO on A40 and 0.17% on H200 in baseline block zero. TD-MPC2's corresponding overhead is 33.69% and 36.63%. These are descriptive comparisons against each process's clean timing, not corrected stage estimates. They explain why profiler or instrumented durations cannot replace clean decision latency. Each linked baseline report retains `attribution.relative_overhead`, raw pass samples, setup duration, and the cold first-call duration separately.

## 4. TD-MPC2 dispatch intervention and residual scaling

Graph replay captures the native GPU planner, preserves neural arithmetic and RNG behavior, and includes an additional static-input copy in the measured path. It retains the CPU observation/action boundary. In each process, 30 eager/optimized pairs alternate their order and restore the same observation, planner state, and RNG before each call.

| A40 configuration at horizon five | Paired eager mean block median ms | Paired graph mean block median ms |
| --- | ---: | ---: |
| 64 candidates, three iterations | 17.62 | 3.51 |
| 1,024 candidates, three iterations | 18.06 | 9.66 |
| 64 candidates, six iterations | 31.25 | 6.34 |

Each row has three independent processes and passed the convergence and exact intervention checks. Eager latency hides much of the cost of increasing candidate work; graph latency reveals that cost. Increasing iterations extends the dependency chain in both modes. This is evidence for a runtime limitation followed by residual shape and dependency costs, rather than a universal GPU mismatch.

![Paired TD-MPC2 latency on A40](run-index/research-summary/tdmpc2-a40-paired.png)

Figure whiskers show the range of process-block medians. The [source CSV](run-index/research-summary/tdmpc2-a40-paired.csv) identifies every contributing directory and block. Raw paired samples are in [baseline-shape graph block zero](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zzyVxRfM/first_step-0.json), [high-candidate graph block zero](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-kGWg4mlE/first_step-0.json), and [six-iteration graph block zero](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-61smAS0i/first_step-0.json), with two sibling blocks per configuration.

In the baseline-shape A40 capture, eager execution has 1,147 individual kernel launch APIs. Graph replay has one graph launch plus two individual launch APIs. Graph execution also includes RNG bookkeeping; kernel counts need not be identical. These are separate profiler captures and their kernel times must not be substituted for clean latency.

The same intervention works on H200: paired mean block medians decrease from 10.61 ms eager to 3.10 ms graph, a 70.81% reduction. There are three processes with 30 pairs each, all optimized warmup gates pass, and native paired medians vary across processes while graph timing remains stable. This supports the dispatch mechanism across both devices; it does not isolate CPU, driver, and GPU contributions to the difference between their eager latencies. See the [H200 paired figure](run-index/research-summary/tdmpc2-h200-paired.png), [source CSV](run-index/research-summary/tdmpc2-h200-paired.csv), and [raw block zero](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-wBKsqqeP/first_step-0.json).

The extended H200 eager sweep covers candidate and horizon axes whose blocks passed the original warmup gate; later clean-window stability was not an acceptance criterion for that collection. Candidate levels 64 / 256 / 1,024 have mean block medians 11.27 / 12.04 / 11.37 ms and separate-pass peak allocations 65.61 / 76.62 / 118.58 MiB. The nonmonotonic latency does not establish that more candidates are faster; eager dispatch and process variation obscure this added GPU work. Horizon levels 3 / 5 / 7 give 8.45 / 11.27 / 13.71 ms, consistent with additional dependent rollout work. Three versus six iterations give 11.27 versus 20.02 ms with nearly unchanged peak allocation. The one-iteration point remains nonconverged and is excluded from accepted timing claims. The [source table](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zG2rlnxp/grid-summary.csv) explicitly marks validity, and each accepted configuration retains a validated stage map. This is still an incomplete iteration sweep.

## 5. DINO-WM reuse intervention

The intervention caches the original full-candidate-batch initial-observation embeddings only within one decision. It preserves encoder batch size and arithmetic, and leaves candidate sampling, prediction, scoring, and refitting unchanged. The normal three-iteration planner computes those same features three times; the intervention computes them once.

In separate A40 profiler captures, the initial/goal encoding region's summed kernel duration decreases from 485.33 ms to 161.45 ms. Predictor summed kernel duration is 2307.05 ms before caching and 2297.90 ms afterward; the predictor kernel count remains 1,044. The total captured kernel count decreases from 2,083 to 1,601. This supports the predicted mechanism.

The completed three-process paired study reduces the mean block median from 3091.21 ms to 2765.42 ms, a 10.54% reduction. Each process contains 30 alternating pairs. The separately measured peak allocation rises from 4065.16 MiB native to 4121.17 MiB cached: reuse trades approximately 56 MiB of retained feature storage for less computation. It does not remove prediction's attention intermediates.

![Paired DINO latency on A40](run-index/research-summary/dino-a40-paired.png)

See the [paired source CSV](run-index/research-summary/dino-a40-paired.csv), [paired raw block zero](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-IjzeClBG/first_step-0.json), and [unpaired cached first-step and warm-start summary](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-oyvJjHBm/summary.json). All corresponding warmup gates and exact checks passed.

Sources: [native DINO block zero](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-xGYFkRqf/first_step-0.json) and [cache pilot block zero](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-pp79VVT3/first_step-0.json), with their sibling Chrome traces. These profiled kernel sums describe their own captures and are not additive shares of clean decision latency.

On H200, the completed paired study reduces mean block medians from 847.56 ms native to 739.27 ms cached, approximately 12.78%. All six first-step/warm-start timing blocks pass convergence, and the dedicated five-seed checks preserve every iteration score, action, planner state, and RNG exactly. See the [paired source table](run-index/research-summary/dino-h200-paired.csv), [paired figure](run-index/research-summary/dino-h200-paired.png), and [raw first-step block zero](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-NqZVxLRx/first_step-0.json). This confirms within-decision encoder reuse on both tested platforms.

## 6. DINO scaling across candidates and serial depth

The complete H200 grid contains seven configurations, each with three independent processes and 30 measured calls. All convergence, replay, and source-consistency gates passed. Each axis changes one setting from the 64-candidate, horizon-five, three-iteration baseline. This grid uses a separate allocation from the initial baseline table.

| Axis | Levels | Mean block medians ms | Predictor calls per decision | Peak allocated MiB |
| --- | --- | --- | --- | --- |
| Candidates N | 16 / 64 / 256 | 224.56 / 849.63 / 3296.78 | 9 / 9 / 9 | 1177.80 / 4088.16 / 15729.48 |
| Horizon H | 3 / 5 / 7 | 396.22 / 849.63 / 1305.64 | 3 / 9 / 15 | 3952.83 / 4088.16 / 4165.49 |
| Iterations I | 1 / 3 / 6 | 285.52 / 849.63 / 1697.15 | 3 / 9 / 18 | 3972.16 / 4088.16 / 4088.16 |

Increasing candidates sixteen-fold raises latency about 14.68-fold. Unlike eager TD-MPC2, this workload pays directly for most of the added candidate work. Increasing horizon adds dependent calls over a fixed three-frame attention window; it does not increase the active token context. Two additional action chunks add six predictor invocations per decision and approximately 454 ms. Iterations nearly multiply decision latency while peak allocation changes little beyond the first iteration.

![DINO H200 scaling](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/scaling.png)

The [memory curves](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/memory.png) show a much stronger capacity effect from candidate count than from sequential depth. The [source table](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/grid-summary.csv) and [validated summary](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/grid-summary.json) retain each block range, workload, and analytic matrix work. PDF versions accompany both figures.

The 256-candidate capture contains 2,472 kernels versus 2,094 at 64 candidates, despite nine predictor invocations in both. Predictor regions account for the 378 extra launches. Kernel launch count can therefore change with tensor size even when native model-call counts stay fixed; the data do not isolate a single backend cause. Shape/dependency maps are retained in each configuration's `stage-map` directory.

## 7. Matched GPU platform comparisons

Matched DINO native first-step points show a consistent platform difference across candidate count and sequential depth. Each entry contains three independent processes and 30 measured calls per process, with passing gates. The comparison checks identical checkpoint, workload, FP32 settings, and PyTorch/CUDA versions across devices.

| Candidates / horizon / iterations | A40 mean block median ms | H200 mean block median ms | A40 / H200 ratio |
| --- | ---: | ---: | ---: |
| 16 / 5 / 3 | 786.93 | 224.56 | 3.50 |
| 64 / 5 / 3 | 3071.08 | 849.63 | 3.61 |
| 64 / 5 / 6 | 6107.67 | 1697.15 | 3.60 |

![Matched DINO platform comparison](run-index/research-summary/dino-cross-gpu.png)

The [source CSV](run-index/research-summary/dino-cross-gpu.csv) and [comparison manifest](run-index/research-summary/dino-cross-gpu.json) retain block ranges, sample counts, and both source directories. Ratios describe the tested platforms, not an isolated GPU causal speedup: host configuration and unlocked clocks differ. These points confirm the scaling mechanism on both devices, without establishing a universal crossover or deployment optimum. The matched TD-MPC2 points below use passing configurations from the extended timing collection; the separate one-iteration convergence failure does not enter these comparisons.

For TD-MPC2, all three preselected H200 points pass their original warmup gates; that does not certify stationarity during subsequent measurement. A40 uses 30 calls per process and H200 uses 100; each has three independent processes. The longer H200 collection gives a different baseline from the initial allocation, reinforcing the need to retain allocation variability.

| Candidates / horizon / iterations | A40 mean block median ms | H200 mean block median ms | A40 / H200 ratio |
| --- | ---: | ---: | ---: |
| 64 / 5 / 3 | 17.56 | 11.27 | 1.56 |
| 1,024 / 5 / 3 | 17.34 | 11.37 | 1.53 |
| 64 / 5 / 6 | 31.27 | 20.02 | 1.56 |

![Matched TD-MPC2 platform comparison](run-index/research-summary/tdmpc2-cross-gpu.png)

The [source CSV](run-index/research-summary/tdmpc2-cross-gpu.csv) and [comparison manifest](run-index/research-summary/tdmpc2-cross-gpu.json) retain all block ranges and verify matched workload, weights, arithmetic, and software. Eager latency stays nearly flat across candidate endpoints on both platforms, while increasing iterations extends latency. Host submission cost remains a confound, so these platform ratios do not isolate a GPU hardware speedup.

## 8. Measured shapes and sequential dependencies

The native call counts agree on A40 and H200. At the baseline settings, the shape maps below are measured within native decisions and checked against a separate attribution pass. `N` is candidates, `H` is horizon, `I` is planning iterations, and DINO history length `M` is three.

| Model and stage | Representative input | Calls per baseline decision | Dependency |
| --- | --- | ---: | --- |
| DINO goal encoding | `[1,1,3,224,224]` visual input | 1 | Goal features feed each iteration's score |
| DINO initial-history encoding | `[64,3,3,224,224]` visual input | 3 | Repeated at each planning iteration |
| DINO prediction | `[64,3,196,404]` latent window | 9 | `I × (H−M+1)` dependent predictions |
| DINO scoring | Final predicted features for 64 candidates | 3 | Each score/refit determines the next candidate distribution |
| TD-MPC2 observation encoding | `[1,17]` | 1 | Encoded state feeds proposal and candidate rollouts |
| TD-MPC2 proposal dynamics | `[24,512]` latent plus `[24,6]` action | 4 | `H−1` dependent proposal transitions |
| TD-MPC2 proposal actor | `[24,512]` | 5 | One policy sample per proposal timestep |
| TD-MPC2 candidate dynamics | `[64,512]` latent plus `[64,6]` action | 15 | `I × H` dependent transitions |
| TD-MPC2 candidate reward | Same candidate state/action dimensions | 15 | One reward prediction per transition |
| TD-MPC2 terminal actor and Q | `[64,512]` latent; Q receives `[64,6]` action | 3 each | Tail estimate precedes each distribution update |

The Q ensemble's observed matrix batches include `(5,64,518) × (5,518,512)` and `(5,64,512) × (5,512,101)`. All five networks are evaluated before the native two-network subsample/average. The same actor and dynamics weights encounter proposal batch 24 and candidate batch 64, so a stage's name alone does not specify its GPU workload.

The native ranges cover dominant neural and scoring work, while unwrapped planner operations remain under `native/decision`. This is not a complete elapsed-stage decomposition. In the separate baseline captures, semantic ranges account for nearly all DINO kernel duration and most TD-MPC2 kernel duration; host submission gaps remain a separate part of decision latency.

DINO resizes the 224×224 model input to 196×196 inside observation encoding. The measured patch convolution receives `[192,3,196,196]` for 64 three-frame candidate histories and produces 196 patch tokens per frame. Its active prediction context therefore contains 588 patch tokens, with latent width 404 and 16 attention heads. An explicit attention-score tensor at batch 64 has shape `[64,16,588,588]`, about 1.416 GB in FP32. Its active window shape stays fixed while the rollout grows, but the measured latent batch strides change from 237552 to 316736 to 395920 elements. The repeated initial visual input has zero candidate-batch stride before encoding. Shape extents, layout, and repetition therefore need separate treatment.

These are logical dependencies, not a concurrency timeline:

```mermaid
flowchart LR
  subgraph dino["DINO-WM"]
    D0[CPU history and goal] --> DG[Encode goal once]
    D0 --> DI[Sample candidate sequences]
    DI --> DE[Encode initial histories]
    DE --> DP[Sequential prediction windows]
    DG --> DS[Goal score]
    DP --> DS
    DS --> DU[Refit elite distribution]
    DU -->|next iteration| DI
    DU --> DA[CPU physical action]
  end
  subgraph td["TD-MPC2"]
    T0[CPU observation] --> TE[Encode once]
    TE --> TP[Sequential policy proposals]
    TP --> TI[Sample candidate sequences]
    TI --> TR[Sequential dynamics and reward]
    TR --> TQ[Terminal actor and Q ensemble]
    TQ --> TU[Update elite distribution]
    TU -->|next iteration| TI
    TU --> TA[CPU action]
  end
  classDef encoding fill:#dbeafe,stroke:#1d4ed8;
  classDef prediction fill:#ccfbf1,stroke:#0f766e;
  classDef planning fill:#fce7f3,stroke:#be185d;
  class DG,DE,TE encoding;
  class DP,TR,TQ prediction;
  class DI,DS,DU,TP,TI,TU planning;
```

Measured maps and matrix censuses: [DINO A40](run-index/research-summary/dino-a40-first_step-stages.json), [DINO H200](run-index/research-summary/dino-h200-first_step-stages.json), [TD-MPC2 A40](run-index/research-summary/tdmpc2-a40-first_step-stages.json), and [TD-MPC2 H200](run-index/research-summary/tdmpc2-h200-first_step-stages.json). Each has a sibling CSV. Increasing candidates changes parallel matrix work; increasing horizon or iterations extends these dependency chains. The scaling studies test their resulting latency effects.

## 9. Exact intervention validation

On A40, both interventions match eager execution exactly for every iteration's score outputs, selected physical actions, CPU/CUDA Torch RNG state, and full returned DINO action plans or TD-MPC2 previous means. Checks use five RNG seeds and both first-step and restored warm-start cases. Tolerances are zero. These checks establish equivalence on the replay fixtures; they are not a task-success evaluation over control trajectories.

Sources: [DINO first-step validation](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-OUBlM4BI/first_step-0.json), [DINO warm-start validation](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-OUBlM4BI/warm_start-0.json), [TD-MPC2 first-step validation](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-jbPZ7fVL/first_step-0.json), and [TD-MPC2 warm-start validation](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-jbPZ7fVL/warm_start-0.json). H200 TD-MPC2 also passes these checks for [first-step](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-mGceRQnl/first_step-0.json) and [warm-start](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-mGceRQnl/warm_start-0.json). H200 DINO also passes these checks for [first-step](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-wINqgZVY/first_step-0.json) and [warm-start](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-wINqgZVY/warm_start-0.json).

## 10. Bounded counter evidence

The A40 TD-MPC2 dynamics probe captures the first native candidate-batch invocation at 64 candidates, with latent width 512 and action width six. All 13 kernels in that fixture were collected. Counter replay uses cache-control all and unlocked clocks; this is one early invocation, not every invocation in the planner.

| Quantity | Measured value |
| --- | ---: |
| Summed replay kernel duration | 0.068192 ms |
| Scalar FP32 instruction work | 117.815 million FLOPs |
| Measured DRAM read plus write traffic | 7.570 MB |
| Aggregate scalar FP32 rate | 1.728 TFLOP/s |
| Aggregate DRAM rate | 111.009 GB/s |
| Duration-weighted achieved occupancy | 15.77% |
| Separate 4096³ FP32 GEMM reference | 23.002 TFLOP/s |
| Separate 256 MiB streaming-copy reference | 560.886 GB/s |

Scalar work is FADD + FMUL + 2×FFMA thread instructions, without an extra warp multiplier. It excludes special, integer, and tensor instructions. Copy calibration uses logical read/write bytes rather than counter-measured DRAM traffic. Low rates relative to these references and low occupancy motivate a shape-sensitivity test; they do not prove bandwidth saturation or isolate the limiting resource of the whole stage.

The [fixture and calibration](../../tdmpc2-cheetah/captures/platform-study-2026-11/counter-tdmpc2-next-VHVl81wH/fixture.json), [counter summary](../../tdmpc2-cheetah/captures/platform-study-2026-11/counter-tdmpc2-next-VHVl81wH/summary.json), and [per-kernel table](../../tdmpc2-cheetah/captures/platform-study-2026-11/counter-tdmpc2-next-VHVl81wH/kernels.csv) retain the measurements.

At 1,024 candidates, the same dynamics stage uses ten kernels and 0.217216 ms of summed replay time. Scalar FP32 rate rises to 8.082 TFLOP/s, DRAM rate to 196.149 GB/s, and duration-weighted occupancy to 32.54%. The candidate batch grows 16-fold while replay time grows about 3.19-fold. GEMM selection changes as well: the small-batch path includes split-K reduction kernels, while the larger-batch path does not. The [large-batch fixture](../../tdmpc2-cheetah/captures/platform-study-2026-11/counter-tdmpc2-next-3oiapLdi/fixture.json) and [summary](../../tdmpc2-cheetah/captures/platform-study-2026-11/counter-tdmpc2-next-3oiapLdi/summary.json) support a shape-dependent execution regime, consistent with graph replay exposing sublinear candidate scaling. These two captures do not identify one universal saturation point.

The DINO A40 predictor capture includes all 116 kernels of one prediction window at 64 candidates. Its summed replay kernel duration is 249.06 ms, scalar instruction work is 2.574 trillion FLOPs, and measured DRAM read/write traffic is 117.208 GB. Aggregate rates are 10.335 TFLOP/s and 470.595 GB/s; duration-weighted occupancy is 56.01%. One GEMM reaches 22.49 TFLOP/s, close to its separate 22.59 TFLOP/s GEMM reference. Softmax kernels reach approximately 649 GB/s of measured DRAM traffic, exceeding the 560.86 GB/s logical streaming-copy reference. The copy calibration is therefore not a universal bandwidth ceiling.

This is a mixture of efficient matrix kernels and costly attention intermediates, rather than uniformly poor GPU execution. The traffic and kernel mix motivate attention-materialization tests, but no speedup from changing attention is claimed. The capture covers an early window; later windows have different input strides. See the [DINO fixture](../../dino-wm-pusht/captures/platform-study-2026-11/counter-dino-predict-ZWqjBHFu/fixture.json), [summary](../../dino-wm-pusht/captures/platform-study-2026-11/counter-dino-predict-ZWqjBHFu/summary.json), and [kernel table](../../dino-wm-pusht/captures/platform-study-2026-11/counter-dino-predict-ZWqjBHFu/kernels.csv). Both counter analyses have been checked against independent base-unit exports from the same Nsight reports.

## 11. Interpretation and limits

At the tested single-environment FP32 boundary, TD-MPC2 exhibits two distinct costs. Native small-batch planning has substantial submission overhead: graph replay preserves behavior and sharply lowers decision latency on both GPUs. Residual graph latency increases with candidates and sequential iterations, and the dynamics counter captures show higher efficiency with larger batches. These results support improving execution and batching before attributing eager latency to an architectural mismatch.

DINO-WM pays directly for candidate work, repeated history encoding, and serial prediction windows. Full-batch history reuse removes a measured redundancy on both GPUs, but most prediction work remains. The predictor combines fast GEMMs with large attention intermediates and substantial memory traffic. Equivalent attention execution is a motivated follow-up, not a measured improvement in this study. Neither intervention removes the planner's dependence on previous rollout states and distribution updates.

The strongest portable result is the mechanism, not an absolute latency threshold. H200 and A40 reproduce dispatch sensitivity and encoder reuse, but host configuration, clocks, and power limits differ. Models use different tasks and software stacks, so their absolute latencies do not establish a model ranking. One checkpoint and one fixed replay observation per model limit generalization to other tasks, model sizes, evolving trajectories, or precision modes. Warm-start measurements restore a prepared state; they are not a closed-loop control evaluation.

Exact scores, actions, planner state, and RNG checks establish equivalence for the tested fixtures and five seeds. They do not establish task quality under arbitrary trajectories. Counter replay covers selected native invocations on A40 with controlled cache flushing, separately from latency timing; scalar instruction counts and empirical references do not prove a universal roofline. Process ranges are descriptive uncertainty, not confidence intervals. Failed warmup gates remain failed even when scheduler exit status is successful.

## 12. Answer to the research question

The measured limiting structure differs between these two fixed workloads. Small, dependent TD-MPC2 operations expose substantial submission cost in eager execution; larger DINO prediction windows already do substantial GPU work, with an additional avoidable repetition of initial encoding. Operator family alone does not predict either regime.

![Paired optimization effects for both models on both GPUs](run-index/research-summary/optimization-summary.png)

Each pair is normalized to its own native latency at the baseline configuration; whiskers show the range of process-block ratios. The [source CSV](run-index/research-summary/optimization-summary.csv) is derived from the four paired tables in sections [4](#4-td-mpc2-dispatch-intervention-and-residual-scaling) and [5](#5-dino-wm-reuse-intervention). The remaining share is not an additive decomposition, and the absolute latencies are not a model ranking.

| Mechanism | Evidence and controlled change | Whole-decision effect | Residual and inference limit |
| --- | --- | --- | --- |
| TD-MPC2 execution overhead | Native graph replay, exact fixture parity, and reduction from 1,147 individual launch APIs to one graph launch plus two individual launches in the A40 captures | A40 paired 17.62 → 3.51 ms (80.09% lower); H200 10.61 → 3.10 ms (70.81% lower) | Remaining graph latency includes GPU work, copies, synchronization, and host boundary costs. The reduction is not an exact additive measurement of CPU launch time. |
| TD-MPC2 small candidate shapes | At A40, increasing candidates 64 → 1,024 raises paired graph latency 3.51 → 9.66 ms; native dynamics replay time grows only 3.19× for 16× candidates, with higher scalar rate and occupancy | Eager latency stays approximately flat while replay exposes additional work | Shape affects execution efficiency; two counter fixtures do not locate a universal saturation threshold. |
| DINO repeated initial encoding | Cache the same full-batch history embeddings within a decision; encoding kernel duration falls while predictor call and kernel counts remain unchanged | A40 paired 3091.21 → 2765.42 ms (10.54% lower); H200 847.56 → 739.27 ms (12.78% lower) | Approximately 89.46% and 87.22% of native latency remain respectively; those residuals are not a pure prediction-time decomposition. |
| Dependent rollout and planning updates | Separate horizon and iteration sweeps; actual native call counts establish sequential chains | DINO H200 iterations 1 → 6: 285.52 → 1697.15 ms; A40 TD-MPC2 graph iterations 3 → 6: 3.51 → 6.34 ms | The sweeps add both dependent work and total arithmetic. They establish the cost of the tested dependency chains, not a separately quantified penalty from serialization alone. |
| DINO attention work and intermediates | Measured 588-token window, explicit attention-score shape, and a complete early-window counter capture with efficient GEMMs and substantial traffic | Prediction remains after encoder reuse; candidate scaling closely tracks added work | A mixture of kernel limits is observed. Attention replacement was not tested, so materialization is a measured cost and optimization hypothesis rather than a proven avoidable latency fraction. |

Intervention effects are paired estimates within their own allocations; do not subtract independent baseline tables or add percentages across models. The effects do not partition all decision time into disjoint mechanisms. In particular, execution overhead interacts with the GPU work it can overlap, and increasing horizon changes total work as well as dependency depth. The evidence supports mechanism-specific improvements before a claim of architectural mismatch. No alternative processor was measured.

## 13. Related work and contribution assessment

This study applies established GPU analysis and optimization methods. NVIDIA's [CUDA Graphs demonstration](https://developer.nvidia.com/blog/cuda-graphs/) explains submission overhead for short dependent kernels and graph replay as a remedy. Thus neither observing launch overhead nor applying graph capture is a new technique. Our paired timings and native launch traces test the magnitude of that mechanism within the stated planning boundary.

The original [DINO-WM paper](https://proceedings.mlr.press/v267/zhou25t.html) establishes planning with predicted pretrained patch features. Its architecture is prior work; identifying attention and matrix multiplication is descriptive evidence. The [world-model survey](https://arxiv.org/pdf/2606.00133), provides broader world-model context. A stage/operator inventory alone does not establish a distinct contribution.

A particularly close contemporary preprint, [Planners Exploit Deterministic Error: Dithered Low-Bit World Models](https://arxiv.org/abs/2611.11780), submitted November 9, 2026, reports CUDA-graph-captured TD-MPC2 inference and evaluates both TD-MPC2 and DINO-WM under quantization. Its abstract reports integer inference improvements against FP32 but not against its BF16 baseline. This is direct prior use of graphs in TD-MPC2, so this study must not claim the first such application. Its reported quantized comparisons change arithmetic; our intervention instead tests exact replay equivalence in strict FP32. Section VI also explicitly reports eager launch limitation and whole-step graph capture. Its latency map varies model size and candidates on A40; ours fixes one checkpoint per model and separates candidate, horizon, and iteration scaling with A40/H200 confirmation. This overlap further weakens a standalone novelty claim for dispatch sensitivity.

Other primary systems work establishes the broader mechanisms and optimization space:

| Primary source | Established result relevant here | What this study can add or cannot infer |
| --- | --- | --- |
| [FlashAttention (Dao et al., 2022)](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html) | Tiling exact attention reduces traffic between HBM and SRAM. | DINO's measured materialization and traffic identify a relevant opportunity; no attention replacement was tested, so its benefit and numerical parity are unproven. |
| [Roofline (Williams, Waterman, Patterson)](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf) | Relates attainable arithmetic rate to operational intensity and resource ceilings. | Selected scalar counters and empirical references contextualize kernels; they do not assign a single bound to the whole planner or account for host gaps. |
| [CUDA MPC (Akbari and Greeff, 2026)](https://arxiv.org/abs/2608.03051) | Co-designs a GPU-native optimizer with a fused device solve to reduce dispatch and memory traffic. | Execution organization in MPC is established systems work. Its optimizer differs from our pretrained sampling planners, so reported speedups are not comparable benchmarks. |
| [TurboMPC (Bravo-Palacios et al., 2026)](https://arxiv.org/abs/2606.24039) | Implements differentiable SQP/ADMM MPC entirely on GPU. | Efficient GPU planning is already demonstrated for other formulations. Our measurements cannot imply that sequential planning is universally unsuitable for GPUs. |

This targeted review covers the nearest mechanisms found, not an exhaustive proof of absence. Primary-source abstracts establish the last two comparisons; their detailed implementations are not evaluated here. The tested FP32 baseline is an explicit experimental control, not a claim that it is the best deployment precision. Existing faster arithmetic baselines in related work limit any deployment-speed claim from strict FP32 alone.

The candidate contribution is a reproducible mechanism study connecting actual shapes, layouts, repeated work, and dependent planner calls to whole-decision scaling and residual cost on two GPU platforms. The present evidence supports a useful characterization: execution overhead and avoidable encoding account for different fractions of the two measured workloads, while dependent prediction remains after those interventions. It does not yet establish a new optimization algorithm, universal GPU mismatch, or publication-level novelty. Feature reuse is an established optimization principle; its measured benefit here is a workload-specific finding. A [targeted primary-source and evidence review](characterization-review.md) supports presenting this as characterization; publication-level novelty is not established. The final timing diagnostic is complete but does not resolve the one-iteration convergence failure.

## 14. Remaining evidence

The extended H200 TD-MPC2 grid completed with 100 measured calls per process, 20-call warmup windows, a 300-call cap, and unchanged 2% median/5% p95 convergence thresholds. Nineteen of 21 blocks passed. Two of the three one-iteration blocks failed the median gate with final relative spans of 2.77% and 3.94%; their tail spans were within threshold. All three six-iteration blocks passed this extension, although process medians still vary. The [raw one-iteration block zero](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zG2rlnxp/iterations-1/first_step-0.json) and its siblings retain both warmup and clean samples. A successful Slurm exit does not make these timings stable. The strict grid analysis correctly rejects the collection, so a complete stable TD-MPC2 curve is not yet claimed.

The final [larger-window diagnostic](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/grid-summary.json) ran as job 23817223 on `gpuH200x8-interactive`, completing November 12, 2026 at 14:10:06 CST in 6 minutes 34 seconds with exit code `0:0`. It retained all seven configurations, three independent processes each, 300 measured calls per process, 100-call warmup windows, and a 1,500-call cap with unchanged thresholds. Twenty of 21 blocks passed. The [one-iteration block one](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/iterations-1/first_step-1.json) failed the median gate at 2.685% against the 2% limit; its p95 span was 4.206%, within the 5% limit. Its two sibling blocks passed. Passing siblings do not validate the three-block configuration, and its one-iteration point remains excluded from accepted timing claims. The partial grid export marks this configuration invalid and omits it from the generated timing curve.

Retain the original grid, the 100-call extension, and this final diagnostic as separate evidence. Per the protocol, do not rerun blocks until they pass or relax the thresholds. Existing accepted extended-grid tables remain tied to their original collection; the diagnostic does not replace them selectively. The audit now checks the final diagnostic and still passes 25 of 26 requirements, explicitly leaving complete stable TD-MPC2 scaling unmet. Scheduler accounting confirms the original collection jobs are terminal with no unknown records; the separately declared host-policy follow-up below also completed successfully at the scheduler level. The [release review](characterization-review.md) checks the headline paired arithmetic, figure previews, and cited primary-source scope. Successful execution is not full study completion: the stable scaling requirement remains unmet.

## 15. Scientific follow-up: stability beyond warmup

A retrospective check of the final diagnostic divides each 300-call clean series
into its three consecutive 100-call windows and applies the same span calculation
used by warmup. Twenty of 21 blocks passed their original warmup gate, but only
five pass both measured-window span limits; only four pass both warmup and the
measured-window diagnostic. Sixteen exceed a 2% measured median span. Two baseline
blocks shift by roughly 9–11%, and one horizon-three block shifts by roughly 14%.
These are exploratory diagnostics, not a retroactive change to the original
acceptance procedure. Warmup convergence alone is insufficient evidence of later
stationarity. Absolute medians and small eager candidate differences therefore
need stronger qualification than the original warmup-only gate provided.

![Warmup versus measured-window median spans](run-index/research-summary/measured-stability.png)

The [raw diagnostic table](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/measured-stability.json)
and [robustness summary](run-index/research-summary/robustness.json) retain every
block. This observation establishes timing variation, not its scheduler, thread,
CPU-frequency, or GPU-clock cause.

A separate post hoc sensitivity check strengthens the headline paired intervention
results without resolving absolute timing stability. Across all four model/device
combinations, the optimized call is faster in all 360 retained pairs (90 per
combination, three processes each). Splitting pairs by native-first versus
optimized-first ordering preserves the direction in every process. The
[order sensitivity CSV](run-index/research-summary/paired-order-sensitivity.csv)
retains each process's ratios for both orders. Calls are temporally correlated;
360 favorable pairs are descriptive robustness evidence, not 360 independent
replications or a population significance test.

The experiment following the frozen [host-control protocol](host-stability-protocol.md)
completed as job 23899297 on November 13, 2026 at 14:43:47 CST, exit `0:0`, in
10 minutes 49 seconds. All 42 scheduled fresh processes completed. The
[analysis](../../tdmpc2-cheetah/captures/platform-study-2026-11/host-stability-bCryy8jo/host-analysis.json) validates the
protocol and executed-source hashes, randomized schedule, affinity, thread-policy
records, workload/checkpoint/software identity, exact reported actions across
policies, internal replay checks, and all 14 block-zero shape/trace captures.
Warmup and clean-window decisions were recalculated from the raw samples.

| Gate | Original eight-thread policy | Pinned single-thread policy |
| --- | ---: | ---: |
| Warmup passed | 19/21 | 21/21 |
| All three clean windows passed | 8/21 | 10/21 |
| Both passed | 8/21 | 10/21 |
| Configurations with all three processes passing both | 0/7 | 1/7 |

Only pinned `iterations-6` passed both gates in all three processes. The host policy
therefore did not deliver a complete stable grid. Pinning was slower in 19 of 21
configuration/block contrasts; pinned/original process-median ratios ranged from
0.995 to 1.194. That range describes this experiment, not a population uncertainty
interval or a general speedup. The small difference in process pass counts does
not establish a reliable improvement in stability. Worst observed clean-window
median spans were 6.06% original and 14.60% pinned; worst p95 spans were 20.15%
and 13.40%, respectively. The affinity/thread hypothesis is insufficient as a
remedy under these conditions; the precise CPU, scheduling, or GPU-clock cause
remains unidentified. This is a composite policy test and cannot isolate those
components.

The complete observed process-median envelopes are below. All outcomes are
included, including failed gates; rows are descriptive and are **not accepted
stable timing points** unless all three process gates passed.

| Configuration | Original median range ms | Both gates passed | Pinned median range ms | Both gates passed |
| --- | ---: | ---: | ---: | ---: |
| baseline | 9.894–10.169 | 0/3 | 10.081–11.816 | 2/3 |
| samples-256 | 10.234–10.458 | 0/3 | 10.443–10.590 | 0/3 |
| samples-1024 | 10.224–10.388 | 2/3 | 10.406–11.998 | 1/3 |
| horizon-3 | 7.295–7.763 | 1/3 | 7.639–7.844 | 1/3 |
| horizon-7 | 12.356–12.553 | 2/3 | 12.520–14.725 | 2/3 |
| iterations-1 | 4.641–4.863 | 1/3 | 4.799–4.943 | 1/3 |
| iterations-6 | 17.676–18.029 | 2/3 | 17.943–18.218 | 3/3 |

![All host-policy process outcomes](../../tdmpc2-cheetah/captures/platform-study-2026-11/host-stability-bCryy8jo/host-policy.png)

The [per-process CSV](../../tdmpc2-cheetah/captures/platform-study-2026-11/host-stability-bCryy8jo/host-blocks.csv) and
[contrast CSV](../../tdmpc2-cheetah/captures/platform-study-2026-11/host-stability-bCryy8jo/host-contrasts.csv) support the
figure and envelopes. Iteration-one, baseline, and iteration-six process-median
ranges do not overlap even across the two policies, supporting the descriptive
ordering of added iteration cost. Their exact absolute timing curve remains
unvalidated. Fine differences among eager candidate configurations should not be
interpreted as hardware-efficiency improvements; graph replay and the independent
counter fixtures provide the stronger shape-efficiency evidence.

This single fixed-budget experiment is stopped, with every outcome retained and
thresholds unchanged. The analysis bounds observed variation and rules out treating
this host policy as a sufficient stability fix. It does not eliminate the original
unmet grid requirement or establish a root cause. No blocks from different policies
or allocations are stitched together to fabricate a passing curve.

| Scientific question | Present evidence status |
| --- | --- |
| Does TD-MPC2 execution organization affect decision latency? | Supported by exact graph replay, paired effects on both GPUs, native launch traces, and order sensitivity. |
| Does DINO repeat avoidable initial encoding? | Supported by equivalent feature reuse and unchanged predictor work; most cost remains. |
| Do shapes affect useful GPU execution? | Supported at the measured A40 dynamics fixtures and graph candidate endpoints; no universal saturation threshold. |
| Does additional dependent work cost latency? | Supported by horizon/iteration sweeps and native call chains. An independent serialization penalty at fixed arithmetic is not identified. |
| Is the full native H200 curve stationary under the original host policy? | Not established. Both policies retain measured-phase drift; the frozen host-control experiment did not yield a complete stable grid. |
| Is the entire planner compute- or bandwidth-bound? | Not established; kernel-level mixed limits and separate replay coverage do not identify one whole-decision roofline. |
| Are task quality, energy, or a universal architectural mismatch established? | Outside the collected evidence; no such claim is made. |

## 16. Final scientific disposition

Collection and analysis are closed under the stated stopping rules. The retained
original audit remains 25/26: artifact, parity, trace, intervention, counter, and
selected cross-platform evidence pass, while complete stable TD-MPC2 native scaling
does not. The separate prospective host-study validation passes integrity checks
for all 42 processes and records failure to obtain a complete stable grid. A
successful validator verifies the negative finding; it is not a successful stability
result.

The supported contributions are workload-specific evidence for TD-MPC2 submission
sensitivity, DINO repeated encoding, shape-dependent execution, and the cost of
added dependent work after validated implementation changes. Absolute native
TD-MPC2 timing stability, its exact variability cause, a pure serialization penalty,
a whole-planner roofline, task-quality generalization, energy efficiency, and
publication-level novelty are not established. These limits are part of the final
result, not deferred promises that the missing evidence already exists.
