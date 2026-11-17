# A40 · TD-MPC2 Reach-v2 measurement summary

**Decision energy, stage energy, stage shapes, decision latency, and stage latency are available—with distinct measurement boundaries.** This document consolidates the native baseline from October 18, 2026 and the isolated-stage energy / native shape follow-up from November 17, 2026.

## Coverage status and planned sweep

**The numbers below describe only N=512, I=6, H=3.** They do not establish energy, shapes or latency for the full parameter grid.

The requested next implementation must collect all **64 combinations** of:

- **Candidates N:** 128, 256, 512, 1024.
- **Iterations I:** 1, 3, 6, 12.
- **Horizon H:** 1, 3, 5, 10.

Each configuration requires native decision energy/latency, all seven stages' isolated energy and instrumented latency, and a fresh stage-shape census. The full sweep is **pending**. See the [implementation directions](profiling/STAGE_HARDWARE_CHARACTERIZATION.md#required-implementation-full-candidate--iteration--horizon-sweep) for parameterization, validation, coverage tracking, reporting and budget requirements.

## Workload

| Setting | Value |
| :--- | :--- |
| GPU / task | NVIDIA A40 / TD-MPC2 Reach-v2 |
| Execution | Eager, strict FP32; one environment; no training |
| Planning | 512 candidates (N), 6 iterations (I), horizon 3 (H) |
| Search | 24 policy proposals, 64 elites, all 5 Q networks evaluated |
| State / latent / action widths | 39 / 512 / 4 |
| Inputs | Saved real environment observations; simulator stepping excluded |

The two studies use matching checkpoint, replay-bank, planner, world-model, and layer-source hashes. They are separate allocations and measurement passes.

## 1. Whole-decision measurements

| Metric | A40 baseline | Meaning |
| :--- | ---: | :--- |
| Clean latency | **25.488 ms/decision** | CPU observation → GPU planning → CPU action |
| Total GPU energy | **3.738 J/decision** | Includes GPU idle power during execution |
| GPU energy above idle | **1.507 J/decision** | Subtracts model-resident idle baseline |

Latency is the mean of three independent 100-call block medians. Energy is averaged over three approximately 10.94-second blocks, each containing 433 decisions; the block estimates span **3.645–3.785 J/decision**. Energy is amortized over calls, not resolved for each individual decision. CPU/system energy is excluded.

Sources: [clean latency blocks](../experiments/tdmpc2/reachv2/2026-10-18-completion/latency_blocks.csv), [decision energy blocks](../experiments/tdmpc2/reachv2/2026-10-18-completion/energy.csv).

## 2. Stage latency

Each value accumulates that stage’s work across a full decision, including all search iterations and applicable horizon steps. Values average three independent 30-call instrumented passes.

| Stage | Time per decision (ms) |
| :--- | ---: |
| Observation CPU → GPU | 0.055 |
| Encode observation | 0.225 |
| Prepare proposals | 2.598 |
| Sample candidates | 0.629 |
| Rollout and scoring | 13.874 |
| Terminal value estimation | 9.469 |
| Update distribution | 2.208 |
| Select action | 0.177 |
| Action GPU → CPU | 0.044 |
| **Sum of recorded intervals** | **29.280** |

**These are instrumented CUDA-event intervals.** They include submission gaps and instrumentation overhead, and are distinct from GPU kernel-busy time. Their sum is not the clean **25.488 ms/decision**; do not use clean latency as the denominator for instrumented stage shares.

Sources: [stage summary](../experiments/tdmpc2/reachv2/2026-10-18-completion/stage_summary.csv), [individual stage blocks](../experiments/tdmpc2/reachv2/2026-10-18-completion/stage_blocks.csv), [instrumentation overhead](../experiments/tdmpc2/reachv2/2026-10-18-completion/instrumentation_overhead.csv).

## 3. Stage energy

**Measured in isolation.** A *bundle* replays all occurrences of one stage from one captured decision. Thus, sampling, rollout/scoring, terminal value, and distribution updates each have six invocations per bundle. An individual rollout/scoring invocation includes all three horizon steps. Preparation includes initialization, three proposal actors, and two proposal dynamics calls.

| Stage | Invocations / bundle | Total GPU J / bundle | Above-idle J / bundle | Total GPU J / invocation |
| :--- | ---: | ---: | ---: | ---: |
| Encode observation | 1 | 0.011606 | 0.000528 | 0.011606 |
| Prepare proposals | 1 | 0.189149 | 0.017837 | 0.189149 |
| Sample candidates | 6 | 0.030824 | 0.001877 | 0.005137 |
| Rollout and scoring | 6 | 1.564848 | 0.682318 | 0.260808 |
| Terminal value estimation | 6 | 1.264926 | 0.534676 | 0.210821 |
| Update distribution | 6 | 0.138669 | 0.010326 | 0.023111 |
| Select action | 1 | 0.011163 | 0.000620 | 0.011163 |

Each row averages three consecutive sustained blocks in one process. All **21 blocks** lasted **10.057–10.741 seconds** and passed independent reintegration from raw power samples. The polling interval was 100 ms. Above-idle values subtract the model-and-fixture-resident idle baseline measured before/after each group’s blocks. Block variation is available in the source table; it is not independent-process uncertainty.

**Do not sum these rows to reconstruct native decision energy.** Fixed inputs, cache reuse, dependencies, resident fixtures, and Python dispatch differ from native planning. Direct energy attribution to stages *inside* a native decision remains unresolved. Transfer-stage energy was not measured separately.

Sources: [energy summary, variation, and average power](../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/stage_energy_summary.csv), [all 21 energy blocks](../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/stage_energy.csv), [integration validation](../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/integration_validation.json).

## 4. Shapes and work per stage

Neural paths below list feature widths, with batch dimensions stated separately. For a layer `K → D` at batch `B`, the matrix operation is `[B,K] × [K,D] → [B,D]`. Planner tensor extents are interpreted from the validated operations/configuration; the linked native operator census records actual shapes, strides, dtypes, and counts.

| Stage | Neural / tensor shapes | Work per decision |
| :--- | :--- | :--- |
| Encode observation | `[1,39] → [1,256] → [1,512]` | 1 encoder |
| Prepare proposals | Actor: batch 24, `512 → 512 → 512 → 8`, producing `[24,4]` actions. Dynamics: batch 24, `516 → 512 → 512 → 512`. Proposal bank `[3,24,4]`; mean/std `[3,4]`. | 3 actor calls, 2 dynamics calls; initialization once |
| Sample candidates | Gaussian draws `[3,488,4]`; insert 24 proposals into action bank `[3,512,4]`. | 6 sampling passes |
| Rollout and scoring | Dynamics: batch 512, `516 → 512 → 512 → 512`. Reward: batch 512, `516 → 512 → 512 → 101`; decoded reward/return `[512,1]`. | 18 dynamics and 18 reward calls |
| Terminal value estimation | Actor: batch 512, `512 → 512 → 512 → 8`. Q ensemble: `[5,512,516] → [5,512,512] → [5,512,512] → [5,512,101]`; aggregate value `[512,1]`. | 6 terminal actor calls; 6 full five-network Q evaluations |
| Update distribution | Top-k over `[512]` selects 64; elite actions `[3,64,4]`, weights `[64,1]`; reduce elites to mean/std `[3,4]`. | 6 selection/refitting passes |
| Select action | Select from `[3,64,4]` elites → sequence `[3,4]` → first action `[4]`; save mean `[3,4]`. | 1 final selection |

Boundary transfers: **39 FP32 values / 156 bytes** CPU → GPU, and **4 FP32 values / 16 bytes** GPU → CPU. Each stage contains multiple operations and therefore multiple shapes.

Sources: [selected operator shapes and invocation counts](../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/stage_shapes_summary.csv), [full shape census with strides/dtypes](../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/stage_shapes.csv).

## 5. Validation and interpretation

- Native/staged equivalence passed, followed by **27 exact isolated-stage output and RNG/planner-state checks** on A40. Deliberately uninitialized proposal slots are excluded from comparison until sampling fills them.
- **12 CPU tests passed**, including TensorDict handling, rejection of a deliberately modified stage, and power-integration accounting.
- Successful job **24083156** completed in **7 minutes 16 seconds**. Including unsuccessful starts, this follow-up used **9 minutes 41 seconds** of one-GPU allocation time.
- These measurements characterize one checkpoint and replay workload. They do not establish task quality, cross-task generality, or an exact native stage-energy decomposition.

[Detailed follow-up report](../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/report.md) · [Validation records](../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/validation.json) · [Provenance manifest](../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/manifest.json) · [Allocation ledger](../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/budget.csv) · [Reproduction instructions](../profiling/tdmpc2/reachv2/README.md#a40-stage-energy-and-shape-follow-up)
