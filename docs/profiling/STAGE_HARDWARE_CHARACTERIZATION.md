# Stage-level hardware characterization: TD-MPC2 Reach-v2 and DINO-WM PushT

Reviewed 2026-10-18. This is a measurement specification and implementation audit, not a report of newly measured rooflines. No GPU jobs were submitted for this review.

The objective is to determine what limits each inference stage, how that limit changes with workload size, and which hardware resources would improve **observation-to-action latency, energy, and cost at acceptable task quality**. Capture shapes, arithmetic, actual memory traffic, and execution dependencies together. A label such as “encoder,” “matmul,” or “action selection” is insufficient to select hardware.

The highest-priority additions are:

1. Faithful, validated stage boundaries, particularly for DINO-WM's staged planner.
2. An operator/shape census and Nsight Systems timeline for each model on A100 and A40.
3. Selected Nsight Compute counters, calibrated compute/bandwidth ceilings, and explicit coverage for each stage.
4. Small sweeps that expose changes in parallelism, cache reuse, and bottlenecks; separate serial iteration count from candidate batch size.
5. Precision/quality checks and transfer-aware estimates before recommending TPUs or separate accelerators for individual stages.

## Current follow-up directions: A40 TD-MPC2 (2026-11-17)

This follow-up targets **A40 only, TD-MPC2 Reach-v2 on `tdmpc2-profiling-mjbove2`**. The broader multi-device/model sections below are historical planning context, not additional work requested for this follow-up. Preserve the existing precision/task-quality deferrals.

**Native in-call stage energy remains unresolved; only the isolated-stage baseline is complete. The N × I × H sweep below is pending.** A40 job `24083156` completed on 2026-11-17 with 27 exact stage output/RNG checks, a fresh native shape census, and 21 valid power blocks (three per group). See the [stage-energy report](../../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/report.md), [energy summary](../../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/stage_energy_summary.csv), and [measured shape summary](../../experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/stage_shapes_summary.csv). Energy is measured for fixed-input isolated stage bundles; it is not additive native decision energy.

The earlier completion study's [energy.csv](../../experiments/tdmpc2/reachv2/2026-10-18-completion/energy.csv) records three whole-decision power blocks: A40 averages **3.738 J/decision total GPU energy**, or **1.507 J/decision above model-resident idle**. These are amortized block measurements, not per-stage observations. Raw power captures live in `results/tdmpc2/reachv2/completion/a40/precision/strict_fp32/power/`; the recorded polling interval is 100 ms. Neither these traces nor stage time shares establish stage energy.

### Required implementation: full candidate × iteration × horizon sweep

The requested follow-up covers **all combinations of the finite values already defined in [the existing sweep runner](../../profiling/tdmpc2/reachv2/run_planner_sweep.py)**. The completed `N=512, I=6, H=3` run is one baseline cell, not completion of this sweep.

| Parameter | Required values | Meaning |
| --- | --- | --- |
| Candidate count `N` / `num_samples` | **128, 256, 512, 1024** | Candidate trajectories per iteration |
| Iterations `I` / `iterations` | **1, 3, 6, 12** | Executed planning iterations per decision |
| Horizon `H` / `horizon` | **1, 3, 5, 10** | Latent transition steps per candidate rollout |
| Fixed settings | A40; Reach-v2; one environment; eager strict FP32; 24 proposals; 64 elites; all five Q networks | Same checkpoint, replay bank and source/precision provenance |

**Coverage: 4 × 4 × 4 = 64 unique configurations.** Generate the Cartesian product explicitly, including a matched baseline control. The existing `core` preset covers 16 N/I pairs at H=3; its `horizon` preset adds three distinct baseline-N/I cells, for 19 unique configurations when combined. Merely running those two presets does **not** cover the requested 64-cell grid. The older experimental menu below and the portable template's preference against Cartesian sweeps are superseded for this A40 N/I/H request only; proposal, elite, precision and other-device sweeps are outside this follow-up.

#### Measurements required for every configuration

| Deliverable | Required collection / unit |
| --- | --- |
| Clean decision latency | Three independent 100-call blocks; CPU observation → CPU action; retain per-call times, block p50/p95 and aggregation method; ms/decision |
| Stage latency | Three independent 30-call passes; exclusive intervals for all seven stages plus transfer boundaries; sum occurrences per decision; retain instrumentation overhead; ms/stage/decision |
| Native decision energy | Three valid sustained blocks of native decisions, each at least 10 seconds; total and above-idle J/decision; idle baseline, duration, call count and raw power |
| Isolated stage energy | Three valid sustained blocks per stage, each at least 10 seconds; total/above-idle J/bundle and J/invocation, repetitions, variation and raw power; seven stages per configuration |
| Stage shapes | Fresh native operator census per configuration; input/output shapes, strides, dtypes, stage/leaf, iteration/step IDs and invocation counts; include boundary transfers |
| Correctness and provenance | Native/staged equivalence plus isolated-stage output and RNG/planner-state validation per configuration; resolved requested/executed N/I/H, checkpoint/input/source hashes, GPU identity and clocks |

Keep these as separate measurement passes. Do not infer missing energy/latency cells by multiplying baseline results by N, I, or H; do not reuse baseline shape records as if they were captures for another configuration. Existing measurements may satisfy individual cells only after verifying exact configuration, boundaries, provenance and repetition requirements; record their source run IDs. Otherwise collect them fresh. Native in-call stage-energy attribution remains unresolved and must stay null, even when isolated-stage energy is complete.

#### Implementation changes

1. **Parameterize the stage runner.** Add explicit candidate/iteration/horizon arguments to `run_stage_energy.py`, pass them into the resolved model configuration before construction, and replace the fixed `(512,6,3,24,64)` check with validation against requested settings. Require `N ≥ max(P,E)`, positive I/H, and the fixed study scope. Include N/I/H and a configuration ID in every output row, summary, path and manifest.
2. **Derive counts and shapes from the actual configuration.** Replace the hard-coded six occurrences and 27 validation cases in capture/reporting. Expect one encode, preparation and final selection; I sampling, rollout/scoring, tail and distribution-update invocations; H proposal actors, H−1 proposal dynamics; I×H candidate dynamics/rewards; and I terminal actor/full-Q calls. For the seven-group validation scheme, expect **3 + 4I** cases. Validate H=1 explicitly: proposal dynamics is inactive, not missing. Derive action bank `[H,N,4]`, random draws `[H,N−24,4]`, proposals `[H,24,4]`, elites `[H,64,4]`, and mean/std `[H,4]`; neural candidate batches use N and proposal batches use 24.
3. **Build a resumable 64-cell plan.** Add a dedicated N/I/H grid preset or orchestrator; the existing sweep runner cannot invoke the new isolated-stage runner through its current mode list. Record status per configuration and measurement mode, isolate attempts in fresh directories, resume only validated completed work, and retain failed/pending cells with reasons. Baseline collection remains a supported single-cell option. Do not overwrite existing baseline results.
4. **Validate before measuring each cell.** Warm every changed configuration, verify warmup adequacy, recapture representative stage inputs, and run native/staged plus isolated-stage equivalence. Allocate event capacity from the actual I/H values. Add CPU regression coverage for the grid's 64 unique combinations, variable occurrence counts, H=1, largest shapes, manifest/resume identity, and rejection of invalid settings; run GPU checks at each measured cell. Do not equate output agreement with task quality.
5. **Extend analysis and presentation.** Remove fixed-baseline labels and counts from `analyze_stage_energy.py`. Join data by task/GPU/N/I/H/precision/source identity and stage, never by stage alone. Export combined `decision_metrics.csv`, `stage_latency.csv`, `stage_energy.csv`, `stage_shapes_summary.csv`, and a `coverage.csv` matrix that lists all 64 configurations and each required metric's status. Preserve block-level tables, full shapes and raw telemetry. Produce tables and scaling slices that vary one axis while explicitly holding the other two fixed; keep native decision energy, isolated-stage energy, clean latency and instrumented latency clearly labeled.
6. **Budget and schedule the sweep.** Recheck remaining site allocation and existing aggregate limits; estimate separate native energy, isolated-stage energy, latency, shape and validation costs from measured pilots. The successful baseline job took 7m16s for stage energy/shapes: repeating that duration 64 times would already take about **7.75 GPU-hours**, before the additional decision-energy/latency work and slower large-I/H cells. This is a planning estimate, not a guaranteed runtime. Do not reuse a single 12-minute baseline allocation for the entire grid. Chunk work into bounded A40 allocations, keep a shared ledger and hard stop, and leave unexecuted cells `pending_budget` when limits are reached. Do not silently shrink the grid or claim completion from partial coverage.

**Completion criterion:** all 64 configurations have validated decision energy/latency, seven-stage latency and isolated energy, and configuration-specific shape evidence, with all missing/failed cells explicitly resolved or reported. The present baseline report remains labeled baseline-only until those measurements exist. No new GPU jobs are requested by this documentation edit.

Collection protocol (implemented for the isolated-stage follow-up; native attribution remains pending):

1. Establish a feasible energy measurement method for all seven groups below on one A40. Verify telemetry resolution and timestamp alignment before claiming native in-call attribution; increasing polling frequency alone does not demonstrate improved sensor resolution.
2. If native stages cannot be resolved, measure sustained repetitions of each stage using representative captured inputs, native shapes, precision and operation order. Validate outputs and RNG/planner-state handling against the native stage, warm the fixture, and record repetition counts. Label these results `isolated_component`: cache reuse, launch gaps and state evolution differ from native planning, so they are not an additive decomposition of whole-decision energy.
3. Collect at least three valid sustained blocks per fixture with model-resident idle baselines before/after. Retain raw timestamped power, integration boundaries, duration, sample gaps, total joules, above-idle joules, repetitions, average watts, variability, GPU identity/clocks and measurement limitations. Choose block duration from observed telemetry behavior. Report J/stage invocation; any invocation-count scaling to J/decision must be explicitly labeled an isolated-stage estimate.
4. Produce `stage_energy.csv` with stage/configuration, measurement kind, shapes, invocation count, energy units, method, uncertainty/variation and validity status. Keep unsupported native attribution null with a reason. Do not estimate stage energy by multiplying whole-device average power or decision energy by stage-time shares. Keep transfer groups separate.
5. Recheck the actual remaining allocation before GPU work, use fresh output paths, and retain the budget/phase caps below. Report missing measurements honestly if the method cannot resolve them.

Baseline shape reference: **N=512, I=6, H=3, P=24 proposals, E=64 elites, latent width 512, action width 4, five Q networks, strict FP32**. A stage contains multiple operations, so it does not have a single matrix shape. Neural widths below follow the saved shape census and model; planner tensor extents and repetition counts follow the validated stage implementation and baseline configuration.

| Reporting stage | Representative shapes | Repetitions per decision |
| --- | --- | --- |
| Encode observation | `[1,39] → [1,256] → [1,512]` | 1 encoder |
| Prepare proposals | Actor `[24,512] → [24,512] → [24,512] → [24,8]`, producing actions `[24,4]`; dynamics `[24,516] → [24,512] → [24,512] → [24,512]`; proposal bank `[3,24,4]`; initialized mean/std `[3,4]` | 3 actors, 2 dynamics; initialization once |
| Sample candidates | Gaussian draws `[3,488,4]`; insert 24 proposals into action bank `[3,512,4]` | 6 |
| Roll out and score | Latent/action concatenation `[512,516]`; dynamics `516→512→512→512`, reward `516→512→512→101`, both at batch 512; decoded reward/return `[512,1]` | 18 dynamics and 18 rewards |
| Estimate tail | Actor at batch 512: `512→512→512→8`, action `[512,4]`; Q ensemble logical input `[5,512,516]`, hidden `[5,512,512]`, logits `[5,512,101]`; aggregate value `[512,1]` | 6 terminal actors and 6 full five-network Q evaluations |
| Update distribution | Top-k over `[512]` selects 64; elite actions `[3,64,4]`, values/weights `[64,1]`; reduce elite dimension to mean/std `[3,4]` | 6 |
| Select action | Sample among 64 elites; select sequence `[3,4]`, return first action `[4]`; save mean `[3,4]` | 1 |

Boundary transfers are observation `[39]` (156 bytes) and action `[4]` (16 bytes). Weight multiplication for a layer `K→D` at batch `B` is `[B,K] × [K,D]`; Q weights carry an additional ensemble dimension. Logical dimensions do not specify physical strides or materialization.

Sources: [completion report](../../experiments/tdmpc2/reachv2/2026-10-18-completion/report.md), [stage implementation](../../profiling/tdmpc2/reachv2/profiling/stages.py), and raw `results/tdmpc2/reachv2/completion/a40/iterations/i6/shapes/operators.csv` (shapes/strides/dtypes). Existing stage latency is in [stage_summary.csv](../../experiments/tdmpc2/reachv2/2026-10-18-completion/stage_summary.csv); its instrumented intervals are distinct from clean decision latency.

## 1. What the existing implementations establish

| Property | TD-MPC2 Reach-v2 | DINO-WM PushT |
| --- | --- | --- |
| Code under review | External checkout `/u/mbove/CS598_HSA/tdmpc2`, including its untracked profiling implementation | This repository's `profiling/dino_wm/pusht/` and pinned DINO-WM submodule |
| Existing workload | Eager `agent.act`, `mw-reach-1.pt`, real saved observations | Released `CEMPlanner.plan`, epoch-2 checkpoint, deterministic synthetic image/proprioception arrays |
| Input | One 39-element state | One current image and one goal image, each 224×224 RGB, plus proprioception; one input history frame |
| Output boundary | CPU action, shape `[4]`; H2D and D2H included | Normalized CUDA action tensor `[1,5,10]`; no final D2H, action denormalization, or simulator execution |
| Baseline | `N=512, I=6, H=3, P=24, K=64`, 512 latent/MLP width, five Q networks | `N=300, I=30, H=5, K=30`, model history capacity 3 |
| Precision | Strict FP32, TF32 disabled | FP32 storage with `set_float32_matmul_precision("high")`; do not label this strict FP32 |
| Saved evidence | 16 configurations × clean/memory/stages; 100 calls per core configuration/mode; baseline power; smoke component diagnostics | Eight of nine CEM configurations; 30 measured calls each; power and memory; separate standalone model benchmarks |
| Missing evidence | No saved Nsight timelines or hardware counters in the reviewed study | No saved Nsight timelines or hardware counters in the frozen study; no validated staged-vs-native equivalence report |

`N` denotes candidate trajectories, `I` optimizer iterations, `H` planning horizon, `P` policy-prior trajectories, and `K` elites. Use `B_env` separately for independent observations/environments: both existing planners are measured at `B_env=1`. Candidate batching is not independent-request batching.

The TD-MPC2 baseline clean median is **24.995 ms**, and the stage pass reports **23.58% instrumentation overhead** against its matched clean reference. Increasing `N` from 128 to 1024 at `I=6` changes the clean median only from 24.462 to 25.332 ms. This motivates investigating launch overhead, occupancy, and cache reuse; it does not prove a bandwidth or compute bottleneck. Rollout/scoring and tail estimation account for 79.53% of the instrumented event-time sum. These are useful priorities for counter collection. [TD-MPC2 results and raw-source links](/u/mbove/CS598_HSA/tdmpc2/benchmark_results/tdmpc2_characterization/TD_MPC2_Benchmark_Results.md)

DINO's frozen results range from **2.930 s** at `100×5` to **51.512 s** at `300×30`; `600×10` takes 34.491 s and peaks at **35.75 GiB allocated**. The `600×30` cell is pending in that historical dataset. Near-100% sampled GPU utilization does not distinguish matrix throughput, memory traffic, or inefficient busy kernels. [Frozen result table](../../reports/dino_wm/pusht/a100/2026-10-17/results_table.json), [experiment scope](../../experiments/dino_wm/pusht/a100/2026-10-17/README.md)

Do not compare the absolute planner times as an algorithm ranking: the tasks, observations, horizon semantics, output boundaries, software versions, and planning budgets differ. Preserve each native baseline, then add explicitly matched hardware/precision experiments within each model. The TD-MPC2 characterization in this repository is for **cheetah**, not the requested external Reach study.

## 2. Stage boundaries and shape questions

Record both semantic stages and their constituent kernels. Use exclusive leaf ranges under parent decision/iteration/horizon-step ranges. Preserve the real execution order and report repetitions per decision. For matrix notation below, `A[M,K_gemm] × W[K_gemm,N_gemm]`; `K_gemm` is unrelated to the number of elites.

### TD-MPC2 Reach-v2

| Stage / existing leaf identifiers | Actual work and baseline repetitions | Shape information and hardware question |
| --- | --- | --- |
| Input transfer / `transfer_h2d` | One state upload and batch-dimension view | 39 FP32 elements; measure fixed transfer/synchronization cost, pinning, and CPU placement |
| State encoder / `encode` | Once: `39 → 256 → 512`, LayerNorm/Mish and SimNorm | Linear shapes `(M,K_gemm,N_gemm)=(1,39,256)` and `(1,256,512)`: GEMV-shaped work, even if dispatched as GEMM. Test latency/cache/launch limits; do not assume large-array efficiency |
| Proposal initialization / `planner_init` | Repeat initial latent; initialize actions/distribution; carry prior mean | Allocation, fills, copies, and persistent-state traffic; distinguish `t0=true` from warm-started calls |
| Proposal policy / `prior_policy` | `H=3` actor calls at batch `P=24` | MLP `512→512→512→8`, followed by RNG, exponentials, tanh, reductions, and policy-info construction. Split neural layers from postprocessing |
| Proposal dynamics / `prior_dynamics` | `H−1=2` calls at batch `P=24` | `516→512→512→512`; small GEMM batch, distinct from rollout batch |
| Candidate generation / `sample_actions` | `I=6` calls; Gaussian sampling, scale/shift, clamp | Action storage `[H,N,4]`; draws `[H,N−P,4]`. RNG throughput, elementwise traffic, launch count |
| Reward / `rollout_reward`, `reward_decode` | `I×H=18` calls each | MLP `516→512→512→101` at batch `N=512`; two-hot decoding includes reductions/nonlinearities. Keep decoding separate |
| Dynamics / `rollout_dynamics` | `I×H=18` calls | First linear `(512,516,512)`, then two `(512,512,512)`; LayerNorm/Mish/SimNorm remain separate kernel families |
| Return accumulation / `return_accumulate` | Initialization plus horizon updates | Discounted scalar-per-candidate values, elementwise operations; low work per launch |
| Terminal policy / `terminal_policy` | `I=6` actor calls at batch `N=512` | Same weights as proposal policy, different effective batch; do not merge the two regimes |
| Terminal value / `terminal_q` | `I=6` full five-member Q-ensemble evaluations | Each Q is `516→512→512→101`; vectorized ensemble may become batched GEMM. All five networks execute before two outputs are randomly selected and decoded/averaged |
| Elite selection / `elite_select` | `I=6`: sanitize values, `topk`, indexed gather | Select `K=64` of `N=512`; gather `[H,K,4]`. Measure comparisons, index traffic/coalescing, and kernel occupancy |
| Distribution update / `distribution_update` | `I=6`: exponential weights, weighted mean/variance, clamp | Reductions over elites; elementwise/transcendental throughput and fusion opportunity |
| Final selection / `action_select` | Once: Gumbel sampling, index select, prior-mean copy, clamp | Tiny selection over elites; exploration noise only if enabled. Measure its actual critical-path share before considering specialization |
| Output transfer / `transfer_d2h` | One CPU action | Four FP32 elements; transfer latency matters more than bulk bandwidth |

The termination network is inactive for this `episodic=false` workload. Training, backward passes, optimizer updates, and target-Q updates are outside the inference boundary. The configured training `batch_size=256` is not the planner's inference batch.

These dimensions and call counts follow the saved baseline metadata and [stage implementation](/u/mbove/CS598_HSA/tdmpc2/tdmpc2/profiling/stages.py), [world model](/u/mbove/CS598_HSA/tdmpc2/tdmpc2/common/world_model.py), and [layer definitions](/u/mbove/CS598_HSA/tdmpc2/tdmpc2/common/layers.py). Runtime shape capture must confirm the backend's actual transposes, strides, broadcasting, and ensemble lowering.

### DINO-WM PushT

| Stage / existing range | Actual work | Shape information and hardware question |
| --- | --- | --- |
| Preprocessing / `preprocess/current`, `preprocess/goal` | CPU image conversion, channel permutation, normalization/transforms, proprioception normalization | Input layout/dtype, copies, CPU cycles and bandwidth; preserve actual transfer order |
| Input transfer / `transfer/h2d` | Current and goal tensors to GPU | Transfer counts/bytes, pageable vs pinned memory, blocking behavior |
| Goal encoding / `goal_encode` | Visual and proprioception encoding once per planning call | Separate resize, patch embedding, attention, MLP, normalization, and small proprioception encoder; batch one is still many visual tokens |
| Distribution initialization / `cem/init` | Native planner creates CPU mean/std then transfers them | `[1,H,10]`; small allocations and transfers |
| Candidate expansion / `cem/expand_inputs` | Repeat current observation and encoded goal for `N` candidates, every iteration | Determine materialized bytes vs views/broadcasts; distinguish avoidable duplication from necessary model work |
| Sampling / `cem/sample_actions` | Native planner draws Gaussian noise on CPU, transfers it, scales by sigma, adds mean, inserts the mean as candidate zero | `[N,H,10]`; separate CPU RNG, H2D, and device elementwise operations |
| Current encoding / `wm/initial_encode` | Re-encode the repeated current image/proprioception and initial candidate action **every iteration** | Image batch `N`, not one; split shared observation encoding from action-dependent encoding and concatenation |
| Latent prediction / `wm/predict_step_*`, `wm/predict_final` | Transformer rollout; five predictor calls per CEM iteration for the measured one-frame input and `H=5` | Sequence lengths grow with context: 196, 392, 588, 588, 588 tokens under the reviewed configuration; keep these distinct |
| Action replacement/history / `wm/action_replace_concat_*`, `wm/final_concat_separate` | Small action encoder, embedding overwrite, growing `torch.cat`, views/slicing | Per-step bytes copied, strides and lifetime; identify full-history copies despite a bounded predictor window |
| Goal cost / `cem/objective` | Final-frame visual/proprioception MSE and reductions | One loss per candidate; bandwidth, reduction throughput, broadcast/read reuse |
| Ranking/gather / `cem/sort_topk` | Full `argsort(loss)[:K]`, then gather actions | Native code sorts all `N` values; distinguish this from TD-MPC2's `topk`; measure sorting and gathers separately |
| Host scalar / `cem/host_scalar_sync` | `.item()` on best loss once per iteration; bookkeeping | Host/device dependency, synchronization duration and induced idle gaps |
| Distribution update / `cem/update_distribution` | Mean and standard deviation of elite action sequences | `[K,H,10]`; parallel reductions with fixed shapes, not automatically an irregular control-flow workload |
| Return action | Native planner returns `mu` | No substantive final search kernel; staged code adds a clone. Add CPU-output conversion only as a separately identified deployment boundary |

The [world model](../../dino_wm/models/visual_world_model.py) resizes 224-pixel inputs to `(224//16)×14 = 196` pixels for ViT-S/14, producing **14×14 = 196 patch tokens**, not 256. Capture the backbone's internal class token separately. Visual width is 384; saved logs show ten proprioception and ten action embedding features, yielding predictor width **404** with feature concatenation. The tiny encoders are Conv1d with kernel size one (`4→10` and `10→10`). [Saved model construction log](../../results/raw/dino_wm/pusht/a100/2026-10-17/slurm/dino-pusht-grid-22953166_0.out)

The [predictor source](../../dino_wm/models/vit.py) explicitly materializes attention scores, masks, and softmax. Its checked-in configuration has six blocks, sixteen heads, head width 64, and MLP width 2048. Confirm those values against the loaded checkpoint before counter conversion: the external checkpoint/config paths were not readable by `mbove` during this review. For that configuration, projections include `(N×L,404,3072)` for QKV, `(N×L,1024,404)` for attention output, and `(N×L,404,2048)` / `(N×L,2048,404)` for the MLP. Attention has batch `N×16`, score matmuls `(L,64,L)`, and value matmuls `(L,L,64)`. Score/probability storage grows with `N×heads×L²`. Measure actual padding/tile utilization for width 404.

Do not assume the predictor uses FlashAttention or that the DINO backbone uses the same attention backend. Capture backend/library identity. The saved standalone logs report xFormers unavailable; record the actual dispatched kernels for each new run.

The image decoder is **not executed by this CEM planning objective**. It belongs in an optional reconstruction/visualization study, while its resident weights still contribute to capacity. The older standalone `native_full_encode_rollout_h5` uses three input frames and eight action slots, producing **six** predictor calls. Its latency cannot substitute for the five-call planner rollout.

### Correct DINO's measurement semantics before collecting stage evidence

Comparing [the staged harness](../../profiling/dino_wm/pusht/profile_dino_pusht_planner.py) with [released CEM](../../dino_wm/planning/cem.py) reveals these differences:

- Native random sampling uses CPU `torch.randn(...).to(device)`; staged sampling uses CUDA RNG. Seeds alone do not make these draws or their hardware costs equivalent.
- Native mean/std initialization is on CPU and then copied; the staged path initializes on GPU.
- Native `.item()` occurs before mean/std updates; the staged path places it after those updates, changing the synchronization boundary.
- Native current preprocessing/upload precedes goal preprocessing/upload; the staged path preprocesses both before uploading them.
- The staged path adds an output clone and applies whole-call `inference_mode`; native execution uses a different context arrangement.
- `run_stages` measures only one staged decision per configuration and creates event pairs inside ranges. Its per-range summary counts repeated occurrences within that decision, not independent decision repetitions; `--repeats` does not change this.

Prefer NVTX-only wrappers around the native operations, or a source-order copy with identical RNG placement and state. Before accepting attribution, restore CPU/CUDA/NumPy RNG and planner state; compare actions, candidate noise, losses, elite indices, mean/std, intermediate outputs, and operation/copy counts. Preallocate/materialize CUDA events outside timing, warm the staged path, and report instrumentation overhead against a paired native run. Keep semantic changes such as GPU RNG as separate optimization experiments.

## 3. Minimum measurement record for every stage

| Information to capture | Concrete fields / method | What it decides |
| --- | --- | --- |
| Workload identity | Model/task/checkpoint/input hashes; source revision plus local source hashes; all planner dimensions, history, `t0`, state policy, action chunking, input/output devices | Whether measurements represent the same workload |
| Operator/shape census | Op and kernel names, counts, input/output shapes, strides/layout, dtype and accumulation dtype; GEMM `M,N_gemm,K_gemm`, batch count; attention heads/length; reduction extent; sort/gather size | GEMV vs small/large GEMM, tile waste, batching, vector/reduction work |
| Arithmetic | Useful algorithmic FLOPs, executed arithmetic by scalar/tensor path, non-FP operations separately; counting recipe and coverage | Compute demand, padding/recomputation, eligible hardware pipelines |
| Traffic and reuse | DRAM reads/writes; L2 and L1/shared traffic with documented interfaces; cache hit rates; requested vs actual transactions; useful tensor bytes separately | Off-chip bandwidth vs cache bandwidth vs locality/transaction inefficiency |
| Capacity | Resident weights/buffers by stage, live activations/workspace, peak allocated/reserved and device/process memory, liveness across stage boundaries | SRAM/cache fit, VRAM requirement, fusion/reuse feasibility, OOM boundary |
| Latency | Clean whole-call wall time; exclusive stage elapsed interval; kernel-time sum and union; invocation count, per-instance and per-decision totals | Critical-path importance and achievable whole-model benefit |
| Host/runtime | CPU wall/process time, launch count, kernel duration distribution, CUDA API time, waits, H2D/D2H, idle gaps and overlap, allocation/copy counts | Dispatch/synchronization limits that a FLOP roofline misses |
| GPU execution | SM and tensor-pipe utilization, active/eligible warps, achieved/theoretical occupancy, block/grid size, registers, shared memory, spills, selected stall reasons | Underfilled device, resource-limited occupancy, dependencies, instruction/latency limits |
| Irregular operations | Index widths/distributions, gather coalescing, branch divergence, atomic contention if present, comparisons or elements/s | Evidence for irregular-memory or selection hardware; do not assume atomics/divergence exist |
| Precision and quality | Storage/math/accumulation dtype, TF32 and autocast flags, kernel arithmetic path; numerical errors, elite/action changes, closed-loop metrics | Whether fast arithmetic is usable without unacceptable planning degradation |
| Energy/cost | Whole-call/block GPU joules, above-idle estimate, sustained throughput, host energy if actually measured, Slurm billed units | Efficiency and allocation cost, separate from latency |
| Confidence/provenance | Raw samples, sample counts, independent run/block IDs, intervals, clock/power/temperature history, capture mode, missing-data status | Strength and reproducibility of the hardware recommendation |

Use a short PyTorch operator/shape trace or module hooks in a **separate diagnostic pass**. FLOP estimators have incomplete op/backend coverage; identify unsupported operations instead of silently assigning zero. Preserve parent-stage attribution for library/fused kernels, and label kernels spanning multiple stages rather than arbitrarily splitting them.

For small stages, events can include launch starvation and waiting; they do not measure pure GPU busy time. CPU process time during a CUDA wait can include spinning. Neither event time nor process time alone proves the cause. Use launch correlation and the timeline.

## 4. Rooflines and ridge points: definitions and safeguards

For hardware `h`, arithmetic path `p`, and memory level `l`, define:

```text
P[h,p]       = compute ceiling in FLOP/s
BW[h,l]      = bandwidth ceiling in byte/s
ridge[h,p,l] = P[h,p] / BW[h,l]                       [FLOP/byte]
AI[s,l]      = F[s] / Bytes[s,l]                     [FLOP/byte]
R[s]         = F[s] / time[s]                        [FLOP/s]
roof(AI)     = min(P[h,p], BW[h,l] * AI)
efficiency  = R[s] / roof(AI[s,l])
```

The **ridge point belongs to the hardware/precision/memory-level roof**. A workload has an arithmetic-intensity point and may cross a ridge as candidate batch, sequence length, reuse, or precision changes. Also report the observed batch/shape at which performance saturates or changes regime; this empirical crossover is not itself the hardware ridge point.

Maintain separate roofs for strict scalar FP32, TF32 tensor operations, and BF16/FP16 tensor operations with the relevant accumulation mode. Use dense ceilings unless structured sparse instructions and supported sparsity are demonstrated. Do not place strict FP32 work under a tensor-core headline ceiling or combine mixed arithmetic under one favorable peak.

For each A100/A40 allocation, measure sustained device-memory streaming bandwidth using arrays larger than cache and large dense GEMM throughput in each tested math mode. Add **shape-matched microbenchmarks** for GEMV, small GEMM, batched ensemble GEMM, attention shapes, reductions, sorting, gather and RNG. Large-GEMM peak is a hardware capability; shape-matched throughput is a practical ceiling for a particular workload. Document timing boundaries and access patterns. Calibrate L2/shared roofs only if the microbenchmark and counter interfaces are consistent.

Record exact SKU, compute capability, memory size/type, SM count, cache sizes, driver/runtime/library versions, clocks, power cap, ECC/MIG settings, CPU allocation/affinity and co-tenancy. Published peaks are reference overlays, labeled theoretical; empirical ceilings describe the allocated hardware. No numeric ridge is yet available from the saved runs. [NVIDIA matrix-performance guidance](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)

### FLOPs and bytes must describe the same work

- Count one multiply-add as two FLOPs. Dense matrix work is `2*M*N_gemm*K_gemm` per matrix product, multiplied by batch and occurrence count. Separate useful math from padded/executed math. Count attention projections and both attention matmuls; document excluded nonlinear/reduction work.
- An analytic GEMM traffic minimum, for same-size elements and an output written once, is `element_bytes*(M*K_gemm + K_gemm*N_gemm + M*N_gemm)`. Reads of prior output, bias, workspaces, caches, fusion and repeated transactions change real traffic. This is a model, not a DRAM counter.
- Use measured DRAM **read plus write bytes**, not parameter size, peak allocation, reserved memory, or NVML memory utilization. A small model can serve weights from L2, so weight size per invocation can greatly overstate DRAM traffic.
- Record scalar ADD/MUL/FMA counters separately from tensor arithmetic. Tensor-instruction-to-FLOP conversion requires verified architecture/instruction shape and lane/warp semantics. If unavailable, keep executed tensor FLOPs unknown and present an explicitly **analytic-FLOP/measured-byte** estimate instead.
- Integer selection, address arithmetic, copies, RNG, exponentials and synchronization can dominate while conventional FLOP counts are low. Report latency, bytes/s, elements/s, comparisons/s or samples/s as applicable; a low-FLOP point does not establish a DRAM bottleneck.
- Discover metrics with the installed `ncu --query-metrics` and sections with `ncu --list-sections`. Candidate metrics include `dram__bytes_read.sum`, `dram__bytes_write.sum`, and `gpu__time_duration.sum`; verify availability/units and conversion recipes on both devices. Save raw counters and section/version metadata.

### Kernel and stage aggregation

Compute each kernel point from its compatible arithmetic, traffic and time measurements. For serial kernels in an exclusive stage:

```text
F_stage       = sum(occurrences_k * F_k)
Bytes_stage   = sum(occurrences_k * Bytes_k)
AI_stage      = F_stage / Bytes_stage
R_busy        = F_stage / sum(occurrences_k * kernel_duration_k)
R_elapsed     = F_stage / exclusive_stage_elapsed_time
```

Do not average kernel intensities. Do not multiply counts once at the kernel level and again at the stage level. For overlap, retain kernel sums for work accounting but use the timeline union/critical path for elapsed performance. Distinguish complete stage data, covered subsets, and representative-instance estimates. If arithmetic paths differ, retain per-path points plus a descriptive mixed-stage work breakdown; no single mixed-stage peak should be implied.

Keep counter-pass points and application estimates separate. `R_busy` from Nsight Compute measures the counter/replay context. `R_elapsed` based on a separately observed timeline is an estimate that needs compatible inputs, shapes, caches, clocks and attribution. Never silently combine cold-cache counter bytes with warm-run times.

Target kernel groups covering **at least 95% of observed GPU kernel time within each major stage**, and additionally capture each distinct operator/shape family relevant to hardware choice, including low-time but traffic-heavy copies and serial synchronization. Report the actual coverage; 95% time coverage is not 95% FLOP or byte coverage. Sample early/steady/final iterations and growing/saturated rollout contexts before extrapolating representative occurrences.

The external TD-MPC2 importer already supports verified metric recipes, mappings, sourced roofs, and subset labels. Its default bounded capture is only `rollout_dynamics`, iteration 0, step 0; this is not a full-stage or full-model roofline. Its current NCU launcher requests kernel replay and `cache-control=all`. Add a separately labeled warm-cache/application-replay experiment where needed. NVIDIA documents that replay, cache flushing, clock control and serialization can change the observed workload. [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

## 5. Experiments that distinguish the hardware requirements

| Variable | First measurements | Interpretation |
| --- | --- | --- |
| Candidate parallelism | TD `N={128,512,1024}` at `I=6`; DINO `N={100,300}` at `I=5`; add 600 only after memory checks | Work per launch, reuse, occupancy, saturation, capacity |
| Serial optimization depth | TD `I={1,6,12}` at `N=512`; DINO `I={5,10}` at `N=100`, then one representative `300×30` | Iterations repeat dependent work; they generally increase call cost without increasing each kernel's parallelism |
| Rollout depth/context | TD `H={1,3,6}`; DINO `H={1,3,5}` with one observed frame; sample predictor context lengths 1, 2, 3 | Sequential depth, growing history copies, attention `L²` effects; keep planner horizon distinct from context capacity |
| Proposal/elite sizes | TD `P={0,24,64}`, `K={16,64,128}` with valid `P≤N`, `K≤N`; DINO `K={10,30,60}` with `K≤N` | Small actor batch vs rollout batch; sort/gather/reduction cost; changed search quality |
| Math mode | Native baseline; strict FP32; TF32 permitted; BF16 autocast with accumulation documented | Tensor-pipe eligibility vs accuracy, conversion overhead, changed bytes; validate actual dispatched math |
| External batching | `B_env={1,4,16}` only in a separate throughput study with supported implementation | Can GEMV-like encoder work become GEMM? Record batching delay and per-request latency, not just throughput |
| Execution strategy | Native eager first; then separately validated graph capture/compilation/fusion or native-op optimization | Distinguish software dispatch costs from a need for different hardware; current TD harness explicitly rejects compiled runs, so use a separate experiment path |
| Cache/reuse | In-context capture vs isolated stage; warm repeated inputs vs real replay bank | Weight residency, cache bandwidth, sensitivity to artificial repeated observations |

This is a prioritized menu, not a Cartesian product. Start with native baselines and candidate extremes, then investigate the stage whose classification remains uncertain. More iterations mostly replicate the same kernels; profiling every iteration with a full counter set wastes allocation.

Potential DINO optimization experiments should retain their own baseline and quality checks: cache the deterministic observation-only embedding across candidates/iterations; leave action-dependent embeddings per candidate; avoid materializing repeated goals where possible; use partial selection instead of full sorting if semantics permit; remove logging-only scalar synchronization; evaluate fused attention and bounded history buffers. Re-profile after each change because the dominant stage and arithmetic intensity can shift. These changes are proposed experiments, not changes made in this review.

## 6. Measurement protocol and acceptance criteria

1. **Freeze workload and provenance.** Use the saved Reach bank; add a saved real PushT observation/goal bank with history/action metadata. Retain synthetic DINO input results as synthetic baselines. Copy the exact harness/config/hash manifest into each run. Pin software per model across GPUs; do not attribute different PyTorch/CUDA backends to hardware.
2. **Validate instrumentation before timing.** Restore planner state and all RNG sources. Check native vs staged numerical results and operation counts. Native DINO sampling stays on CPU for the baseline. Preserve the full TD Q ensemble even though only two predictions contribute to the tail estimate.
3. **Collect clean timing separately.** Warm all distinct shapes/branches until times stabilize; save convergence data, startup and first-call times separately. Use 100+ timed calls for inexpensive TD runs. DINO's expensive calls can use a bounded 10–30-call pilot, with three independent blocks/process runs for selected comparisons. Report counts and uncertainty; 30 samples do not establish reliable p99 behavior.
4. **Trace short representative calls.** Nsight Systems with CUDA/NVTX/API/copy tracing; CPU sampling only if needed/available. Map CPU launch correlation to the most specific leaf range, including asynchronous kernels that execute after a CPU range closes. Reconcile counts and flag unmapped kernels. Record both call-level and stage-level gaps/overlap.
5. **Collect bounded counters.** Select unique kernels/shapes from the timeline; request a minimal roofline set first, then occupancy/stalls for unexplained kernels. Gate capture after warmup and restrict stage, iteration, step, and launch count. Check counter permission on one small capture before scheduling the study. If denied/unavailable, report that limitation and retain analytic shapes/timeline evidence without inventing rooflines.
6. **Run capacity and energy passes separately.** Reset allocator peaks at defined boundaries; capture resident and incremental memory. Integrate board power over repeated sustained blocks with model-resident idle baselines before/after, sample timestamps/gaps, and multiple repeats. A 100 ms polling interval cannot resolve TD's small stages. Sustained isolated-stage energy is an amortized experiment with different cache/launch behavior, not an additive decomposition of native planner energy.
7. **Validate quality for changed execution/precision/search.** Compare finite outputs, absolute/relative latent/reward/Q errors, loss/rank changes, elite overlap, actions and distribution parameters using matched inputs/noise. Follow with paired-seed Reach success/reward and PushT success/overlap evaluation, plus uncertainty. Predefine acceptable degradation before selecting a faster configuration; synthetic inputs alone cannot establish control quality.
8. **Repeat hardware comparisons in interleaved blocks.** Use matching states/configurations, CPU thread/affinity settings, and recorded clocks/power limits. Report run-to-run variation and use run/block-level uncertainty for correlated replay calls. Compare p50/p95 latency, energy and billed cost within each task at the same quality target.

Record task-specific action semantics: TD's saved environment metadata has action repeat 2; DINO's 10-dimensional action slot corresponds to bundled primitive actions in the configured pipeline. Record frameskip, number of slots actually executed before replanning, and simulator-step duration. Report decisions/s, planned candidate-steps/s and executed primitive-actions/s separately. Reciprocal planner latency alone is not closed-loop control frequency.

`set_float32_matmul_precision("high")` can permit reduced internal matmul precision while outputs remain FP32. Record the actual math path and convolution flags, not just tensor dtype or an “FP32” string. [PyTorch precision documentation](https://docs.pytorch.org/docs/main/generated/torch.set_float32_matmul_precision.html)

## 7. Turning measurements into a hardware recommendation

| Observed evidence | Hardware capability to prioritize | Required check |
| --- | --- | --- |
| Large dense GEMMs, high matrix-pipe utilization, good reuse, validated low precision | Tensor-core GPU or TPU/systolic array; adequate local memory | Shape/tile fit, supported ops, compiler lowering, padding, host dependencies and whole-stage speed |
| Batch-one GEMV/small GEMM, low device occupancy, cache-resident weights | Low-latency vector/SIMD execution, strong cache/on-chip SRAM, low dispatch cost; possibly CPU or compact accelerator | Benchmark the actual shapes including nonlinearities and boundary transfers |
| High DRAM traffic near calibrated bandwidth | Higher memory bandwidth, reduced precision, fusion, reuse/local storage | Distinguish useful bytes from duplicate loads/copies and cache misses |
| High L2 traffic with low DRAM traffic | Cache capacity/bandwidth and data locality | A higher-HBM-bandwidth device may not help; measure working-set changes |
| Reductions, sorts, gathers with low tensor work | Vector/reduction/selection throughput and efficient indexed memory | Establish meaningful critical-path share and persistence after reasonable software optimization |
| Short kernels separated by host gaps or `.item()` waits | Faster dispatch/runtime, fusion, graph execution, keeping dependencies on device | Demonstrate that the gap is host-caused rather than an unfinished GPU dependency |
| Long sequential rollout/optimizer dependency chain | Low per-step latency and local state retention | Parallelize candidates where possible; more compute units cannot remove algorithmic dependencies |
| Large attention intermediates or live history near memory capacity | More capacity, bandwidth, tiled/fused attention, memory scheduling | Verify quality and backend support; larger VRAM alone need not improve latency |

These are hypotheses to test, not hardware rankings from the current timing data. Matmul alone does not establish TPU suitability: dimensions, tiling/padding, arithmetic precision and non-matrix execution matter. [Google TPU performance guide](https://docs.cloud.google.com/tpu/docs/performance-guide)

For a heterogeneous partition, record every boundary tensor's size, dtype, lifetime and crossing frequency. Include host/accelerator copies, synchronization, format conversions, queueing and lost reuse. Compare:

```text
net latency saving = original stage time
                   - replacement stage time
                   - added transfers / conversions / synchronization

whole-call speedup ≤ 1 / ((1 - f) + f / stage_speedup)
```

Here `f` is the stage's non-overlapped critical-path fraction from an appropriate timeline; the bound assumes all other work is unchanged. A boundary crossed `I×H` times can erase a nominal kernel speedup. DINO's final return and TD's final selection may be too small to justify a separate device; measure before proposing custom hardware. Two NVIDIA GPUs can test sensitivity to hardware resources, but TPU/custom-accelerator performance remains a projection until ported and measured.

## 8. Slurm allocation and an initial capture budget

Read-only scheduler/account checks at approximately **2026-10-18 20:50 UTC** found:

| Item | Observed value |
| --- | --- |
| Charge account | `bikd-delta-gpu` |
| User/default QOS | `bikd-delta-gpu-mbove` |
| User suballocation | 10 deposited A100-equivalent allocation hours |
| `accounts` display | 8 balance hours (whole-hour display) |
| Exact QOS billing counter | `GrpTRESMins ... billing=600000(104233)` |
| Calculated remaining balance | `(600000−104233)/(1000×60) = 8.2628` allocation hours |
| Other association | `noalloc`; no additional funded allocation shown |
| Current user jobs | No pending/running jobs in the queried queue |
| QOS accounting flags | `NoDecay,UsageFactorSafe`; treat balance as a finite allocation, not a daily reset |

The factor 1000 is explicit in Delta's installed `/sw/user/scripts/accounts`. Blank limits in `sacctmgr` are not evidence of unlimited usable GPU hours: the user QOS contains the allocation limit.

| Partition | GPU billing weight | Approx. allocation hours per one-GPU wall hour* | Partition wall limit |
| --- | --- | --- | --- |
| `gpuA100x4` | 1000 | 1.0 | 48 h |
| `gpuA40x4` | 500 | 0.5 | 48 h |
| `gpuA100x4-interactive` | 2000 | 2.0 | 1 h |
| `gpuA40x4-interactive` | 1000 | 1.0 | 1 h |

\* For requests where GPU billing dominates. `PriorityFlags=MAX_TRES`; batch A100 weights are `CPU=62.5,Mem=16G,GRES/gpu=1000`, batch A40 weights are `CPU=31.25,Mem=8G,GRES/gpu=500`. CPU or host-memory requests can increase the charge. Confirm `AllocTRES` on actual jobs; recent `mbove` interactive A100 jobs with one GPU, four CPUs and 32G memory recorded `billing=2000`. Avoid assuming the old DINO scripts' 96G host-memory request costs only one A100 hour per wall hour. Delta charges reserved resources according to its accounting rules. [Delta job accounting](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/job_accounting.html)

With GPU-dominated requests, the current balance corresponds to about **8.26 batch A100 hours or 16.53 batch A40 hours**, shared across the same account, not separate balances. Queue time is not GPU execution time; allocation startup, environment setup, counter replay and idle time while the job holds resources do consume the budget. Partition maxima do not override allocation limits. The known datasets used A100-SXM4-40GB; record the actual allocated A100 variant and compare with Delta's 48 GB A40 nodes. [Delta architecture](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/architecture.html)

Recommended first tranche, after the instrumentation fixes and readable checkpoint/environment setup are ready:

| Phase | A100 GPU wall time cap | A40 GPU wall time cap | Estimated allocation hours* |
| --- | --- | --- | --- |
| Setup verification, counter-permission probe, bandwidth/GEMM calibration | 15 min | 15 min | 0.375 |
| Both models: baseline shape census, short clean pilot, Nsight Systems | 30 min | 30 min | 0.750 |
| Selected-stage minimal counters, native baseline plus important shape variants | 45 min | 45 min | 1.125 |
| Independent confirmation, targeted candidate/precision comparison, power blocks | 30 min | 30 min | 0.750 |
| **Total maximum for initial tranche** | **2 h** | **2 h** | **3.000** |

These are proposed caps, not measured runtime predictions or submitted jobs. With matching billing, retain approximately **5.26 allocation hours** for failed captures, expensive DINO configurations and quality validation. If CPU/memory billing exceeds the assumption, reduce wall-time caps to preserve the same billed budget. Prefer batch partitions, one GPU, four CPUs and 32G host memory initially; adjust only from observed requirements. Host memory is distinct from GPU VRAM.

Use one model process for multiple compatible short captures where practical to amortize loading; stop at each phase cap, preserve partial outputs and mark incomplete coverage. Run analysis after releasing the allocation. Do not launch the existing eight-hour DINO Nsight script unchanged: it uses another user's paths, requests 96G host memory, and traces several costly configurations. Do not resume the historically held `600×30` array cell as part of this plan; use new run IDs for new experiments.

Recheck before each tranche:

```bash
accounts
sacctmgr -nP show assoc where user=mbove format=Account,DefaultQOS,QOS
sacctmgr -nP show qos where name=bikd-delta-gpu-mbove format=Name,Flags,GrpTRESMins
scontrol show assoc_mgr qos=bikd-delta-gpu-mbove flags=qos
scontrol show partition gpuA100x4
scontrol show partition gpuA40x4
squeue -u mbove
```

After a job, record its actual allocation and elapsed time:

```bash
sacct -j JOB_ID -X -P -o JobID,Account,Partition,State,Elapsed,AllocTRES
```

Compute charged allocation hours as `elapsed_hours × allocated_billing/1000`, with scheduler/site rounding and final accounting taking precedence. There are no new GPU charges from this documentation review.

## 9. Required artifacts and completion standard

For each model/GPU/configuration, retain:

- `manifest.json`: source/config/checkpoint/input hashes, environment, CPU/GPU identity, precision and math flags, stage definitions, allocation/job/billing data, timestamps and measurement modes.
- `calls.jsonl` and `stages.csv`: raw clean calls and separate exclusive stage records, occurrence IDs, repetitions, wall/event/busy times, instrumentation overhead and validation results.
- `operators.csv`: semantic stage, layer, op/kernel, shapes/strides/dtypes, GEMM/attention/reduction dimensions, useful FLOPs, parameter/activation bytes and call counts.
- Raw `.nsys-rep`/SQLite and a launch-to-stage/kernel-family mapping with unmapped work and original-time coverage.
- Raw `.ncu-rep`/counter CSV, conversion recipes, section/tool versions, replay/cache/clock settings, failures, selected instances and representative weighting.
- `roofs.json` and calibration outputs: hardware/precision/memory-level ceilings, theoretical/empirical status, source, units and ridge values.
- `stage_hardware_summary.csv`: measured/estimated/unknown fields, covered work/bytes, stage points, bottleneck evidence, A100/A40 speedup and cost ratio, confidence and proposed hardware fit.
- Memory/energy/quality raw records and validity flags. Large binary traces can remain outside Git with durable paths and checksums, following the [results retention policy](../../results/README.md).

The report should contain a stage critical-path chart with overhead/gaps, a matrix-shape and operation-mix table, separate precision-specific hierarchical rooflines for each GPU, candidate/context scaling plots with empirical crossovers, a capacity/reuse table, and a latency–energy–cost comparison at a stated quality level. Plot stage points alongside their dominant constituent kernels so an aggregate does not hide different bottlenecks. Export shareable figures as PDF/PNG.

A stage is characterized when its boundary and behavior are validated, its important shapes and repetitions are known, its timeline explains its elapsed cost, its roofline/counter coverage is stated, and its hardware recommendation follows measured resource limits or is clearly marked as a hypothesis. Missing counters must remain unknown. A stage below the roof with low achieved bandwidth may be latency-, dispatch-, dependency- or occupancy-limited; “below the ridge” alone does not resolve that distinction.

## Reviewed source inventory

- Parent repository revision: `d9e41bf972ccd0ce2c29e0e9d269f7a4c9f769b8`.
- External TD-MPC2 base revision: `e9f59321933cbc8e11a002b842adc7d4ffae8ff1`; local config/environment edits and untracked profiling code are part of this study. Its saved metadata includes per-file hashes; a base commit alone is insufficient provenance.
- [TD-MPC2 profiling README](/u/mbove/CS598_HSA/tdmpc2/tdmpc2/profiling/README.md), [profiler launch/control](/u/mbove/CS598_HSA/tdmpc2/tdmpc2/profiling/profilers.py), [analysis/import/aggregation](/u/mbove/CS598_HSA/tdmpc2/tdmpc2/profiling/analysis.py).
- DINO-WM pinned revision: `0a9492fa12044b852ae9e001cc74604b79c8bb0c`; initialized locally for this source review.
- [DINO planner harness](../../profiling/dino_wm/pusht/profile_dino_pusht_planner.py), [standalone characterization](../../profiling/dino_wm/pusht/characterize_dino_wm.py), [existing end-to-end plan](DINO_WM_END_TO_END_PROFILING_PLAN.md).
- [DINO native planner](../../dino_wm/planning/cem.py), [objective](../../dino_wm/planning/objectives.py), [preprocessing](../../dino_wm/preprocessor.py), [predictor configuration](../../dino_wm/conf/predictor/vit.yaml).
- Read-only account evidence: `accounts`, user associations/QOS, `scontrol show assoc_mgr`, partition billing weights, scheduler `MAX_TRES` configuration, and recent `sacct` allocations, as summarized above.
