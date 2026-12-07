# Reach-v3 measurement specification for comparison with DINO-WM / PushT

Prepared November 16, 2026 from the saved Reach audit and the `architecture-lifan3` PushT study implementation. This is a **measurement specification**, as requested. It does not change instrumentation, run experiments, or authorize GPU use.

## Objective

Extend Reach-v3 so that latency, stage costs, shapes, scaling, optimization effects, and selected hardware behavior can be compared using compatible definitions with the PushT study behind `characterization_graphs/`.

Adding metrics alone cannot make differently configured tasks a controlled comparison. Record and align the workload, hardware/software, timing endpoints, replay rules, and analysis definitions. Preserve the existing Reach baseline and raw data; collect supplementary comparison configurations under new run identities.

## 1. Existing evidence versus work still needed

| Area | Already available for Reach | Addition or correction needed |
|---|---|---|
| capture metadata | Checkpoint/config/input/source identities and hardware records | Explicit comparison manifest, fixture IDs and horizon/output semantics in every export; retain the frozen encoder identity separately |
| Clean latency | Three processes × ten calls; wall/CPU/CUDA span; first and warmup calls | Controlled fixed-RNG replay case, adaptive warmup, separate startup boundaries, separate memory/power passes, and more independent comparison blocks where needed |
| Stages | Exclusive synchronized intervals, paired overhead, native/staged checks | Shared reporting groups; preserve measurement-kind distinctions from PushT CUDA stream spans and profiler kernel time |
| Shapes/counts | Audit-verified counts, matrix/attention/reduction shapes, launch attributes | Layout and native-call-instance coverage across configurations, plus comparable per-decision work definitions |
| Timeline | Kernel/copy events, CPU API summary, correlation-based attribution | Consistent full-call timestamps, CPU launch/wait timeline, per-stage busy/gap and unmapped coverage exports |
| Memory | Allocated/reserved peaks, RSS, weights/buffers and sampled device memory | Separate clean memory pass; resident baseline, incremental peak, optional allocation-lifetime/workspace analysis |
| Hardware counters | Failed probe; no usable capture | Selected prediction and history-encoding captures, compatible calibration, actual coverage and missing-data status |
| Scaling | N150/N450 on one node/process; separate-node N300 baseline | Independently repeated comparison points and one controlled serial-depth axis; optional wider candidate screening |
| Optimization | Encoding/copy hypotheses and analytic bounds | One implemented, equivalence-checked intervention with paired timing, memory and energy |
| Quality | Historical N16/I2 development trials | Actual baseline/scaling/intervention reaching success and final-distance evaluation, separate from timing |
| Energy/cost | GPU joules, power traces, billing | Settled idle characterization, integration coverage/uncertainty and explicit node state; energy remains Reach-only unless PushT also collects it |

The new audit tables already recover many measurements. Do not recollect an available quantity solely because it was missing from an earlier graph.

## 2. Comparison configurations and controls

### A. Preserve the native Reach characterization reference

Keep N=300 candidates, E=30 elites, I=10 iterations, H=5 **future controls**, three initial history frames and strict FP32. This configuration performs 50 predictor calls per decision. Retain the original recorded results and label any new protocol as a new collection.

### B. Add a supplementary planner-work-aligned configuration

The PushT study baseline uses N64/E8/I3, three history frames, and H=5 **total chunks**, yielding three predictor calls per iteration and nine per decision.

For the current Reach rollout convention, **N64/E8/I3/H=3 future controls** should also yield nine predictor calls. Verify this from actual calls rather than assuming the formula. Record it as a supplementary comparison configuration, not the historical Reach baseline or an equal-quality controller.

| Setting | PushT study | Supplementary Reach comparison |
|---|---|---|
| Candidates / elites / iterations | 64 / 8 / 3 | 64 / 8 / 3 |
| Initial history / predictor context | 3 frames / 588 tokens | 3 frames / 588 tokens, verified |
| Horizon setting and semantics | 5 total chunks | 3 future controls |
| Expected predictor calls | 9 | 9, verify |
| Physical action width | 2 | 4 |
| Bundled action width | 10 | 4 |
| Task-specific checkpoint/goal | PushT | Reach-v3 |

This aligns selected workload dimensions, not every operation: action embeddings, fixtures, normalization, planner implementation, sampling device and action constraints still differ. Preserve native semantics rather than silently rewriting a planner to imitate the other task. If a planner implementation is changed, treat that as a separate intervention and validate it.

### C. Hardware and software controls

For a stronger task comparison, run the supplemental Reach workload on an A40 or H200 under a software/math configuration compatible with the PushT measurement, if supported. Alternatively, collect both tasks on the same available device with a shared compatible stack in a separately scoped study. Hardware availability and budget determine which is feasible; a second device is not mandatory for a valid partial study.

When devices or software differ, label results as **cross-platform observed costs**, not isolated task effects or GPU speedups. Do not assume the older PushT stack can load the Reach assets without checking compatibility.

Record at minimum: GPU SKU/UUID, host/node, driver, CUDA runtime, PyTorch/torchvision, attention backend, dtype/accumulation/math flags, CPU model/threads/affinity, clocks, temperature, power cap, competing processes and profiling/monitoring state. Match those controls within paired comparisons.

## 3. Timing boundaries that must be measured explicitly

Store separate boundary IDs rather than one ambiguous `end_to_end` label.

| Boundary | Start | End | Purpose |
|---|---|---|---|
| `native_sequence` | Real CPU history/goal arrays | Native normalized CPU sequence `[H,4]` | Preserve the original Reach endpoint |
| `physical_first_action` | Same real CPU arrays | Denormalized/unpacked first physical CPU action `[4]` | Closest endpoint to the PushT study; includes all required conversions |
| `closed_loop_cycle` | Defined observation/control-cycle start | Environment execution, observation/render/history update complete | Deployment overhead; separate from planner timing |
| `cold_setup` | Fresh process or explicitly defined setup start | Model/input ready on device | Loading, cache and initialization costs |

If action scaling is identity, record that explicitly and include selection/copy/delivery steps that actually occur. Do not add a synthetic denormalization charge. The CPU sequence transfer is already included in native Reach latency; do not count it a second time.

For each boundary record output device, normalized/physical status, shape, logical bytes, measured copy bytes/crossings and included/excluded operations. Prefer one end-to-end measurement of each boundary; any nested conversion interval overlaps its parent and is not independently additive.

## 4. P0: clean latency, replay and statistical protocol

### Required per-call metrics

| Field | Unit / definition |
|---|---|
| `wall_latency_ms` | Monotonic wall time, synchronized before/after the decision |
| `cuda_stream_span_ms` | CUDA event interval, collected separately or with overhead quantified; includes submission gaps, not just kernels |
| `cpu_process_ms` | Process CPU time; not equivalent to exclusive CPU compute or wall time |
| `call_index`, `block_id`, `process_id`, `case`, `boundary_id` | Identify the observation and measurement context |
| `rng_state_hash_before`, `rng_state_hash_after` | Reproducibility identifiers for CPU/CUDA Torch, NumPy/Python where used |
| `action_finite`, `action_hash`, `plan_hash` | Output validity and repeatability; capture bytes outside timing |
| `input_fixture_id`, `planner_state_id` | Link to immutable input and fresh/restored search state |
| `start_time`, `end_time` | Common clock metadata for telemetry/trace alignment |

### Replay cases

- **Fixed replay:** restore the same input, planner state and all relevant RNG states outside each timed call. This corresponds to PushT's study protocol.
- **Changing-seed fixed fixture:** retain the existing Reach behavior as a separate case. It samples different candidate populations, so do not pool it with fixed replay.
- **Restored warm start:** only if Reach actually implements it; create a fixed preceding-plan fixture and restore it per call. If unsupported, mark unsupported. Model/CUDA warmup is not planner warm start.
- **Multiple fixtures:** useful additional execution-cost sensitivity, separately identified; do not imply one fixed fixture represents all observations.

### Independent blocks and summaries

Use three fresh processes for each selected comparison configuration. Target 30 measured calls per process to align with PushT when budget permits; ten-call expensive screening blocks remain usable if clearly labeled. Match counts in the final comparison or report the mismatch. Do not interpret repeated fixed-replay calls as independent task-quality trials.

Report raw samples, per-block median, interpolated p95, sample count, block medians/range and descriptive standard deviation. Define the quantile method explicitly; averaging block p95s is not a pooled p95. Three blocks provide limited uncertainty information. Do not claim reliable p99 from these samples or treat all temporally correlated calls as independent replications.

### Adaptive warmup and drift

Adopt the PushT study's explicit gate for the comparison protocol: three consecutive five-call windows; `(max median - min median)/min median <= 2%`, and the corresponding p95 span <=5%, with a declared cap (PushT default 100 calls). Save every warmup call and all failures. Minimum warmup is 15 calls, not five.

Separately inspect measurement-phase drift using predefined consecutive windows and record the method, medians and span. Warmup passing does not certify later stationarity. Retain failed blocks and distinguish successful process exit from accepted timing. Do not rerun selectively until passing or mix passing siblings into a manufactured stable curve.

### Separate timing passes

Keep clean wall timing, CUDA-event timing if intrusive, allocator resets/peak tracking, detailed stages, profiling, counters and power sampling separate, or explicitly quantify unavoidable overlap. Preallocate timing objects outside measurement where appropriate. Record any remaining telemetry/monitoring overhead rather than calling the pass overhead-free.

Save model-load, dataset/fixture preparation, host-to-device setup, intervention setup/validation, first-call and warmup durations separately. A first call after model loading does not measure cold process startup.

## 5. P0: shared stage-level metrics

Use the following top-level groups on both tasks. Map fine leaf intervals to exactly one group; keep inclusive parents separate.

| Group | Required suboperations |
|---|---|
| Prepare inputs | CPU transforms/normalization; history/goal transfers |
| Encode goal | Visual and proprioception encoding |
| Initialize search | Mean/std, previous-plan handling, expansion/preparation |
| Sample candidates | RNG, its actual device, clamping if native, mean insertion and relevant transfers |
| Encode candidate histories | Visual/proprioception encoding, initial action embeddings and conditioning assembly |
| Predict candidate futures | Each predictor call, subsequent action encoding/replacement, window/output assembly |
| Score and refit | Goal loss, top-k/sort, gather, mean/std, clamps and synchronization/bookkeeping |
| Return action | Sequence return, first-action selection and conversions under the selected boundary |

For every interval retain call/iteration/predictor-step IDs; requested/executed counts; input/output shape, stride, dtype and device; inclusive/exclusive wall or stream durations; child IDs; and measurement method.

Required summaries: exclusive stage time, fraction of that **same instrumented pass**, calls per decision, distribution across decisions/blocks, unassigned/residual time, and paired instrumentation overhead relative to clean calls in the same process.

**Comparison constraint:** Reach's synchronized exclusive wall intervals and PushT's exclusive CUDA stream spans are not identical quantities. A valid cross-task stage percentage chart needs a common measurement basis—such as separately correlated kernel-time fractions on both—or harmonized instrumentation on both tasks. Preserve the original labels if that is unavailable.

Native/staged equivalence must check final physical actions, full plans, every iteration's costs, elite indices, mean/std, terminal features, RNG and actual call counts. Record tolerances and tested seeds/fixtures; use exact equality for an arithmetic-preserving change when justified. These checks establish implementation parity, not task success.

## 6. P0: shapes, repetition and timeline evidence

### Shapes and counts

Record actual native instances of:

- GEMM `(M,N,K,batch)` and matmul invocation counts; storage/accumulation dtype and dispatched kernels.
- Attention batch, heads, query/key tokens and head width; materialized versus fused implementation and mask behavior.
- Encoder input image batch/resolution, patches and special tokens. Distinguish 197 encoder attention tokens from 196 returned spatial features.
- Predictor history/context length, 588-token window where verified, per-step strides and concatenation/storage changes.
- Goal-reduction extents, candidate/action shapes, elite gathers/refits and RNG shapes.
- Goal/history/action encoder and predictor invocations per decision, requested versus executed iterations, early exits, fresh/warm state.

Export useful analytic matmul FLOPs separately from measured hardware instructions. Include FMA=2, operation exclusions, per-invocation versus per-decision scope and verified occurrence multipliers. Do not double-count operator aliases or nested matmul parents.

### Timeline and attribution

Capture a short representative **full native decision** separately from timing, plus one iteration and one expensive predictor-window zoom. Preserve CPU launches/synchronization, GPU streams/kernels/copies, NVTX stage/iteration/step ranges, correlation IDs and raw reports.

Export: kernel launch count and duration distribution; per-stage/family kernel-time sums; kernel busy union; all-device activity union; first/last event envelope; full-call wall time; unassigned/unmapped count and time; per-stage copy count, direction, payload and duration. CPU launch/API duration can overlap device work and must not be added to GPU time.

Measure gaps with an explicit envelope and overlap rule. A high busy fraction is not SM occupancy, and CPU synchronization duration does not prove a CPU compute bottleneck. Add CPU sampling only if a specific host-work ambiguity warrants it.

## 7. P0: memory and transfers

Collect in a separately identified pass:

| Metric | Definition |
|---|---|
| `weight_bytes`, `buffer_bytes` | Actual resident tensor storage for the loaded model |
| `baseline_allocated_bytes` | Live allocated GPU memory immediately before the measured call |
| `peak_allocated_bytes` | Allocator peak during the call |
| `incremental_peak_allocated_bytes` | Peak minus the pre-call baseline; not total deployment memory |
| `peak_reserved_bytes` | Allocator-reserved peak; not live activation size |
| `device_memory_used_bytes` | Device-reported use with sampling cadence and process scope |
| `cpu_rss_bytes` | Clean-process resident host memory; keep diagnostic retention separate |
| `copy_count/bytes/duration` | H2D, D2H, D2D by stage, with transfer/host-clock measurement definitions |
| `oom/status` | Capacity failures with configuration and preserved partial evidence |

Optional targeted allocation snapshots can separate large attention intermediates, retained features and workspace lifetimes. Do not infer that decomposition solely from peak minus model weights. Allocator bytes and device-copy payloads are not DRAM read/write traffic.

Keep baseline, cached and attention-change footprints separate. Preserve live fixture differences when comparing to the PushT profiler/study memory passes.

## 8. P1: hardware counters and calibration

This is the largest truly missing measurement family in Reach. Resolve the driver profiling-resource issue through the supported site workflow before collecting; do not assume DCGM was the proven cause. Start with one bounded permission/metric probe and record failure if unavailable.

Select native prediction and candidate-history-encoding instances from the saved per-stage rankings. The global top eight kernels cover only 84.59% of Reach history-encoding time, despite covering over 95% globally. Aim for representative selections covering at least 95% kernel time **within each major stage** when budget permits; report achieved coverage rather than assuming success.

| Counter quantity | Required interpretation |
|---|---|
| Kernel duration | Counter replay timing, separate from clean/native timing |
| DRAM read and write bytes | Actual compatible measured traffic, not allocator/copy-payload estimates |
| Scalar FP32 instruction work | FADD + FMUL + 2×FFMA thread instructions; no extra warp multiplier |
| Tensor work if active | Architecture/math-mode-specific accounting; unavailable fields stay null |
| Achieved occupancy / utilization | Measured runtime quantities, distinct from registers/grid metadata |
| L2/L1 traffic and hit rates | Optional targeted cache evidence with scope/units |
| Registers, shared/local memory, grid/block | Launch resources; not achieved occupancy or executed spill traffic |
| Stalls, spills, memory efficiency | Targeted diagnostics only where needed to explain a remaining gap |

Retain metric names, raw/base units, tool version, cache flushing/replay policy, clock control and native call instance. Include early/later predictor layouts if their stride changes could affect conclusions; report representativeness limits.

Calibrate strict-FP32 large GEMM and streaming buffers larger than cache on the **same device/node and compatible clock/math conditions**. Add representative smaller shapes if needed. Effective logical copy bandwidth is a calibration reference, not automatically a counter-validated DRAM ceiling.

Only plot a DRAM roofline when work, actual traffic and compatible ceilings exist. Report arithmetic intensity `sum(FLOPs)/sum(DRAM bytes)`, never an average of kernel intensities. Distinguish scalar-only/analytic partial work, kernel-busy rate and stage-elapsed rate. A bounded sample does not classify the whole planner.

## 9. P1/P2: controlled scaling and intervention metrics

### Scaling

For the supplementary N64/E8/I3 configuration, candidate levels 16/64/256 match the PushT study's nominal candidate levels if valid and affordable. Preserve any feasible native Reach N150/300/450 series separately. Keep the fixture, goal, checkpoint, device/software, context and other planner settings fixed within a sweep.

Add one serial-depth dimension first: I=1/3/6 at a fixed Reach future horizon. Alternatively vary future horizon, reporting actual predictor counts rather than equating its number to PushT's chunk horizon. Broader grids are optional; do not run a Cartesian product simply to fill figures.

At selected comparison points use independent process blocks. Export per-block latency and spread, per-stage time/counts, memory, and where collected energy/quality. Preserve the original single-process scaling as screening evidence.

Useful normalization fields:

- Decisions/s for the explicit boundary.
- Candidate future-step evaluations/s = `N × verified predictor calls per decision / decision seconds`, with semantics stated. This is an execution-work proxy, not useful task outcomes/s.
- Milliseconds per candidate-iteration, with predictor depth stated.
- Relative latency and memory versus each study's declared reference point.
- Partial analytic work/s where justified; never an automatic hardware-efficiency score.

### One validated intervention

Implement one source-grounded change, such as reusing action-independent history features within the same decision. Do not cache action-dependent embeddings or assume full history-group elimination is possible.

Before timing, check native/intervention parity across at least the five-seed protocol used by PushT, plus relevant planner states/fixtures. Preserve all RNG behavior and output semantics. If an attention/precision change alters numerical results, declare tolerances and quality criteria before evaluation; do not describe it as exact parity without evidence.

Collect three independent paired blocks, preferably 30 pairs each, alternating native-first/optimized-first order and restoring the same fixture before each call. Save raw paired latency, pair order, per-block effects, direction/order sensitivity, independent memory passes, and optional paired GPU energy. Report setup/validation cost separately. Keep ideal Amdahl bounds visibly hypothetical.

## 10. P1: actual task quality and deployability

Neither historical characterization establishes comparable task quality. Adding Reach success metrics improves Reach interpretation but does not create missing PushT task-quality evidence.

Evaluate the actual native, supplementary, scaling and intervention configurations on a separately defined held-out seed/goal set. Preserve a development/test distinction. Pair configurations on the same environment seeds/goals, with a declared action-generator protocol, maximum action budget and failure/timeout rules.

Required episode metrics:

- Environment version and exact success definition; Reach's distance threshold is 0.05 m in the historical evaluation.
- Success flag, final distance in meters, minimum distance, steps/actions to first success and episode length.
- Time to first success, planner time per action, complete control-cycle latency and timeout/deadline violations.
- Whether success must persist, termination rule and goal-generation/settling protocol.
- Requested/completed/missing episodes, timeout/censoring status, seed, goal and checkpoint/configuration IDs.
- Mean/distribution of final distance and success fraction with an appropriate interval; disclose small samples and paired design.
- Model objective, action/latent differences and rankings where useful as diagnostics; these do not replace physical task outcomes.

A missing timed-out episode remains missing/censored, not automatically a success or failure. The earlier 1/2 Reach result is separate development evidence. Do not combine goal-protocol variants into one success rate.

Define quality tolerances before claiming an optimization or lower precision is deployable. Pair latency/energy with quality and capacity, rather than declaring a faster low-budget controller preferable without task outcomes. Precision sensitivity is a separate experiment, not a requirement to change the strict-FP32 reference.

## 11. Energy, cost and platform scope

Retain Reach GPU energy as an additional measurement. It cannot form a Reach/PushT energy comparison until compatible PushT energy is collected.

Save telemetry timestamps/cadence, measured-window time-weighted watts, per-decision total GPU joules, integration method, coverage/missing samples and uncertainty, power limits/clocks/temperature, and model-resident idle before/after. Establish an explicit settling criterion before claiming a steady idle baseline. Keep total energy separate from baseline-subtracted estimates and include their baseline assumptions. Do not infer whole-system energy from GPU telemetry.

Record outer allocation elapsed time × GPU count, actual GPU resource use, site charge amount/unit/rate, phase failures and remaining budget only if actually known. Exclusive-node counter allocations can reserve more GPUs than the process uses; report both. Do not conflate billed allocation cost with marginal per-decision deployment cost.

## 12. Proposed machine-readable outputs

These are proposed additions to a future implementation, not files already collected.

| Output | Required contents |
|---|---|
| `comparison-manifest.json` | Task/checkpoint/encoder/input/source hashes; hardware/software; precision; planner/output/horizon definitions; measurement methods; original/supplementary status |
| `calls.jsonl` | Every first/warmup/measured/paired call with latency, IDs, seed/state, boundary and validity |
| `warmup-and-drift.json` | Full samples, window spans, predefined limits/caps and pass/failure reasons |
| `stage-summary.csv`, `stage-events.csv` | Group/leaf IDs, measurement kind, method, counts, exclusive/inclusive times and overhead |
| `native-shapes.csv`, `invocation-counts.csv` | Actual per-instance shapes/strides/dtypes and verified multiplicities |
| `timeline-summary.json`, `stage-to-launch.csv` | Kernel/copy/API linkage, busy unions, envelopes and unmapped coverage |
| `memory.csv`, `transfers.csv` | Resident/incremental/peak measures and stage/direction transfer evidence |
| `counter-fixture.json`, raw counter reports, `counter-summary.csv` | Native fixture identity, tool/cache/clock protocol, actual work/traffic, coverage and units |
| `paired-results.csv` | Native/intervention pair IDs/order, raw observations and validation linkage |
| `quality-episodes.jsonl` | Per-episode physical outcomes, pairing/seed/goal, timeouts and configuration |
| `energy-blocks.csv`, power trace, `budget.csv` | Integration, idle/settling, state, accounting and explicit gaps |
| `comparison-status.json` | Which comparisons are accepted, descriptive-only, unsupported or invalid, and why |

Every metric should carry `value`, `unit`, `method`, `scope`, `source`, `status` and missing reason, directly or through linked schema metadata. Missing/unsupported quantities remain null, never zero. At minimum every table row must identify task, device, config, block, case, boundary and measurement kind.

## 13. Acceptance checklist before plotting comparisons

- [ ] Original Reach results preserved; new collections have unique identities.
- [ ] Native baseline and supplementary workload are labeled separately.
- [ ] Same numeric horizon is not mistaken for the same rollout work; actual calls verified.
- [ ] Task/checkpoint/software/device/output differences visible beside each comparison.
- [ ] Fixed replay is distinguished from changing-seed calls and live task trials.
- [ ] Warmup, measurement drift, replay and source-consistency failures remain visible.
- [ ] Clean timing, stream spans, exclusive wall stages and kernel sums are not mixed.
- [ ] Primary latency summaries exclude profiler diagnostics and instrumented-process references.
- [ ] Memory/energy protocols and node differences are disclosed.
- [ ] Counter coverage is actual measured coverage, not only top-k timeline selection.
- [ ] Optimization figures show measured paired effects; ideal bounds remain hypothetical.
- [ ] Task-quality claims correspond to the exact configuration, endpoint and test protocol.
- [ ] No device winner, bottleneck, roofline or energy comparison is inferred from unavailable evidence.

## 14. Practical order of work

1. **Reuse saved evidence:** existing shapes, counts, traces, memory and hardware tables already support substantial analysis.
2. **Harmonize metadata and endpoints:** add the physical-first-action boundary and explicit comparison manifest.
3. **Collect a small supplementary fixed-replay comparison:** verify N64/E8/I3/H3 future-control semantics and adaptive warmup before expanding.
4. **Address the highest-value open mechanism:** bounded counters on prediction/history encoding, with compatible calibration; stop and retain failure if unavailable.
5. **Test one targeted intervention:** parity checks, paired timing and capacity; include energy if feasible.
6. **Evaluate physical quality:** matched episodes for configurations that could affect a recommendation.
7. **Add one serial-depth sweep** when it resolves a remaining decision; precision or another device is separately scoped follow-up.

Choose a GPU budget before collection. At the historical ~52-second native baseline, 90 clean calls alone cost roughly 78 minutes; the minimum 45 warmup calls across three processes add roughly 39 minutes, before first calls, loading, validation, profiling or counter replay. Therefore do not copy every protocol setting across all configurations without estimating cost. Screening and final evidence may use different declared sample counts; retain those distinctions.

## References available in this workspace

- [Reach audit copied from the Reach branch](source_reports/PLAN_AUDIT.md)
- [Existing Reach checklist](source_tables/plan-checklist.csv)
- [Existing Reach six-question audit](source_tables/plan-question-audit.csv)
- [Reach workflow summary](00_REACH_RESULTS_WORKFLOW.md)
- [PushT setup and protocol summary](../characterization_graphs/00_DINO_WM_PUSHT_ANALYSIS_SETUP.md)
- [Current PushT study protocol](../hwwm-characterization/docs/gpu-study-protocol.md)
- [Current PushT replay/instrumentation implementation](../hwwm-characterization/benchmarks/study.py)

The Reach root plan is not present on the currently checked-out PushT branch; its copied audit and evidence remain in this external folder. This specification does not assume any unrecorded counter, quality, optimization or cross-device result exists.
