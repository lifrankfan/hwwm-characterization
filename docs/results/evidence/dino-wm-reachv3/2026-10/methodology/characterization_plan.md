# Portable four-task characterization template for AI agents

Scope: **TD-MPC2 Cheetah Run and Reach-v2; DINO-WM PushT and Reach-v3**. Deliver stage-level evidence for hardware selection, reproducible figures, and presentation commentary. This standalone template assumes no particular server, repository layout, checkpoint, existing results, GPU model or scheduler. Discover the available resources and fill the placeholders before execution.

**Budget: plan for at most 8 aggregate GPU allocation wall-hours, including a 2-hour reserve.** Also enforce the site's remaining allocation or monetary budget. The possible extension to 10 hours is optional, requires sufficient remaining resources, and must answer a specific unresolved question. Do not spend the budget on exhaustive grids, training, or full-application counter replay.

Resolve these inputs through repository and environment discovery; record missing inputs rather than inventing values:

| Placeholder | Resolve to |
| --- | --- |
| `<TDMPC2_ROOT>`, `<DINO_WM_ROOT>` | Source locations and exact revisions, including modifications |
| `<CHECKPOINT[task]>`, `<CONFIG[task]>`, `<INPUT_BANK[task]>` | Task-specific model, resolved configuration and real replay inputs |
| `<GPU_A>`, `<GPU_B>` | Available comparison devices and exact specifications; use one if only one is available |
| `<SCHEDULER>`, `<ACCOUNT>`, `<BILLING_RULES>` | Resource manager or direct execution, applicable account/budget and charging rules |
| `<ARTIFACT_ROOT>` | Writable, persistent output location selected for this deployment |

Discover existing harnesses and results in each source location. Reuse them only after checking their scope, capture metadata and equivalence to the intended workload. This template does not require any companion document or pre-existing profiling implementation.

## 1. Establish the four workloads before requesting GPUs

| Workload | Workload to establish | Agent's first action |
| --- | --- | --- |
| TD-MPC2 Cheetah Run | State-based Cheetah Run policy; verify exact environment identifier, model size and observation/action dimensions | Load its task checkpoint and exercise the full native planner. If an existing harness measures only components/rollout, extend it to include planning and save real observations |
| TD-MPC2 Reach-v2 | Reach-v2 policy; verify environment version, observation modality and dimensions | Locate or collect a replay bank, establish native planner behavior and validate stage instrumentation |
| DINO-WM PushT | Image/goal inputs plus any proprioception; verify action bundling and actual planner | Load its task checkpoint, collect real observation/goal inputs and validate instrumentation. Label any synthetic-input diagnostics separately |
| DINO-WM Reach-v3 | Task-specific environment adapter, checkpoint, goal definition and planner | Verify assets and a working inference path before profiling. If any prerequisite is missing, mark the task pending and continue available tasks |

Do not substitute a PushT checkpoint or Reach-v2 environment for missing Reach-v3 assets and label it task-matched. If intentional transfer/zero-shot evaluation is requested, identify it explicitly. Do not infer Reach-v3 image resolution, state/action dimensions, frameskip, or architecture from PushT. Verify whether its planner is **CEM or gradient-based**: action optimization may require backward passes even when no model training occurs.

Freeze a per-task manifest: code revision **and modified-source hashes**, checkpoint/input hashes, resolved config, observation/action shapes, camera/rendering/preprocessing, simulator version, precision flags, planner settings, seed, first-step/warm-start behavior, action repeat/chunking and output device. Prepare readable weights and working environments before GPU allocation; parameterize all source, asset and output locations.

Keep three boundaries separate:

- **Native planning:** available observation/goal → native selected action or action chunk; exclude simulator/rendering and file I/O.
- **Deployment boundary:** additionally include required D2H, action denormalization/unpacking and delivery to the environment. Record exact bytes and crossing count.
- **Closed-loop evaluation:** include simulator interaction to measure task quality; report separately from model/planner performance.

For every timing label, record input/output device, normalization, action shape and whether it returns a whole sequence, one chunk or one physical action. An `end_to_end` benchmark may already include the deployment conversions; do not add them again. A GPU normalized sequence and a CPU denormalized physical action are different endpoints even if both are called “action selection.”

Use unambiguous manifest fields: `num_environments`, `num_samples`, `iterations_requested`, `iterations_executed`, `horizon`, `horizon_semantics`, `num_pi_trajs`, `num_elites`, `history_frames`, `context_capacity`, `num_patches` and `frameskip`. In formulas below, `B_env` = environments, `N` = candidates, `I` = executed iterations, `H` = horizon, `P_pi` = policy proposals, `E` = elites, `M_hist` = initial history frames, and `P_patch` = patches/frame. Matrix dimensions use `M_gemm,N_gemm,K_gemm`. Some architecture descriptions use `K` for iterations and `P` for patches: translate their notation into explicit fields rather than reusing ambiguous symbols.

Start with `B_env=1`. Preserve each task's native settings, including first-step versus warm-started search; matched hardware comparisons use identical configurations and software. Reach-v2 versus Reach-v3, or state versus vision, is not an apples-to-apples algorithm comparison.

## 2. Stage map to collect

Use the following architecture-level execution names as **top-level reporting groups**. Instrument finer, exclusive measurement regions underneath them, with decision/iteration/rollout-step identifiers. Record invocation counts and shapes, not only stage totals. Functional categories such as “Action selection” organize components; they are not execution stages. The planner calls encoder/dynamics/objective components without absorbing them into one neural module.

### TD-MPC2: Cheetah Run and Reach-v2

| Top-level execution group | Exclusive measurement regions | Repetition / interpretation |
| --- | --- | --- |
| Encode observation | Encoder layers and normalization | Once per decision |
| Prepare proposals | Search initialization/warm start; proposal actor; proposal dynamics | Once per planning call; distinguish proposal batch `P_pi` from candidate batch `N` |
| Sample candidates | RNG, scaling, action clamping and candidate insertion | Once per search iteration |
| Roll out and score | Reward prediction; reward decoding; dynamics; return accumulation; termination if active | Interleaved over horizon steps; preserve native operation order |
| Estimate tail | Terminal actor; Q ensemble evaluation, selection/decoding and tail-score assembly | Once per search iteration; terminal actor action queries Q and is not executed |
| Update distribution | Elite selection/gather; exponential weights; weighted mean/std and clamps | Once per search iteration |
| Select action | Final elite sampling; first action selection; stored mean; exploration noise if active | Once per decision; distinct from the broader Action selection category |

Report observation preprocessing/H2D and action D2H/postprocessing as additional **boundary groups**, outside those seven groups. Preserve all Q networks actually evaluated, even when only a subset of outputs is aggregated. If actor-only mode is selected, report encoding and direct actor selection; mark search groups inactive rather than assigning them fabricated measurements.

### DINO-WM: PushT and Reach-v3 with CEM

| Top-level execution group | Exclusive measurement regions | Repetition / interpretation |
| --- | --- | --- |
| Prepare inputs | CPU preprocessing; history/goal input transfers | Once per CEM call; preserve actual transform/transfer order |
| Encode goal | Goal visual and proprioception encoding | Once per CEM call in the native uncached-between-calls path |
| Initialize search | Mean/std initialization, optional warm start and associated copies | Once per CEM call |
| Sample candidates | Candidate/goal expansion; RNG and its device transfers; scaling; mean-candidate insertion | Once per search iteration; do not introduce an action clamp absent from the implementation |
| Encode candidate histories | Current visual/proprioception encoding; initial action encoding; conditioning assembly | Batched over candidates; verify repeated versus cached work |
| Predict candidate futures | Each predictor call; subsequent action embedding/replacement; history concatenation and output assembly | Depends on action-chunk and initial-history semantics, as specified below |
| Score and refit | Goal objective; sort/top-k; elite gather; unweighted mean/std; diagnostic scalar synchronization/bookkeeping | Once per search iteration; preserve the synchronization point's position |
| Return action | Final mean sequence; physical-action selection, transfer and denormalization if within the chosen boundary | Once per CEM call; CEM returns its final mean, unlike TD's sampled final elite |

Split encoder/predictor regions further into attention projections/matmuls, softmax/masking, MLPs, normalization and copies when useful for hardware analysis. The latent goal-cost path does not require a learned reward, actor, critic, termination predictor or image decoder. Record any actually executed optional decoder separately; do not add decoding or training simply because those components appear in an architecture catalog.

**Conditional gradient-planner variant:** keep applicable input, encoding, prediction, scoring and return groups. Replace CEM sampling/refitting with explicit action initialization, backward-to-actions, gradient clearing and action-update/noise regions. Record saved activations, backward FLOPs and gradient memory; verify parameter-gradient behavior. Do not apply global `inference_mode` that disables action gradients. Identify this variant in every result instead of comparing its update stages as though they were CEM.

### Execution stages versus standalone benchmarks

Maintain separate `measurement_kind` values for `in_call_stage`, `isolated_component`, `composite_benchmark` and `whole_call`. Standalone fixtures diagnose shapes and kernels; they are not an additive breakdown of a recorded decision:

- TD `trajectory_scoring` can contain **Roll out and score + Estimate tail**; `terminal_value` can exclude the terminal actor, whereas **Estimate tail** includes it. A `policy_prior` microbenchmark may use candidate batch `N` rather than proposal batch `P_pi`.
- DINO `candidate_rollout` can contain **Encode candidate histories + Predict candidate futures**. An `encode_actions` benchmark may encode an entire action tensor in one call, unlike native chunk-by-chunk encoding. An output-conversion microbenchmark may use a prepared sequence rather than run fresh CEM selection.
- `planning` and `end_to_end` can contain all of these regions. Do not sum overlapping benchmarks, parent/child intervals or memory peaks. A benchmark trace label does not establish complete internal stage instrumentation; verify the actual source and launch mapping.

Distinctions to verify in the trace; derive numeric dimensions from the loaded model:

- **TD Cheetah and Reach:** a state-encoder linear consuming `[1,d_in]` is GEMV-shaped despite a GEMM API. Record hidden/latent widths, action width, task embeddings, actor outputs and Q-ensemble size. Identify how task-dependent input/output widths change matrix shapes.
- **TD planning:** in a fixed-horizon planner with proposals enabled, expect proposal actor/dynamics counts near `H`/`H−1`, rollout reward/dynamics `I×H`, and terminal actor/Q `I`; verify actual counts and exceptions. Preserve requested versus executed iterations. Do not use training batch size as inference batch size.
- **DINO PushT and Reach-v3:** record input and post-resize image sizes, patch size/count, special tokens, embedding widths and context length at every predictor step. Determine whether current/goal encoding is reused or repeated across candidates/iterations; inspect action-dependent embeddings separately. Confirm whether attention scores are materialized or computed with a fused backend.
- **Cross-task differences:** independently derive action chunking and predictor call counts. If identical shapes still produce different times, inspect goal/camera/history settings, memory layout, backend selection and host work before attributing the difference to the task. Standalone component fixtures need not match native planner contexts.

For the DINO rollout convention where `H` is the **total supplied action chunks**, the first `M_hist` chunks accompany observed history. For `H≥M_hist`, the remaining `H−M_hist` chunks drive predictions, followed by one final prediction: **`predictor_calls_per_rollout = H−M_hist+1`**, and total calls are `I×(H−M_hist+1)` for fixed-iteration CEM. Thus `H=5,M_hist=3` gives three calls; `H=5,M_hist=1` gives five. If a harness instead defines horizon as *additional future chunks*, record that convention and the actual supplied action length before applying a formula. Reject unsupported horizon/history combinations.

Initial history length and context capacity are distinct. At predictor call `j` (zero-based), context frames are typically `min(M_hist+j, context_capacity)`; token count follows the actual patch/conditioning layout. Full initial context yields constant-length windows; shorter history can produce growing windows. Count actual launches to verify these expectations. For horizon sweeps, hold observation/goal fixtures fixed where feasible; if goal selection depends on horizon, record the changed input as a confounder.

**Validate native/staged equivalence before accepting stage attribution.** Check RNG device, initialization, transfer/synchronization order, output copies, gradient mode and actual repetition count. Restore all RNG/planner state; compare actions, losses, elite indices/distributions and intermediate outputs. Preallocate timing events and quantify overhead against native calls. Treat any changed implementation as a separate experiment until equivalence is established.

## 3. Data to collect for each task, GPU and configuration

| Priority | Collect | Minimum useful output |
| --- | --- | --- |
| P0 | capture metadata, correctness, native boundary and task quality baseline | Manifest; exact shapes/settings; equivalence results; quality status, including pending |
| P0 | Clean latency/startup and independent repetitions | Raw call wall times; warmup convergence; p50/p95; sample count and run/block uncertainty; separate first-call/setup cost |
| P0 | Short execution timeline and operator/shape census | CPU launches/waits, device kernels/copies, stage-range attribution, launch count/duration distribution, busy/idle overlap, unmapped work; operator shapes/strides/dtypes |
| P0 | Capacity and hardware state | Resident weights/buffers, peak allocated/reserved and device memory, live activations/workspace; GPU SKU, clocks/power cap, CPU threads/affinity, software versions |
| P1 | Calibrated roofs and bounded hardware-counter captures | Compute throughput by math mode; sustained DRAM bandwidth; selected kernel FLOPs, DRAM read/write bytes, duration and mapping/coverage |
| P1 | Diagnostics for unexplained expensive stages | L2/L1 traffic/cache hits, tensor/SM utilization, occupancy, grid size, registers/spills, selected stalls; gather coalescing/divergence only where relevant |
| P1 | Energy, billed cost and precision/quality sensitivity | Repeated block GPU joules/decision, model-resident idle baseline, applicable resource charges; latent/action/rank differences and paired-seed task metrics |
| P2 | Targeted shape/optimization experiments | One-variable sweeps or validated reuse/fusion/compile experiments chosen from observed bottlenecks |

Record GEMM `(M_gemm,N_gemm,K_gemm,batch)`, attention `(batch,heads,tokens,head_width)`, reduction extents and sort/gather sizes. Separate scalar/tensor math and storage/accumulation dtype. Record actual math flags and dispatched kernels: FP32 storage does not establish strict FP32 computation.

On NVIDIA hardware, use Nsight Systems with NVTX for timelines and Nsight Compute for counters. Otherwise use supported vendor/framework equivalents. Discover tool versions, counter availability, permissions and metric definitions before capture. Missing tools/counters remain explicit limitations; do not assume NVIDIA metric names or arithmetic units apply to other devices.

Keep clean timing, stage instrumentation, shape tracing, counter replay, memory and power passes separate. Warm distinct shapes before timing. Target 100 clean TD calls and 10–30 expensive DINO calls where budget permits; repeat selected comparisons in three independent blocks/processes. A three-call smoke test is not a tail-latency study; do not claim reliable p99 from small samples. Existing results can save reruns only when capture metadata and boundary match.

## 4. Roofline and bottleneck analysis rules

For each GPU, precision and memory level:

```text
ridge = compute_ceiling_FLOP/s / bandwidth_ceiling_byte/s
AI    = FLOPs / transferred_bytes
rate  = FLOPs / elapsed_seconds
roof  = min(compute_ceiling, AI * bandwidth_ceiling)
```

Calibrate large dense GEMM and a streaming buffer larger than cache on each available device; add representative small-GEMM/GEMV microbenchmarks. Keep theoretical and empirical roofs distinct. The ridge is a **hardware/math-mode/memory-level property**; the workload moves relative to it. An observed batch-size crossover is a separate measurement.

- Use actual DRAM read+write traffic for a DRAM roof. Parameter/allocator bytes are not traffic. Add cache roofs only with compatible traffic/ceiling definitions.
- Count FMA as two operations; verify tensor instruction accounting. Separate useful analytic work, executed/padded work and unsupported operations. If tensor FLOPs are unavailable, label analytic estimates explicitly.
- Aggregate stage intensity as `sum(FLOPs)/sum(bytes)`, with verified occurrence counts. Never average intensities. Keep mixed-precision/arithmetic paths distinct.
- Show kernel-busy throughput separately from stage-elapsed throughput including gaps. Do not mix cold-cache counter bytes with warm-run time without qualifying the estimate. Record replay/cache/clock policy; counter-pass time is not clean latency.
- Target ≥95% of kernel time **within major stages**, plus representative copies/reductions/selection kernels. Under the budget, publish achieved coverage and missing families rather than chasing completeness with expensive replay. Time coverage is not FLOP/byte coverage.
- Low AI alone does not prove bandwidth saturation. Require achieved bandwidth and timeline evidence; kernels can instead be launch-, occupancy-, dependency- or latency-limited. Sorts, RNG and copies need elements/s, samples/s or bytes/s alongside conventional FLOPs.

After collecting data, answer these questions in order:

1. **What dominates the critical path?** Separate neural work, selection/reductions, transfers and host gaps. Account for instrumentation overhead and overlap.
2. **Which shapes explain it?** Locate GEMV, underfilled GEMM, large GEMM, attention score traffic, growing concatenations and repeated encoding.
3. **Which resource is limiting?** Compare measured bandwidth/compute with calibrated ceilings, then use cache/occupancy/stall evidence to explain remaining gaps.
4. **Does the conclusion change with task, GPU or batch?** Compare matched task/configuration pairs; distinguish changed shapes from changed hardware. More iterations add serial work; more candidates can increase useful parallelism.
5. **What is the cheapest useful improvement?** Test software reuse/fusion/dispatch changes before inferring a need for specialized hardware. Predict whole-call benefit from the stage's critical-path share.
6. **Is the improvement deployable?** Check quality, memory capacity, energy, billing and transfer overhead. For heterogeneous execution, saving must exceed replacement-stage time plus all additional copies/conversions/synchronizations, including repeated crossings per iteration/step.

Hardware conclusions must follow evidence: large well-utilized matrix operations suggest matrix accelerators; small cached GEMV suggests low-latency vector/cache resources; saturated traffic suggests bandwidth/local reuse; launch gaps suggest runtime changes. TPU/custom-hardware performance remains a hypothesis until its actual shapes, compiler behavior and transfer costs are measured.

## 5. Execute within the 8–10-hour limit

Count **aggregate allocated GPU wall-hours**, not wall-clock time of parallel jobs. One GPU for 30 minutes costs 0.5 physical GPU-hours even if mostly idle. Track site-specific charges separately: scheduler allocation units, GPU-hours and monetary cost may differ. Do not assume equal device rates, discounted partitions, independent device balances or that CPU/host-memory requests are free.

Before starting, query the site's supported accounting interface and record `<BILLING_RULES>`, remaining balance and job limits. On Slurm, association/QOS/partition queries and `sacct` may provide this information; other schedulers or cloud providers require their own tools. On a directly managed server, record device count and allocated elapsed time in the ledger. Reconcile actual usage after every phase, enforce both resource and billing limits, and size CPU/RAM requests from measured requirements. Prepare all site-specific launch options outside this template.

| Phase, including setup/export time while allocated | `<GPU_A>` wall cap | `<GPU_B>` wall cap | Total GPU-hours |
| --- | --- | --- | --- |
| Counter-permission probe and hardware calibration, once per device | 15 min | 15 min | 0.5 |
| Four tasks: clean pilot, shapes and short timeline; 15 min/task/device | 60 min | 60 min | 2.0 |
| Four tasks: selected-stage counters; 15 min/task/device | 60 min | 60 min | 2.0 |
| Targeted scaling/precision and independent confirmation, across tasks | 30 min | 30 min | 1.0 |
| Power blocks and limited paired quality pilot, across tasks | 15 min | 15 min | 0.5 |
| **Planned work** | **3 h** | **3 h** | **6.0** |
| **Reserve:** failed captures, missing critical coverage, quality confirmation | Allocate as needed | Allocate as needed | **2.0 maximum** |
| **Initial hard cap** | | | **8.0** |

This schedule assumes two single-GPU comparison targets. For one available target, omit the second column and report hardware comparisons as unmeasured. If devices have different costs or speed, rebalance time toward the most informative captures while preserving the total cap and billing budget. Estimate charges using the site's actual charging function; do not infer them from this wall-time table. These are resource caps, not promises that every capture or quality evaluation will finish. At phase timeout, save partial results and explicit missing-data status. If counters are unavailable, do not repeatedly retry; deliver shapes/timeline/analytic evidence with the limitation.

Budget-saving choices:

- Prepare adapters, inputs, dependencies, scripts and analysis on CPU first. Do not hold a GPU while locating a checkpoint. Missing assets for any task do not justify training or idle allocations; mark the task pending and preserve its budget.
- Probe one kernel before any counter suite. Profile selected stage/iteration/step/shape instances with small metric sets; never request a full multi-iteration DINO capture with all counters.
- Start expensive DINO diagnosis with fewer valid candidates/iterations. Include a few calls at that task's resolved native baseline to confirm important kernel/shape families before extrapolating. Label reduced-budget configurations clearly.
- For both TD and DINO CEM, choose a small candidate sweep around the native value: for example `N≈{N0/2,N0,2N0}`, subject to memory and `N≥E,P_pi` where applicable. Keep other settings fixed. Choose **one** follow-up dimension—iterations, horizon/context, elites, or precision—from the first trace. Do not run a Cartesian product. Gradient planners need optimizer-iteration/horizon sweeps instead of fictitious CEM candidate sweeps.
- Reuse calibration within matching device/clock conditions and amortize model loading. Release the GPU before plotting/report generation. Leave high-cost parameter extremes outside the initial tranche unless they resolve an important capacity or scaling question.
- Treat the 30-minute quality phase as a pilot. If insufficient, report quality as unverified and use reserve only for the comparison that affects a hardware recommendation. Do not claim equal task quality from action/latent agreement alone.
- Hours 8–10 are an optional extension only after reviewing the ledger, actual remaining billing balance and unresolved evidence. State the specific experiment and expected information before spending them; otherwise stop with a useful partial characterization.

## 6. Presentation figures and commentary

Use the top-level execution group names in section 2 for presentation bars, with finer measurement regions shown in drill-down panels or backup slides. Use consistent stage colors and units; make task/GPU/precision/configuration and timing boundary explicit. Keep cross-task results in separate panels. Save every figure's source CSV/JSON and plotting script; export PDF/PNG. Titles should express findings only after measurement. The commentary below is a **template to fill from data**, not a predetermined conclusion.

| Figure | Plot specification and what to inspect | Commentary template / caveat |
| --- | --- | --- |
| 1. Workload and boundary overview | Four-row table or pipeline diagram: input modality/dimensions, planner, horizon, candidate/context sizes, output boundary and collected/pending status | “These workloads exercise different shapes and planning semantics. Hardware comparisons are matched within each row.” Explicitly identify any unmeasured workload |
| 2. Where time goes | Exclusive mean stage bars per task/GPU plus separate clean p50/p95 call-latency points and instrumentation overhead; show transfers/host gaps where attribution permits | “Stage X accounts for Y% of the measured critical path, so it is the first optimization target.” Do not divide intrusive event sums by clean latency or sum overlapping CPU/GPU intervals |
| 3. Shapes behind the stages | Operation-time mix plus compact GEMM/attention shape table; highlight encoder `M_gemm=1`, proposal `P_pi`, rollout `N` and context growth | “The same linear layer operates at proposal and candidate batches, producing different hardware utilization.” Operation count is not time share; batch-one vision still has many tokens |
| 4. Why the GPU waits | Representative execution timeline: CPU launch/sync, GPU kernels and copies; zoom into one expensive stage and one planning iteration | “The gap follows dependency X; Y% is kernel-busy.” A gap or high CPU time alone does not prove a CPU compute bottleneck |
| 5. Stage and kernel rooflines | Log–log FLOP/byte versus FLOP/s; empirical roofs/ridges by GPU/math mode; stage points plus dominant kernels; encode coverage and analytic/measured status | “X lies near the bandwidth/compute ceiling; Y is below both, prompting a launch/occupancy investigation.” Never use one tensor peak for all arithmetic or report missing counters as zero |
| 6. Scaling and crossover | Separate candidate-count and serial-iteration plots; stage/decision latency and useful throughput; add context/horizon plot only if collected | “Increasing N improves utilization until X; increasing I repeats dependent work.” Identify empirical saturation separately from the hardware ridge; show input sizes and uncertainty |
| 7. Memory and reuse | Peak live/reserved memory versus N/context, separate DRAM/L2 bytes per decision or candidate-step; annotate capacity/OOM and history/attention intermediates | “Capacity rises with X while traffic is driven by Y.” Allocation is not traffic; reserved bytes do not equal live tensors |
| 8. Device comparison | Per-stage speedup `GPU_B_time/GPU_A_time`, line at 1; beside whole-call latency, GPU joules and applicable cost per decision at matched quality/config | “Device A helps stage X by Y×, but total benefit/cost is Z.” Name the actual devices and ratio direction. Avoid selecting a device from one peak-FLOP number or ignoring resource billing |
| 9. Precision, planning quality and efficiency | Within-task latency–quality Pareto scatter, colored by GPU/precision; energy as marker size or separate aligned panel; uncertainty and native reference | “Configuration X reduces latency/energy while meeting the predefined quality tolerance.” Cheetah: return; Reach: success/final distance; PushT: overlap/success. Use actual environment definitions and label unvalidated points |
| 10. Hardware recommendation | Evidence table: stage, shapes, bottleneck, confidence, candidate hardware/optimization, estimated whole-call benefit and transfer cost | “Prioritize resource X for stage Y because measurements A/B support it; unresolved item C limits confidence.” TPU/custom-device rows remain projections without measurements |

Suggested main deck: figures **1, 2, 3, 5, 8, 10**; add 4/6/7/9 when they support the central finding. Put detailed counters, startup, warmup and methodology in backup slides. Never manufacture a graph to fill a planned slide when its measurements are missing.

For every slide, write three short speaker-note sentences: **observation with numbers → supported interpretation → hardware implication and limit**. Include a run/artifact reference. Compare Cheetah/Reach within TD and PushT/Reach-v3 within DINO to explain shape changes; do not combine their quality scores or average their planner latency into an unexplained model score.

## 7. Artifacts, validation and handoff

Store each new study under `<ARTIFACT_ROOT>/<model>/<task>/<device>/<run_id>/`, or an equivalent documented layout; preserve existing raw results. Minimum artifacts:

- [manifest.json](../metadata/manifest.json): capture metadata, resolved workload with explicit field names/horizon semantics, timing endpoints, measurement modes, validation status, job IDs, raw artifact paths/checksums and reasons for pending/failed/unsupported work.
- [budget.csv](../tables/budget.csv): phase, task, GPU, requested/actual elapsed time, GPU count, physical GPU-hours, charge amount/unit, remaining balance and reserve.
- [calls.jsonl](../raw/22996001/clean-0/calls.jsonl), [stages.csv](../tables/stages.csv), [operators.csv](../raw/22997072/trace/operators.csv): raw repetitions, `measurement_kind`, `group_id`/display name, `leaf_stage_id`, call/iteration/step identifiers, exclusive intervals, shapes, counts and instrumentation overhead. Map each leaf to one top-level execution group; preserve parent intervals separately.
- Raw timeline/counter reports, stage-to-launch mapping, metric conversion recipes, cache/replay settings, counter coverage and [roofs.json](../metadata/roofs.json) calibration/ridge data.
- Memory/power traces and quality results; common [stage_summary.csv](../tables/stage_summary.csv) with task/GPU/config/stage, time, work/bytes, AI, achieved rate, coverage, bottleneck, evidence and confidence. Unknown values remain null with reasons.
- Figure-source tables/scripts, PDF/PNG figures, and [presentation_notes.md](../presentation_notes.md) containing the commentary described above.

Before handoff, verify native/staged equivalence, expected module counts, stage coverage and double counting, identical hardware-comparison configs, metric units and precision-specific roofs, clean-versus-profiler timing separation, quality claims, and budget totals. A partial capture is acceptable when accurately labeled; an unsupported hardware conclusion is not. Summarize completed tasks, remaining uncertainties and the highest-value next experiment with its estimated hours.

For agent handoff, include the resolved placeholder values, exact launch/analysis commands, environment setup, artifact locations and source references in the **generated study manifest**, not in this reusable template. Another agent should be able to reproduce that study without assuming the same home directory, username, scheduler or repository layout.
