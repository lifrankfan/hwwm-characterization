# GPU characterization of world model planning

## Research question

How do operator shapes and sequential planning dependencies determine GPU efficiency and decision latency in DINO-WM and TD-MPC2?

Specifically, which workload structures limit GPU efficiency during planning, and how much of the measured cost comes from execution overhead, redundant work, or dependent computation?

Characterize pretrained inference, identify limiting mechanisms, and test those explanations with controlled interventions. All research conclusions require fresh measurements collected with the protocol below.

## Scope

Start with DINO-WM PushT and TD-MPC2 cheetah-run, one fixed checkpoint each. Include encoding, latent rollout, scoring, proposal generation, and planning updates used to select actions. Exclude training, checkpoint loading, simulation, rendering, and file I/O from inference timing. Record loading and compilation separately.

Use one environment per decision. Measure CPU observation to first physical CPU action. DINO includes its goal input and action denormalization. Compare bottleneck mechanisms across models; their tasks and observation modalities do not support an absolute model ranking.

Use one primary GPU and selected confirmation points on a second. Discover available Delta partitions before submission and record actual GPU SKUs. The initial access check on 2026-11-10 lists A40 and H200 partitions, with no H100 partition. H200 is a provisional primary target subject to runtime compatibility; A40 is the confirmation target.

## Hypotheses and discriminating tests

| Hypothesis | Controlled experiment | Supporting observation |
| --- | --- | --- |
| Small shapes expose insufficient parallel work | Candidate-count sweep with shape census | Useful work grows faster than latency and throughput improves |
| Serial dependencies limit decision latency | Separate horizon and iteration sweeps | Latency follows dependent work even with spare GPU resources |
| Runtime overhead limits eager execution | Validated compiled or graph execution | Fewer launches or submission gaps accompany lower clean latency |
| Redundant work or materialization dominates | Remove one identified redundancy or intermediate | Predicted work, storage, or traffic decreases with equivalent behavior |
| Dominant kernels approach resource limits | Selected counters and empirical calibration | Compute, traffic, and duration consistently support a resource limit |

Hypotheses may coexist or be rejected. Low utilization, low FLOP rate, or a long stage alone does not establish poor GPU suitability.

## Measurement protocol

Collect three views: clean decision timing; native semantic stages, shapes, counts, and dependency timelines; and isolated operations for targeted mechanism tests. Isolated stages can overlap and must not be summed into decision latency. Stage CUDA spans include launch gaps; summed kernel duration is a separate quantity.

Keep tracing and counter replay separate from clean timing. Measure instrumentation overhead. Report warmed median, p95, raw samples, and variation across three independent process blocks. Start with 30 calls per block; increase only when variability warrants it. Check warmup convergence using consecutive windows, recording the criterion, call count, and any failure to converge. Smoke checks are harness validation, not research results.

Fix checkpoint, observation, RNG protocol, precision, backend, and CPU configuration within comparisons. Record first-step and restored warm-start planner states separately. Reset RNG and planner state outside timing when using replay fixtures. State explicitly whether a run uses replay or naturally evolving inputs.

Record code and checkpoint hashes, dirty source content hashes, workload parameters, effective operator shapes, dtype, TF32 and matmul settings, attention backend, GPU/software versions, CPU affinity, clocks, power cap, and scheduler accounting. Keep raw generated outputs and account identifiers out of version control.

## Experiment sequence

### 1. Establish baselines

Verify environments and artifacts with short GPU smoke checks. Verify finite outputs and expected shapes. Establish a native decision baseline and check instrumentation against native behavior before interpreting stage attribution. Capture one shape census and timeline per model. Identify dominant stages and unexplained gaps.

### 2. Separate parallel and sequential scaling

Choose three to five candidate counts after a memory and runtime pilot. Vary candidate count, horizon, and iterations separately while holding other settings fixed. Keep proposal count and elite count fixed where valid; record every necessary adjustment. Record effective shapes and invocation counts at each point. Avoid a full factorial sweep.

Horizon can change both sequential depth and predictor context; use observed shapes and calls to distinguish these effects. Fixed-checkpoint sweeps measure execution cost and do not establish equal task quality.

### 3. Test one intervention per model

Choose interventions from fresh baseline evidence. Candidates include TD-MPC2 compilation/graph replay, DINO shared observation encoding, equivalent attention execution, or removal of a measured unnecessary synchronization/copy. State the predicted mechanism before running each test. Measure clean whole-decision effects and the predicted change in launches, intermediates, traffic, or repeated work.

Validate numerical outputs, scores, selected actions, and planner state where applicable. Predeclare tolerances before comparisons; distinguish exact replay parity from numerical equivalence. Compilation may change RNG sequences, so fixed random variates or deterministic subcomponent comparisons may be needed. A changed policy requires task-quality evaluation before claiming deployment improvement.

### 4. Test hardware sensitivity

Repeat baseline, representative scaling endpoints, and the intervention on the second GPU. Match software and arithmetic where possible. Determine whether the mechanism persists, the crossover shifts, or the limiting resource changes. Absolute thresholds remain hardware dependent.

## Success criteria and deliverables

A supported finding states: at workload W and boundary B, stage S is limited by mechanism M; controlled experiment E supports M; intervention Z changes the predicted behavior; residual cost R remains. Architectural mismatch requires evidence that the limitation persists after reasonable implementation improvements. Superiority of an alternative processor requires measurements of that processor.

Deliver a reproducible harness and manifests; native stage, shape, and dependency maps; three scaling studies per model; one validated intervention per model; selected counter evidence where accessible; a small cross-GPU comparison; and a report separating observations, causal evidence, and uncertainty. Counter failures must remain explicit and must not become fabricated roofline points.

The initial study ends when both models have supported bottleneck explanations and intervention results, the scaling studies and cross-GPU checks are complete, and every conclusion can be traced to retained measurements. More tasks, checkpoints, and precision modes are follow-up work.

## Research contribution and remaining work

Operator identification (for example, labeling a stage as matrix multiplication or attention) is supporting characterization, not a novelty claim. Connect actual shapes, layouts, repetition, and dependencies to clean latency, scaling, counters, and behavior-preserving interventions. Review primary systems literature on GPU workload characterization, planning inference, graph replay, and feature caching to distinguish established techniques from potentially distinct findings. Comparison with a single survey does not establish novelty.

Final disposition as of November 13, 2026:

1. The stopped original diagnostic and all failures are retained. The single frozen
   [host-policy experiment](host-stability-protocol.md) also completed. All 42
   processes validated; neither policy achieved a stable full grid. See the
   [final scientific disposition](gpu-study-results.md#16-final-scientific-disposition).
2. Stage mechanisms, validated interventions, residual costs, descriptive timing
   envelopes, and post-warmup drift are synthesized in `gpu-study-results.md`.
3. The targeted primary-source comparison is recorded in
   `characterization-review.md`. Present a reproducible characterization; no
   publication-level novelty claim is established.
4. The original collection audit remains 25/26, with a separate validated negative
   host-control result. Collection and analysis are stopped; complete stable native
   TD-MPC2 scaling and the exact variability cause remain unresolved. Do not declare
   full success or submit repeat batches to obtain a passing gate.

Do not expand to additional models or hardware unless a specific unresolved evidence gap requires it. The final report should state the supported research claim, evidence, limitations, and whether the study supports a distinct research contribution.

## Execution gates

Submit short compatibility checks before sweeps. Inspect job exit status and outputs before expanding workload. Use bounded jobs, retain failures and scheduler usage, and prevent duplicate submissions. Validate new measurements before plotting or drawing conclusions. Keep research reports independent of smoke-check timings.
