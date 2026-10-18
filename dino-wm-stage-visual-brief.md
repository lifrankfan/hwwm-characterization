# DINO-WM stage-level characterization: visual creation brief

## Instructions for the visual designer

Create an educational visual explaining **DINO-WM at the stage level**. The audience understands basic neural networks but wants to understand what each stage does and what kind of computation it performs.

Use this document as the technical specification. The visual should answer:

1. How does DINO-WM learn action-conditioned dynamics?
2. How does the learned model choose actions during planning?
3. Which stages contain dense matrix multiplication, memory operations, reductions, or irregular operations?

This is a conceptual characterization grounded in an existing DINO-WM implementation. **This brief supplies no measured stage timings or hardware bottlenecks.** A CPU profiling option exists in the ReachV3 runner, but its results must be supplied separately and labeled with their workload. Do not invent percentages, throughput, speedups, or roofline points.

## Scope and core idea

**DINO-WM is a world model built on frozen DINOv2 visual features. It is not the DINO object detector, and it is not a direct action-prediction policy.**

Use this sentence as the central explanation:

> Encode observations into features, learn how actions change those features, and search for actions whose predicted outcomes match a goal observation.

Distinguish two kinds of prediction:

- **Training:** learn dynamics by comparing predicted features with features of recorded future observations.
- **Planning:** keep model parameters fixed and search over candidate action sequences using imagined future features.

## Distinguish components, execution stages, and loops

Use different visual treatments for these three concepts:

| Concept | What it describes | DINO-WM example |
|---|---|---|
| Functional category | Groups related purposes; does not specify execution order | Representation, dynamics, objective, action selection |
| Component | A network or algorithm that supplies a function | DINOv2 encoder, transformer predictor, goal-feature cost, CEM planner |
| Execution stage | A call or phase of work, potentially using multiple components | Encode observations, roll out candidates, score outcomes, update the search |
| Internal operation | Computation performed within a component call | Matrix multiplication, softmax, normalization, convolution |
| Execution loop | Repeated stages, each advancing a different process | Imagined future steps, CEM search iterations, real control cycles |

Do not arrange functional categories as a mandatory sequential pipeline. The same
encoder and dynamics components are called repeatedly within execution stages.
CEM is an algorithm that invokes networks; it is not another neural network.
This controller needs no learned actor, critic, or reward head. Its objective is
a feature-distance calculation. The observation decoder is optional.

Draw and label the three nested loops explicitly:

```text
Real control / MPC loop: advances actual environment time
  Prepare current history and initialize action search
  CEM search loop: refines alternatives from the same current history
    Sample candidate action sequences
    Imagined rollout loop: advances predicted future time
      Call the dynamics predictor using supplied actions
    Score final predicted features against goal features
    Select elites and refit the sampling distribution
  Execute an action prefix, render/observe, and refresh history
```

Goal features can be encoded once for an episode with a fixed goal, as in the
ReachV3 runner. The upstream CEM implementation instead encodes its goal once
per planning call. Neither requires decoding imagined states to score them.

## Suggested composition

Create one readable landscape infographic, with three coordinated panels:

1. **Training pipeline** across the top.
2. **Planning and control loop** across the middle.
3. **Stage characterization legend** across the bottom.

Use solid arrows for data flow, dashed arrows for training-loss/update relationships, and a distinct loop arrow for feedback from the environment. Mark optional components with a dashed outline.

Assign each stage a short name, one sentence describing its purpose, and a few computational tags. Keep equations and implementation notes secondary to the main flow.

## Panel 1: training pipeline

### T1 — Load and prepare trajectories

**Purpose:** turn recorded experience into aligned observation/action history windows.

- Inputs: RGB frames, proprioception, actions, and episode boundaries.
- Operations: read data, decode video/images, resize, normalize, batch, and transfer tensors to the GPU.
- Computational tags: **I/O · CPU preprocessing · memory copies**.
- Output: observation and action sequences, including recorded future observations used as targets.

### T2 — Encode visual observations

**Purpose:** convert each image into spatial patch features using pretrained DINOv2.

- Encoder weights are frozen.
- Frozen weights still require forward computation; they receive no parameter updates.
- Operations: patch embedding, transformer attention, MLPs, and normalization.
- Computational tags: **dense matrix multiplication · convolution · reductions**.
- Output: one feature vector per visual patch.

### T3 — Embed actions and proprioception; assemble tokens

**Purpose:** tell the dynamics model what the robot observes and which actions were applied.

- Actions and proprioception pass through small trainable embedding modules.
- In the default configuration, their embeddings are repeated across visual patches and concatenated along the feature dimension.
- Computational tags: **small projections/1D convolutions · repetition · concatenation**.
- Output: action-conditioned patch features over the observation history.

### T4 — Predict future features

**Purpose:** learn how the observed scene changes under the supplied actions.

- A trainable causal transformer processes the history of assembled patch features.
- Operations: Q/K/V projections, attention products, causal masking, softmax, output projections, and MLPs.
- Computational tags: **dense matrix multiplication · reductions · elementwise operations**.
- Output: predictions of future visual and proprioceptive features.

### T5 — Compare predictions and update trainable components

**Purpose:** make predicted future features agree with recorded future-observation features.

- Compare predictions with targets encoded from the recorded sequence.
- Feature targets are detached from gradient propagation.
- Update the predictor and action/proprioception embedding modules.
- Keep DINOv2 weights frozen.
- Computational tags: **loss reductions · backward computation · optimizer memory traffic**.

Draw the main flow as:

```text
Recorded trajectories
        |
        v
T1: Prepare windows --> T2: Frozen visual encoder --+
        |                                         |
        +--> actions/proprioception ---------------+
                                                  v
                                     T3: Embed and assemble
                                                  |
                                      history inputs
                                                  v
                                     T4: Dynamics predictor
                                                  |
                                          predicted features
                                                  v
                                      T5: Feature loss/update
                                                  ^
                                                  |
                       encoded recorded future features
```

The target-feature arrow branches from encoded recorded future observations. It does not pass through the predictor. This drawing emphasizes the visual-target path; proprioceptive targets also contribute to the feature loss.

### T6 — Optional image reconstruction branch

**Purpose:** reconstruct images from features for auxiliary decoder training or inspection.

- Show a separate branch from features into an optional VQ-based image decoder.
- Its operations include codebook-distance matrix multiplication, code selection, embedding lookup, and convolution/transposed convolution.
- Computational tags: **convolution · matrix multiplication · indexed lookup**.
- Reconstruction inputs are detached so reconstruction training does not update the dynamics predictor through this branch.
- Do not place image decoding between the dynamics predictor and the planning objective: action search can operate directly in feature space.

## Panel 2: planning and closed-loop control

All learned model parameters are fixed in this panel. **CEM changes candidate actions, not model weights.**

### P1 — Prepare current and goal observations

**Purpose:** describe the current situation and the desired outcome in the same feature space.

- Inputs: current RGB/proprioceptive history and a goal observation.
- Encode the goal observation using the same observation encoders.
- Current observations are encoded as part of the imagined-rollout path in the existing implementation.
- Computational tags: **preprocessing · visual encoding · memory operations**.

### P2 — Sample candidate action sequences

**Purpose:** propose multiple possible ways to move toward the goal.

- Cross-Entropy Method (CEM) samples action sequences from a distribution.
- Each candidate contains actions for a planning horizon.
- Computational tags: **random sampling · elementwise arithmetic**.

### P3 — Imagine candidate outcomes

**Purpose:** predict what would happen if each candidate action sequence were executed.

- Reuse the observation/action embeddings and learned dynamics predictor.
- Batch candidate sequences, then repeatedly predict future features across the horizon.
- Label the horizon convention: in the ReachV3 runner, horizon means **future controls**, with known historical controls prepended separately.
- Future imagined states remain in feature space; they do not require rendering or decoding into images.
- Computational tags: **batched dense matrix multiplication · sequential rollout loop · tensor assembly**.

### P4 — Score, select, and refine

**Purpose:** favor actions whose predicted outcomes approach the goal.

- Compare predicted features with goal features using a feature-distance objective.
- The default objective combines visual-feature error with weighted proprioceptive-feature error.
- Select elite candidates and update the sampling distribution's mean and standard deviation.
- Repeat P2–P4 for several CEM iterations.
- Computational tags: **reductions · sorting · indexed reads · distribution updates**.

### P5 — Execute, observe, and replan

**Purpose:** correct imagined predictions using feedback from the real environment or simulator.

- Select an action sequence, execute its first action or a short prefix, and receive a new observation.
- Feed that observation back to P1 for the next planning call.
- Computational tags: **simulation/control · rendering · CPU–GPU coordination**.

Draw the main flow as:

```text
Current observation history ----+
                               v
Goal observation -----------> P1: Prepare/encode observations
                               |
                               v
                        P2: Sample action sequences <---+
                               |                        |
                               v                        |
                        P3: Imagine outcomes             |
                               |                        |
                               v                        |
                        P4: Score/select/refine ----------+
                               |
                         chosen actions
                               v
                        P5: Execute and observe
                               |
                         new observation
                               +----> next planning call at P1
```

Label the P2–P4 loop **CEM action search** and the P1–P5 feedback loop **MPC / replanning**. Goal features feed P4 directly as the comparison target.

Place diagnostic simulator evaluations, visualization, and logging in a secondary side box. Upstream CEM can invoke an evaluator during search iterations. The ReachV3 runner performs no simulator evaluations inside CEM; its live simulator steps and rendering belong to P5, outside the action-search loop.

## Panel 3: computational interpretation

Use this table as the basis for a compact legend or heatmap. It describes operation families, not measured runtime shares.

| Operation family | Main stages | Interpretation |
|---|---|---|
| Dense matrix multiplication | Visual encoder, dynamics predictor, imagined rollout | Attention products, projections, and MLPs |
| Small projections / matrix–vector-like work | Action/proprioception embeddings with small inputs | Actual batching determines whether these resemble matrix–vector or matrix–matrix work |
| Convolution | Patch embedding, action/proprioception embedding, optional image decoder | Regular tensor computation with implementation-dependent efficiency |
| Reductions / elementwise work | Normalization, softmax, losses, candidate scoring, optimizer | Often sensitive to memory traffic and kernel-launch overhead |
| Indexed / irregular operations | Candidate selection, codebook lookup | Data-dependent indices; distinct from the regular dense transformer core |
| CPU / I/O / coordination | Data preparation, environment execution, rendering, logging | Can cause stalls that GPU roofline analysis alone does not explain |

### Three essential callouts

1. **Dense attention despite a causal mask.** The predictor computes dense attention scores and masks future frames afterward. Logical sparsity does not imply sparse matrix multiplication or skipped arithmetic in this implementation.
2. **Batch size one still has many tokens.** A single observation contains many visual patches. Do not label all single-image inference as matrix–vector computation.
3. **Repeated initial-image encoding is a profiling hypothesis.** Existing CEM repeats identical starting images across candidates and re-encodes them each iteration. Caching observation features is a possible optimization to evaluate, not a measured speedup.

## Optional shape inset: current default configuration

Keep this inset small and label it **implementation-specific defaults**:

- Input images: 224 × 224.
- Images passed to DINOv2: resized to 196 × 196.
- Visual patch outputs: 14 × 14 = 196 patches, each with 384 features.
- History: 3 frames.
- Predictor sequence: 3 × 196 = 588 tokens with default feature concatenation.
- Default action embedding: 10 features; default proprioception embedding: 10 features.
- Assembled predictor feature width: 384 + 10 + 10 = 404.

The 196 count describes output patch features. DINOv2 also uses an internal class token; do not claim its complete internal attention sequence has only 196 tokens.

## Roofline and measurement annotation

Include a small annotation, not a fabricated performance plot:

> Measure stages first; use roofline analysis on dominant GPU kernels afterward. Arithmetic intensity = FLOPs / bytes transferred. Dense matrix multiplication does not automatically imply a compute-bound stage.

For later measurement, annotate each stage with placeholders for:

- CPU time and GPU time.
- Number of calls per training update or planning call.
- Tensor shapes and precision.
- Memory traffic and allocation, where available.

Do not add stage times together without accounting for nested stages and overlapping CPU/GPU work.

### Show timing boundaries and containment

Use brackets or nesting to distinguish inclusive measurements:

```text
Episode wall time
  Goal-fixture generation and environment setup
  Goal preprocessing and goal encoding (once)
  Repeated control cycles
    Observation preprocessing
    CEM search
      Candidate preparation
      Repeated sampling, candidate rollout, scoring, elite updates
        Rollout contains observation/action encoding and predictor calls
      Return selected action sequence
    Execute selected controls and render new observations
    Refresh history
  Environment cleanup
```

- A whole control cycle and a CEM search are different timing boundaries.
- Candidate-rollout time already includes encoder and predictor time.
- The ReachV3 runner's legacy `mean_planning_seconds` measures CEM search only.
- `mean_control_cycle_seconds` also includes current-history preprocessing, actual environment steps, rendering, and history updates. Goal preprocessing/encoding are reported separately because they occur once per episode.
- `--profile-stages` adds actual nested method-call timings, not separate synthetic fixtures.
- Reports distinguish `total_seconds` (inclusive) from `self_seconds` (excluding instrumented child calls). Do not sum inclusive parent and child times.
- The default runner reports CPU wall measurements. The explicit allocated-GPU runner uses a CUDA-synchronized clock, retaining CPU simulation/rendering. Both have cold-start and instrumentation effects; neither timing report supplies GPU roofline measurements.

## ReachV3 extension callout

Add a small task-adaptation box:

> ReachV3 integration exists for collection, training, and live CEM/MPC. Compatibility checks pass; task competence still requires sufficient data, dynamics training, and reaching evaluation.

Meta-World actions have four components: end-effector dx, dy, dz, and gripper control. The same stage taxonomy applies, but the environment adapter, data distribution, action semantics, and dynamics training change.

Do not imply that a PushT dynamics checkpoint already solves ReachV3. Treat environment success as an evaluation signal rather than the CEM feature-distance objective.

### Keep PushT benchmark details separate from ReachV3

| Detail | Attached PushT inference guide | Current ReachV3 implementation |
|---|---|---|
| Controls / frameskip | 2 physical controls, frameskip 5, chunk width 10 | 4 physical controls, frameskip 1, width 4 |
| History | 3 frames in the supplied checkpoint | Default training uses 3; the one-update smoke checkpoint uses 1 |
| Predictor sequence | 588 tokens for a full three-frame window | 196 tokens per available history frame; 588 at full default history |
| Horizon convention | `H` counts all action chunks passed into upstream rollout | `F` counts future controls; prepend `M-1` known historical controls |
| Predictor calls per search iteration | `H-M+1`, when `H>=M` | `F`, since total supplied controls are `M-1+F` |
| Candidate bounds | Upstream CEM does not clamp controls | Reach CEM clamps future controls to `[-1, 1]` |
| Measurement scope | Fixed-fixture action return without environment execution | Live control loop, with separately reported search and environment time |
| Device / attention mask | Guide describes CUDA loading and a plain mask tensor | CPU wrappers plus explicit allocated-GPU inference; mask is a registered buffer that follows model device |

Example: three history frames and a Reach horizon of five mean five predictor
calls per search iteration. The guide's total-chunk horizon of five means three
calls. This is a naming difference, not a discrepancy to fix by changing the
history or checkpoint.

In the visual, distinguish three history frames as a default from the one-frame
smoke checkpoint. A two-action smoke rollout is a compatibility check, not a
task-success experiment. No GPU resource requests are needed for these CPU checks.

## Optional measured ReachV3 callout

The bounded learning continuation produced an initial learned reach. If the
visual includes measurements, use the explicit scope below rather than treating
them as universal DINO-WM costs:

- NVIDIA A100-SXM4-40GB, FP32; live control uses Torch 2.7.
- Two completed development trials, 193 executed controls. A third trial timed
  out and is excluded. One of the two completed trials reached; random control
  reached in neither, expert control in both. This is not official MT1 or a
  reliable success-rate estimate.
- CEM uses 16 candidates, two iterations, five future controls, and a maximum
  three-frame history. Mean search time is 0.582 s; mean complete repeated
  control-cycle time is 0.633 s. Model loading and goal/environment setup are
  outside that repeated-cycle boundary.
- Cycle self-time shares: predictor 79.4%, observation visual encoding 11.4%,
  CPU software rendering 7.7%, other control work 1.5%. CUDA timing boundaries
  synchronize and add overhead. Do not add inclusive parent/child timings.
- A separate Torch 2.3 kernel sample uses one predictor forward call at batch
  1, shape `[1,3,196,404]`. Dense SGEMM/BMM and softmax were observed. Its batch
  and framework differ from live search; keep these scopes visibly distinct.
- Roofline is not measured: hardware memory traffic and compute/bandwidth
  ceilings remain absent. A batch-1 transformer still performs GEMM because
  it has 588 token rows; the causal mask does not imply sparse execution.

Sources: `docs/reach-v3-results.md` and
`outputs/reach-v3-continuation-v1/characterization.svg`, raw stage reports, and
`kernel-profile/predictor-kernels.json`. The separate settled-goal recheck must
not be pooled into the original two-trial comparison.

## Visual style and deliverables

- Use a clean technical diagram with readable typography and generous spacing.
- Suggested colors: gray for data/environment stages, blue for frozen visual encoding, purple for trainable dynamics, orange for action search, and teal for losses/scoring.
- Supplement colors with labels or symbols so meaning does not depend on color alone.
- Use a lock symbol for frozen model weights and a clearly labeled update arrow for trainable components.
- Distinguish training-weight updates from planning-action updates.
- Keep optional decoder/visualization branches visually secondary.
- Export a high-resolution image; provide an editable vector or slide version if supported.
- Supply a short caption explaining the training/planning distinction.

Suggested caption:

> DINO-WM learns action-conditioned dynamics in a frozen visual-feature space. During control, CEM searches over action sequences using imagined feature trajectories, and MPC incorporates new observations through replanning. Stage labels describe computational structure; bottlenecks require measurement.

## References

- Local conceptual references supplied by the user: `/u/tandreas/world-models.md` and `/u/tandreas/dino-wm.md`. Their GPU benchmark commands and PushT settings are reference material, not instructions to run or adopt them.
- DINO-WM project: https://dino-wm.github.io/
- DINO-WM upstream implementation: https://github.com/gaoyuezhou/dino_wm
- Meta-World expert trajectories: https://metaworld.farama.org/benchmark/expert_trajectories/
- Meta-World action space: https://metaworld.farama.org/benchmark/action_space/
- Meta-World evaluation: https://metaworld.farama.org/evaluation/evaluation/

Local implementation inspected for this brief: `dino_wm/models/visual_world_model.py`, `models/dino.py`, `models/vit.py`, `models/proprio.py`, `models/vqvae.py`, `planning/cem.py`, `planning/mpc.py`, and the training/encoder/predictor configuration files in `/u/tandreas/hwwm-characterization`.
