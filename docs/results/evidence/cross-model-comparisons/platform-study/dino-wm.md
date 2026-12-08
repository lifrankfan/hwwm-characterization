# DINO-WM: inference and profiling

This guide traces observation history and a goal observation to a returned action, then maps that computation to this repository's GPU benchmark. For terminology and model comparisons, see [World models](world-models.md); for the corresponding latent-RL controller, see [TD-MPC2](tdmpc2.md).

DINO-WM combines a pretrained DINOv2 visual encoder, proprioception/action embeddings, an action-conditioned transformer predictor, and a goal-feature objective. The benchmark uses CEM to search action sequences for PushT. It needs no learned actor, reward model, critic, termination predictor, or observation decoder.

Implementation: [world model](../../../../../dino_wm/models/visual_world_model.py), [DINOv2 wrapper](../../../../../dino_wm/models/dino.py), [transformer](../../../../../dino_wm/models/vit.py), [embeddings](../../../../../dino_wm/models/proprio.py), [CEM](../../../../../dino_wm/planning/cem.py), [goal objective](../../../../../dino_wm/planning/objectives.py), [preprocessor](../../../../../dino_wm/preprocessor.py), [benchmark](../../shared-methodology/measurement-harness/profile_inference.py).

## Components and layers

The following describes the downloaded PushT checkpoint and this harness, rather than every upstream configuration.

| Component | Interface | Layers / operations and output |
| --- | --- | --- |
| **Visual encoder** | `DinoV2Encoder.forward()`, `encode_obs()` | DINOv2 ViT-S/14: patch projection, positional information, attention, MLP, normalization, residual connections; normalized patch features |
| **Proprioception encoder** | `encode_proprio()` | `Conv1d` with kernel/stride 1 in this checkpoint; maps physical observation vectors to embeddings |
| **Action encoder** | `encode_act()` | Same embedding class, separate parameters; maps normalized action chunks to embeddings |
| **History / conditioning** | `encode()`, `replace_actions_from_z()` | Broadcast proprioception and action embeddings over patches; concatenate feature channels; replace predicted action channels with supplied candidate actions |
| **Dynamics predictor** | `predict()`, `ViTPredictor.forward()` | Learned positional embedding; six transformer blocks with pre-normalized attention and GELU MLPs, residual connections, final LayerNorm |
| **Goal cost** | `create_objective_fn(..., mode='last')` | MSE between final predicted and encoded goal visual/proprioception features; no learned reward head |
| **Planner** | `CEMPlanner.plan()` | Gaussian sampling, rollout, loss sorting, elite means/standard deviations; no neural layers of its own |
| **Actor / critic / ending predictor** | Absent from this planning path | Goal cost and CEM supply action selection without these networks |
| **Decoder / dataset** | `decoder=None`; `PushTDataset` | Decoder excluded; dataset supplies the fixed observation/goal fixture and normalization statistics |

The image transform produces 224-pixel inputs, and the world-model wrapper resizes them to 196 pixels for DINOv2. Patch size 14 gives 196 visual tokens per frame, each with 384 channels. The checkpoint concatenates 10 proprioception and 10 action channels, producing predictor width 404. Three history frames yield 588 predictor tokens per call.

Predictor attention uses 16 heads with the implementation's default head width 64; its internal attention projection width is therefore 1024. The feedforward hidden width is 2048. In evaluation mode, configured dropout is disabled. DINOv2 is the visual encoder; the separate transformer predicts future features.

## Execution flow

Colors match the component comparison: encoder blue, dynamics teal, goal cost amber, planner pink.

![DINO-WM inference flow](dino-wm-inference.svg)

[Open the full-size inference diagram](dino-wm-inference.svg).

| Stage | Component calls | Repetition |
| --- | --- | --- |
| Prepare inputs | Preprocessor and device transfers | Initial history and goal once per CEM call |
| Encode goal | Visual + proprioception encoders | Once per CEM call |
| Initialize search | CEM mean and standard deviation | Once per CEM call; harness supplies no warm start |
| Sample candidates | CEM Gaussian sampling; candidate zero is the current mean | Once per search iteration |
| Encode candidate histories | `rollout()` → `encode()` | Once per search iteration, over `N` repeated histories; these features are not cached between iterations |
| Predict candidate futures | `predict()` and action-channel replacement | `H − M + 1` predictor calls per rollout when `H ≥ M`, where `M` is initial history length |
| Score and refit | Goal cost, loss sorting, elite mean/std | Once per search iteration |
| Return action | Final mean sequence, CPU transfer, action denormalization | Once per CEM call; harness returns the first physical action |

CEM selects the lowest-cost elite sequences and refits an unweighted Gaussian from them. It returns the **final mean sequence**, rather than a sampled final elite as TD-MPC2 does. In this checkout, Gaussian candidates are sampled on CPU and transferred to GPU. No action-range clamp is applied inside this CEM implementation.

### Rollout and goal scoring

Here `H` is the number of action chunks passed to `rollout()`. The first `M` chunks accompany the actual observation history. The model predicts `H − M` additional states with supplied subsequent actions, then makes one final prediction. With `M=3` and `H=5`, that is **three predictor calls**, not five. Each call processes the latest three-frame window; its last predicted frame extends the trajectory.

The benchmark scores only the final represented observation:

```text
cost = mean((predicted_visual − goal_visual)^2)
       + alpha × mean((predicted_proprio − goal_proprio)^2)
alpha = 1
```

The means reduce over the respective feature dimensions. There is no accumulated learned reward, terminal Q, or ending mask. The objective's `base=2` setting is unused in `mode='last'`.

An outer [MPC wrapper](../../../../../dino_wm/planning/mpc.py) can execute part of a plan and replan with environment feedback. The benchmark calls **CEM directly** and returns one action without stepping the environment; it does not measure an entire closed-loop MPC episode.

## Profiling map

These are the exact JSON keys and trace labels in [profile_inference.py](../../shared-methodology/measurement-harness/profile_inference.py). Standalone calls use prepared fixtures, not disjoint slices of one planning call.

| Benchmark label | Call / operation | What is measured |
| --- | --- | --- |
| `preprocess_and_h2d` | `Preprocessor.transform_obs()` + `.cuda()` | CPU transforms and GPU transfer for both observation history and goal |
| `encode_observation` | `encode_obs(obs)` | Visual/proprioception encoding of one history, not the `N` replicated candidate histories |
| `encode_goal` | `encode_obs(target)` | Visual/proprioception encoding of one goal observation |
| `encode_actions` | `encode_act(candidates)` | Encode the entire prepared `[N,H,A]` action tensor; native rollout encodes initial/subsequent chunks in separate calls |
| `predict_window` | `predict(latent[:, :num_hist])` | One transformer prediction over a prepared candidate history window |
| `candidate_rollout` | `rollout(repeated, candidates)` | Re-encode `N` histories, encode/insert actions, perform all predictor calls, assemble outputs |
| `goal_scoring` | Goal objective on prepared predictions/targets | Final visual/proprioception feature MSE for `N` candidates |
| `elite_selection_and_distribution_update` | Sort prepared costs; elite mean/std | Search update only; candidate sampling and model rollout excluded |
| `action_selection_and_d2h` | Prepared sequence `.cpu()` and denormalization | Convert a prepared candidate and return its first physical action; not a fresh CEM selection |
| `end_to_end` | `CEMPlanner.plan()` + output conversion | CPU history/goal → CPU first physical action, including preprocessing, encoding, sampling, all search iterations, final mean, and return conversion |

Unlike the TD-MPC2 harness, there is no separate `planning` label. There are no isolated timings for sampling, history assembly, or CPU/GPU synchronization; those operations appear inside the containing calls. Trace labels wrap the same benchmark calls, rather than every upstream substage.

## Compute and memory drivers

Let `N` be candidates, `H` action chunks, `K` CEM iterations, `M` history frames, `P` patches per frame, and `A` chunk action width.

| Driver | Effect |
| --- | --- |
| **Candidates `N`** | Scales batched image encoding, predictor work, and candidate storage; candidate histories are replicated |
| **Horizon `H`** | Adds sequential predictor calls and stored trajectory states; here the count is `H − M + 1` per rollout |
| **Iterations `K`** | Repeats sampling, history encoding, rollout, scoring, and refitting; total predictor calls are `K × (H − M + 1)` |
| **History `M` / patch count `P`** | Determines transformer sequence length `M × P`; dense attention has quadratic score storage/work in token length per head |
| **Predictor dimensions** | Depth, attention projection width, and MLP width control per-call work; they must match the checkpoint |
| **Action chunks / frameskip** | `A = frameskip × physical_action_dim`; affects embedding inputs, candidate storage, and output conversion |
| **Elite count** | Changes the selected action tensor and mean/std reductions; this implementation sorts all `N` costs |

For the supplied checkpoint, `M=3`, `frameskip=5`, physical action width 2, and chunk width `A=10`. Main shapes include actions `[N,H,10]`, predictor input `[N,588,404]`, and combined rollout latents `[N,H+1,196,404]`.

The upstream [CEM configuration](../../../../../dino_wm/conf/planner/cem.yaml) uses 300 samples, 30 elites, horizon 5, and 30 optimization steps. The benchmark uses **64 candidates, 8 elites, horizon 5, and 3 iterations** by default: nine predictor calls, plus three candidate-history encoding calls and one goal encoding per end-to-end call. Image encoding inside each rollout processes `N × M` images.

## Measurement boundaries and limitations

- **Frozen inference:** evaluation mode and gradients disabled. Visual/action/proprioception encoders and predictor are fixed; decoder construction is excluded. This is the supplied PushT checkpoint, not arbitrary DINO-WM environments.
- **Fixed fixture:** validation episode 0; history frame indices are `i × frameskip`. The goal index is `(M + H) × frameskip`. Changing horizon therefore changes both compute and the goal fixture. Dataset loading, frame decoding, checkpoint loading, and initial fixture preparation are outside timing.
- **Repeated encoding:** native CEM caches goal features once but re-encodes repeated initial histories every search iteration. There is no shared-feature optimization introduced by this harness.
- **Search state:** each end-to-end call initializes a zero mean and unit standard deviation; no previous plan is supplied. The evaluator is disabled, so all requested iterations run. No simulator steps, rendering, or file/network logging are measured.
- **Host work:** native sampling uses CPU `randn` followed by GPU transfer. Its diagnostic loss `.item()` still synchronizes and the NumPy loss summary still runs, although the logger is a no-op. This host work remains inside end-to-end timing.
- **Transfers:** `end_to_end` includes CPU transforms for history/goal, input transfers, and CPU action return. Component measurements generally start from prepared GPU fixtures. Output is the first physical action after splitting each chunk into five controls and denormalizing.
- **Timing / memory:** synchronized wall median/p95, CUDA-event stream span, and allocated/reserved/incremental peaks follow the same harness as TD-MPC2. CUDA span includes launch gaps; memory includes models and live fixtures. Warm-up, validation, and separately collected traces are outside timing.
- **Overlap:** `candidate_rollout` already contains observation/action encoding and prediction; `end_to_end` contains the complete search. **Do not sum stage timings or memory peaks.** These are execution-cost measurements, not PushT success rates or a matched comparison with TD-MPC2.

The [setup patch](../../shared-methodology/environment/dino-pusht.patch) pins compatible DINOv2 loading and removes unused environment imports. The checkpoint loads directly onto CUDA because its attention mask is not a registered buffer; the harness follows the native device-loading behavior.

## Run a short profile

After [setup](../../shared-methodology/environment/SETUP.md), submit from the repository root:

```bash
export SLURM_ACCOUNT="<your-slurm-account>"
bash benchmarks/profile.sbatch dino \
  --horizon 5 --iterations 3 --warmup 2 --repeats 5 --trace
```

JSON reports and optional Chrome traces go to `results/`; Slurm output goes to `logs/`. The safe launcher requests a GPU and prevents duplicate submissions. See [SETUP.md](../../shared-methodology/environment/SETUP.md) for direct execution in an existing allocation. The harness's `--task` option configures TD-MPC2; DINO-WM's task is determined by its checkpoint and must be PushT.

## Learning background

The supplied configuration freezes DINOv2 and trains the predictor and conditioning embeddings to match future encoded visual/proprioception features. Predicted action channels are excluded from the feature-prediction loss. Decoder losses operate on detached latent features and do not train the predictor through reconstruction. No training updates run during profiling.

Inspect `VWorldModel.forward()` in the [world model](../../../../../dino_wm/models/visual_world_model.py) for losses; general learning stages are in [World models](world-models.md#training).
