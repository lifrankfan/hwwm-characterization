# TD-MPC2: inference and profiling

This guide traces an observation to a returned action and maps the computation to this repository's GPU benchmark. For terminology and cross-model comparisons, see [World models](world-models.md).

TD-MPC2 combines an encoder, latent dynamics, reward and value prediction, a policy / actor, and an MPPI planner. With MPC enabled, the actor proposes trajectories and the planner selects the action. Actor-only mode (`mpc: false`) skips search. [Paper](https://arxiv.org/abs/2310.16828).

Implementation: [networks](../../../../../tdmpc2/tdmpc2/common/world_model.py), [layers](../../../../../tdmpc2/tdmpc2/common/layers.py), [agent](../../../../../tdmpc2/tdmpc2/tdmpc2.py), [configuration](../../../../../tdmpc2/tdmpc2/config.yaml), [benchmark](../../shared-methodology/measurement-harness/profile_inference.py).

## Components and layers

Networks share a latent interface but have separate weights. A typical MLP hidden block is `Linear → LayerNorm → Mish`; the final latent block uses `Linear → LayerNorm → SimNorm`. SimNorm applies softmax within groups of eight latent entries by default.

| Component                           | Interface                                  | Layers / operations and output                                                                                                                |
| ----------------------------------- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| **Encoder**                   | `encode()`                               | State: MLP with final SimNorm. RGB: convolutions, ReLU, flattening, SimNorm, preprocessing / shift augmentation. Output: current latent state |
| **Dynamics**                  | `next()`                                 | MLP with final SimNorm;`(z,a) → next latent`                                                                                               |
| **Reward**                    | `reward()`                               | MLP and linear reward-bin head; planning converts logits to scalar reward                                                                     |
| **Termination**               | `termination()`                          | Optional MLP and linear head; sigmoid gives ending probability                                                                                |
| **Critic**                    | `Q()`                                    | Ensemble of MLPs with optional first-block dropout and linear value-bin heads; decode to state-action return estimates                        |
| **Actor**                     | `pi()`                                   | MLP and linear head producing Gaussian mean / log standard deviation; sampling and`tanh` produce actions                                    |
| **Planner**                   | `_plan()`                                | Sampling, model calls, elite selection, weighting, reductions; no neural layers of its own                                                    |
| **Memory / decoder / replay** | Input state, search state, learning inputs | No separate recurrent belief network or observation decoder. Search mean is stored planner state; replay supplies training data               |

The Q ensemble defaults to five networks. `Q()` evaluates the ensemble, then selects two outputs for average/minimum aggregation; selecting two does not mean only two networks were evaluated. Planning uses their average. Reward/value bins represent numerical quantities, not discrete actions.

Multitask variants add task embeddings and action masks. The current benchmark uses state observations and a single task.

## Execution flow

The colors match the component comparison: encoder blue, dynamics teal, reward amber, termination rose, critic orange, actor purple, planner pink. Repeated actor/dynamics boxes denote calls to the same networks.

![TD-MPC2 inference flow](tdmpc2-inference.svg)

[Open the full-size inference diagram](tdmpc2-inference.svg).

Actor proposals are generated once per planning call: `H` actor calls and `H−1` dynamics calls across the proposal batch. The planner encodes once, then each search iteration scores all candidates from the same starting latent. Reward scoring and dynamics rollout are interleaved. Executing an action and replanning from the next observation is **model predictive control (MPC)**.

| Stage               | Component calls                                                          | Repetition                       |
| ------------------- | ------------------------------------------------------------------------ | -------------------------------- |
| Encode observation  | Encoder                                                                  | Once per decision                |
| Prepare proposals   | Actor + dynamics; planner initialization                                 | Once per planning call           |
| Sample candidates   | Planner's Gaussian sampling and action clamping                          | Once per search iteration        |
| Roll out and score  | Reward + dynamics; optional termination                                  | `H` steps per search iteration |
| Estimate tail       | Actor + critic                                                           | Once per search iteration        |
| Update distribution | Elite selection, exponential weights, weighted mean / standard deviation | Once per search iteration        |
| Select action       | Sample final elite using its weights; return first action; store mean    | Once per decision                |

Ignoring ending masks, a candidate score is approximately:

```text
J = Σ[t=0..H−1] γ^t R(z_t,a_t) + γ^H Q(z_H,a_H)
a_H ~ π(· | z_H)
```

The terminal actor action queries Q; it is not executed. Optional termination suppresses subsequent rewards and terminal value. The planner runs without gradients and changes action candidates, not model weights. Outside evaluation it adds exploration noise.

## Profiling map

These are the exact JSON keys and trace labels in [profile_inference.py](../../shared-methodology/measurement-harness/profile_inference.py). Standalone calls use prepared fixtures; they do not split one recorded planning call into disjoint timings.

| Benchmark label        | Upstream call / operation                | What is measured                                                                                                     |
| ---------------------- | ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `observation_h2d`    | `obs.cuda().unsqueeze(0)`              | CPU observation transfer and batch dimension                                                                         |
| `encode_observation` | `WorldModel.encode()`                  | One GPU observation encoded into a latent                                                                            |
| `dynamics_step`      | `WorldModel.next()`                    | One transition over`N` prepared candidate states                                                                   |
| `reward_prediction`  | `WorldModel.reward()`                  | Reward-head output for`N` state/action pairs; scalar decoding is excluded                                          |
| `policy_prior`       | `WorldModel.pi()`                      | Actor call for`N` prepared states; not a complete proposal-trajectory rollout                                      |
| `terminal_value`     | `WorldModel.Q(..., return_type='avg')` | Q ensemble evaluation, two-member selection, and scalar aggregation for prepared actions; actor call is excluded     |
| `trajectory_scoring` | `_estimate_value()`                    | Full`H`-step reward/dynamics rollout, optional ending handling, terminal actor + Q, and score arithmetic           |
| `planning`           | `plan()` → `_plan()`                | GPU observation → GPU action: encoding, actor proposals, candidate sampling, all search iterations, final selection |
| `end_to_end`         | `act()`                                | CPU observation → CPU action: transfer, encoding, planning, return transfer                                         |

There are no isolated measurements for candidate sampling, distribution update, termination, or action return transfer. They are included in the containing calls above. The trace labels wrap the same benchmark calls; they do not automatically annotate every upstream substage.

## Compute and memory drivers

Let `N` be candidates, `H` horizon, `K` effective search iterations, `P` actor proposals, `A` action dimension, and `L` latent width.

| Driver                                    | Effect                                                                                                                    |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| **Candidates `N`**                | Larger model-evaluation batches and candidate storage; affects GPU utilization and memory                                 |
| **Horizon `H`**                   | Sequential rollout depth; main search makes`K × H` batched dynamics and reward calls                                   |
| **Iterations `K`**                | Repeats full rollout, scoring, sampling, and refitting; adds`K` terminal actor/Q calls                                  |
| **Actor proposals `P`**           | Adds a proposal rollout before search; these trajectories remain among the`N` candidates                                |
| **Latent / hidden widths**          | Change per-call MLP work and intermediate sizes; depend on checkpoint/model size                                          |
| **Q-ensemble size**                 | Changes critic evaluation work even when only two outputs are aggregated                                                  |
| **Action dimension `A` / elites** | Changes action tensors, actor/dynamics inputs, top-k and refitting work; action dimensions ≥20 add two search iterations |

Main tensors include actions `[H,N,A]`, imagined states `[N,L]`, and scores `[N]`. Cost is not exactly linear: batching, launch overhead, reductions, and sequential dependencies matter.

Upstream defaults are `N=512`, `H=3`, `K=6`, `P=24`, and 64 elites. The benchmark instead defaults to `N=64`, `H=5`, requested iterations 3, and 8 elites. It caps `P` at `min(24,N//2)` and records the effective iterations after the high-action-dimension adjustment.

## Measurement boundaries and limitations

- **Frozen inference:** evaluation mode, gradients disabled, no optimizers or learning updates. The benchmark selects the model-size-5 configuration: latent width 512, hidden MLP width 512, encoder hidden width 256; compilation is disabled.
- **Fixed input:** a DMControl reset observation, seed 1. Simulator creation/reset, checkpoint loading, fixture preparation, environment stepping, rendering, and logging are outside measurements. This measures execution cost, not task success.
- **First-step planning:** every timed planning call uses `t0=True`, so the previous mean does not warm-start search. Upstream supports warm starts for subsequent real control steps. Actor-only mode is shown above but is not separately benchmarked by this harness.
- **Transfers:** component and `planning` measurements start from GPU fixtures. `end_to_end` includes observation transfer and CPU action return; it does not include environment execution or simulator-side action processing.
- **Timing:** synchronized wall median/p95 includes host dispatch and completion waits. CUDA-event span includes stream work and launch gaps; it is not a sum of kernel durations. Warm-up and finite-output validation are outside the timed interval; trace collection is separate from timing.
- **Memory:** allocated/reserved peaks include loaded models and live prepared fixtures. Incremental allocated peak is relative to each call's allocation baseline; it is not total deployment memory.
- **Overlap:** `planning` contains encoding and scoring; `trajectory_scoring` contains dynamics, reward, actor, and Q. **Do not add their timings or memory peaks together.** Read workload, GPU, dtype, checkpoint hash, and effective settings when comparing reports.

## Run a short profile

After [setup](../../shared-methodology/environment/SETUP.md), submit from the repository root:

```bash
export SLURM_ACCOUNT="<your-slurm-account>"
bash benchmarks/profile.sbatch tdmpc2 \
  --horizon 3 --iterations 2 --warmup 2 --repeats 5 --trace
```

The launcher requests a GPU and blocks duplicate jobs. JSON reports and optional Chrome traces go to `results/`; Slurm output goes to `logs/`. This command changes the workload from benchmark defaults. See [SETUP.md](../../shared-methodology/environment/SETUP.md) for running directly in an existing allocation.

## Learning background

Recorded trajectories train latent consistency, reward, Q, and optional termination predictions. The actor has its own optimizer and learns from scaled Q plus an entropy bonus. Slowly updated target Q-networks stabilize learning. There is no image reconstruction loss. These updates do not run during profiling.

For implementation details, inspect `_update()` and `update_pi()` in the [agent](../../../../../tdmpc2/tdmpc2/tdmpc2.py); general training stages are in [World models](world-models.md#training).
