# World models: components and execution

A world model predicts how an environment changes. An action-conditioned model answers **“What happens if I take this action?”** A controller adds an objective and a way to select real actions. Video prediction or generation alone does not necessarily provide that controller.

This overview covers DINO-WM, TD-MPC2, DreamerV3, JEPA, and Cosmos. See [DINO-WM](dino-wm.md) and [TD-MPC2](tdmpc2.md) for implementation and profiling details.

## Architecture versus execution

**Functional categories group components by purpose; they do not specify order. Execution stages describe the operations performed, their order, and their repetition.** A stage calls components, and learned components run their internal layers.

| Term                                | Meaning                                                                  | Example                                                                  |
| ----------------------------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------ |
| **Functional category**       | Organizational label for related roles, not a mandatory network or stage | Action selection contains the actor and planner                          |
| **Component**                 | A module, algorithm, or resource with a particular role                  | Encoder network, planner algorithm, replay buffer                        |
| **Layer / block / operation** | Internal computation of a component                                      | Attention, linear layers, normalization, convolutions                    |
| **Execution stage**           | A phase of computation that calls components and other operations        | Encode observation; roll out futures; score candidates                   |
| **Execution loop**            | Repeated stages                                                          | A planner repeatedly generates, predicts, scores, and refines candidates |

There is no strict `category → stage → component → layer` containment hierarchy. Categories organize components; stages organize **calls** to components. One stage can call components from several categories, and the same component can be reused in several stages.

For example, trajectory scoring can call dynamics, reward, termination, actor, and critic components. An actor-only controller can encode an observation and select an action without calling dynamics for that decision. Neither follows the five categories as a sequential pipeline.

### Vocabulary: LLMs and world models

| Term                                     | Typical decoder-only LLM                                                           | World-model controller                                                        |
| ---------------------------------------- | ---------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| **Functional category**            | Illustrative roles such as input representation and sequence modeling              | The five categories below; likewise an editorial organization                 |
| **Neural module / network / head** | Token embedding, transformer backbone, vocabulary head                             | Encoder, dynamics network, reward head, actor, critic                         |
| **Layer / block**                  | Transformer blocks containing attention, MLPs, normalization, residual connections | Transformer, MLP, convolutional, or recurrent blocks, depending on the module |
| **Algorithm / resource**           | Token sampling, training corpus, KV cache                                          | Planning algorithm, replay buffer, state history                              |
| **Execution stage**                | Prefill, autoregressive decoding                                                   | Observation encoding, rollout, scoring, action selection                      |

| LLM execution stage               | Component calls and operations                                                                   |
| --------------------------------- | ------------------------------------------------------------------------------------------------ |
| **Prefill**                 | Embedding → transformer backbone → vocabulary head where logits are needed; build the KV cache |
| **Autoregressive decoding** | Reuse the same modules for new positions; read/update the cache and sample tokens                |
| **Training**                | Run trainable modules, compute loss, backpropagate, update parameters                            |

The same distinction applies to world models: a dynamics network can contain transformer blocks and be called repeatedly during rollout. The encoder and dynamics can be separate networks, unlike prefill and decoding's shared LLM backbone. This is a vocabulary mapping, not a one-to-one mapping of inference stages. [Llama implementation](https://huggingface.co/docs/transformers/model_doc/llama).

“Component” is broad; **network**, **module**, or **prediction head** is more specific for learned functions. An observation **decoder** maps latents to images or other observations; it is not the same role as an LLM's transformer decoder stack.

## Functional categories

These five categories organize this document; they are not a standard five-stage architecture.

| Category                       | Purpose                                                             | What is required?                                                                                                                                   |
| ------------------------------ | ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Representation**       | Convert observations and history into represented state             | Some representation is needed; a learned encoder and explicit memory are optional when supplied state is sufficient                                 |
| **Dynamics**             | Predict state evolution, conditioned on actions for control         | Required for action-conditioned world-model prediction; not required by a standalone actor or reasoning VLM                                         |
| **Objective**            | Define desirable outcomes and evaluate behavior                     | Required for purposeful control, but can be external or encoded into an actor through training; prediction-only models can omit a control objective |
| **Action selection**     | Choose executable actions through an actor/policy, planner, or both | Required by a complete controller; prediction-only models can omit it                                                                               |
| **Decoder and training** | Produce observations and support learning                           | Observation decoding is optional for latent control; learning resources need not run during frozen inference                                        |

**The narrow latent world-model core is Representation + Dynamics:** encoder, any state estimator / memory, and dynamics model. Broader definitions include reward, ending prediction, or observation decoding. A model using physical state directly can omit the learned encoder.

The **controller** selects actions. Software boundaries can be broader: TD-MPC2's class named `WorldModel` also contains actor and critic networks. These remain distinct functional roles. [Implementation](../../../../../tdmpc2/tdmpc2/common/world_model.py).

## Components and their internal layers

The comparison visual uses ten common components. This catalog also includes conditioning, generation, reasoning, and learning machinery used by the compared families. Components may share a network; not every row requires a separate module.

| Category                             | Component / resource                                                        | Role and connections                                                              | Internal layers / operations                                                                                                     |
| ------------------------------------ | --------------------------------------------------------------------------- | --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| Representation                       | **Encoder**                                                           | Observation → features, feeding state inference or dynamics                      | ViT: patch projection, attention, MLP, normalization, residuals. CNN: convolutions and activations. State input: MLP or identity |
| Representation                       | **State estimator / memory**                                          | Features + history → current state, feeding dynamics and action selection        | Recurrent state updates and posterior heads, or stored history / context without a separate learned memory                       |
| Dynamics                             | **Dynamics model**                                                    | State + action → next state; repeated for imagined trajectories                  | Transformer blocks, MLPs, or recurrent updates and stochastic latent heads                                                       |
| Objective                            | **Reward model / goal cost**                                          | State, action, or predicted outcome + goal → score                               | Learned head, often an MLP; known reward or goal cost can use arithmetic without learned layers                                  |
| Objective                            | **Termination / continuation predictor**                              | State → ending / continuation probability; controls future credit                | Usually a prediction head plus probability conversion; separate from reward                                                      |
| Objective                            | **Value function / critic**                                           | State or state + action → future return; feeds horizon scoring or actor learning | MLP or other backbone and value head; optional ensembles or distributional outputs                                               |
| Action selection                     | **Policy / actor**                                                    | State → action or distribution; supplies proposals or direct execution           | MLP, transformer, or recurrent network; action head, sampling, and output transforms                                             |
| Action selection                     | **Planner**                                                           | State + model + objective → selected action sequence                             | Sampling, model calls, scoring, search updates; no neural layers of its own are required                                         |
| Decoder and training                 | **Decoder / observation predictor**                                   | State → reconstructed / predicted observations                                   | Convolutions, upsampling, residual or transformer blocks; MLP heads for vector observations                                      |
| Decoder and training                 | **Replay buffer / dataset**                                           | Recorded experience → learning samples                                           | Storage, indexing, sequence sampling, batching; no neural layers                                                                 |
| Representation / Dynamics            | **Condition encoders and embeddings**                                 | Supply action, proprioception, task, text, spatial, or time/noise conditions      | Embedding lookup, projections, MLPs, text/control encoders; concatenation, attention, or modulation                              |
| Dynamics                             | **Generative prediction network**                                     | Conditions → future video or other generated modalities                          | Generative backbone and output projections; diffusion / flow / autoregressive sampling runs around the network                   |
| Action selection                     | **Action-generation head / model**                                    | Conditions → numerical action outputs in applicable variants                     | Action projection or generative action network; output decoding and embodiment-specific transforms                               |
| Representation / output / assessment | **Vision-language reasoning network**                                 | Video/text → reasoning, labels, or structured results                            | Vision encoder, language transformer, embeddings, attention, MLPs, normalization, output heads                                   |
| Decoder and training                 | **Target / reference networks**                                       | Supply frozen or slowly updated learning targets                                  | Copies of relevant encoder, predictor, or critic architecture with separate parameters                                           |
| Decoder and training                 | **Loss functions and optimizer**                                      | Predictions / targets → loss → parameter updates                                | Error / likelihood calculation, backpropagation, optimization; not another predictive layer                                      |
| Runtime interfaces                   | **Preprocessing, sampling, output transforms, environment interface** | Prepare inputs, sample outputs, execute actions, maintain runtime state           | Normalization, tokenization, solvers, action scaling, I/O, cache/history updates                                                 |

A **latent state** need not have named physical coordinates. Memory handles information missing from one observation. In stochastic models, observations inform a posterior; imagined transitions use a predictive prior. A recurrent model can implement memory and dynamics together.

LayerNorm normalizes features with learned scale and shift. TD-MPC2's SimNorm instead applies softmax within latent groups. Normalization, action sampling, and output-distribution decoding are operations, not separate planning stages.

Layer implementations: [DINO-WM](../../../../../dino_wm/models/vit.py), [TD-MPC2](../../../../../tdmpc2/tdmpc2/common/layers.py), [DreamerV3](https://arxiv.org/html/2301.04104v2). Exact stacks depend on the model variant.

## Model comparison

![World-model component comparison](world-model-component-atlas.svg)

[Open the full-size component comparison](world-model-component-atlas.svg).

**Columns are models; rows are components.** Encoder is blue, actor purple, and online planner pink across models. Labels retain implementation differences such as DINOv2 versus MLP / CNN. Category brackets indicate purpose, not execution order.

Filled cells mean present; dashed cells optional / variant-specific; white outlined cells external; gray cells absent in the described design. Matching colors mean matching roles, not compatible weights or interfaces.

| Model / family                      | Main design                                                                                                                                                                                                                                                                                                                                                          |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **DINO-WM**                   | DINOv2 encoder + feature/action history + transformer dynamics; goal-feature cost; CEM planner with MPC. No actor or critic required; decoder optional for visualization. DINOv2 alone is the encoder, not the complete world model.[Components](../../../../../dino_wm/models/visual_world_model.py), [Planner](../../../../../dino_wm/planning/cem.py)                                       |
| **TD-MPC2**                   | MLP / CNN encoder + MLP dynamics; learned reward, Q ensemble, optional termination; actor proposals + MPPI planner with MPC. Actor-only mode available; no observation decoder.[Details](tdmpc2.md)                                                                                                                                                                   |
| **DreamerV3**                 | Encoder + recurrent stochastic world model; reward, continuation, and critic support actor learning in imagination. Standard deployment uses state inference + actor without online action search. Reconstruction supports model learning.[Paper](https://arxiv.org/html/2301.04104v2)                                                                                |
| **JEPA / V-JEPA 2-AC**        | Base V-JEPA 2 learns action-free video features. V-JEPA 2-AC adds action-conditioned latent prediction and image-goal planning with MPC; pixel decoding and task rewards are not required for the reported planning setup.[Meta paper](https://ai.meta.com/research/publications/v-jepa-2-self-supervised-video-models-enable-understanding-prediction-and-planning/) |
| **Cosmos Predict / Transfer** | Predict2.5 generates future video; action conditioning needs appropriate post-training. Transfer2.5 generates video from spatial controls. Both decode video; add objective and action selection for a robot controller. Spatial control maps are not robot actions.[Documentation](https://docs.nvidia.com/cosmos/latest/introduction.html)                          |
| **Cosmos Reason**             | Vision-language physical reasoning, not a standalone action-conditioned transition model. Reasoning outputs require an executable action-selection system for physical control.[Documentation](https://docs.nvidia.com/cosmos/latest/introduction.html)                                                                                                               |
| **Cosmos 3**                  | Multimodal prediction, reasoning, and generation; applicable variants generate numerical actions or provide post-trained policies. Modules and embodiment adaptation are variant-specific; do not assume TD-MPC2's reward/critic arrangement.[NVIDIA](https://blogs.nvidia.com/blog/cosmos-3-physical-ai-open-world-foundation-model/)                                |

## Execution stages across model families

These stages cover the compared families' inference paths. Each model uses a subset; implementations can interleave and repeat stages. Loading and compilation are setup work.

### Inference comparison

![World-model inference stages and component calls](world-model-inference.svg)

[Open the full-size inference comparison](world-model-inference.svg).

The component comparison shows **what exists**; this visual shows **what is called in each stage**, using the same colors. A dash means not called in that path, not necessarily absent from the model. For example, Dreamer contains dynamics, reward, and critic networks but does not run online action search during standard deployment.

### Stage catalog

| Execution stage                                   | Components called                                                                    | Purpose / repetition                                                                                  |
| ------------------------------------------------- | ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| **Prepare inputs**                          | Preprocessing, tokenizer, normalization                                              | Prepare images, vectors, text, or control maps                                                        |
| **Encode observations and conditions**      | Encoder; optional condition encoders / embeddings                                    | Encode current observations, goals, actions, tasks, text, or controls as needed                       |
| **Infer or update current state**           | State estimator / memory; posterior network where used                               | Update belief or assemble input history                                                               |
| **Propose candidate actions**               | Planner sampling; optional actor + dynamics                                          | Generate candidate sequences; actor proposals may themselves use imagined rollout                     |
| **Roll out imagined futures**               | Dynamics and action conditioning; stochastic prior where used                        | Repeat transitions over a horizon; Dreamer uses this for actor learning rather than deployment search |
| **Generate video / modalities**             | Generative predictor, conditions, sampling algorithm                                 | Repeat denoising, flow, or autoregressive generation steps as appropriate                             |
| **Evaluate predicted outcomes**             | Reward / goal cost; optional ending predictor, critic, actor, or external assessment | Score trajectories; actor can supply an action for terminal Q                                         |
| **Refine action search**                    | Planner update and repeated rollout / scoring calls                                  | Improve candidates or their sampling distribution                                                     |
| **Generate reasoning / structured outputs** | Reasoning network, output heads, sampling / parsing                                  | Produce text or structured results; text alone is not an executable robot action                      |
| **Select / generate executable actions**    | Actor, planner, or action-generation model                                           | Select actor output, a planned action, or embodiment-adapted generated actions                        |
| **Decode observations**                     | Observation decoder                                                                  | Produce images / video / reconstructed observations where required                                    |
| **Postprocess, execute, refresh**           | Output transforms, environment interface, runtime state; replay if recording         | Execute or emit outputs, obtain new observations, update history                                      |

Rollout and scoring may be interleaved. A pixel-space objective can require observation decoding during scoring. For the sampled planning implementations, see [DINO-WM](../../../../../dino_wm/planning/cem.py) and [TD-MPC2](../../../../../tdmpc2/tdmpc2/tdmpc2.py).

## Planning loop and inference stages

**The planning loop is the repeated computation performed by the planner component**, which belongs to **Action selection**. It spans candidate generation, rollout, scoring, and search-update stages, calling components from several categories. Dynamics, reward, actor, and critic remain separate components; they do not become layers inside the planner.

```text
Functional category: Action selection
  Component: Planner
    Execution: generate candidates → roll out → score → update → repeat
```

The whole loop can be called a coarse “planning stage”; the stage catalog describes it at finer granularity. **Planning is part of inference for a planner-based controller, not a synonym for all inference.**

### Three nested loops in MPC

For sampling-based planners such as CEM and MPPI:

```text
Real control loop: repeat after executing an action
  Encode observation / update current state
  Initialize candidates or search distribution
  Planning loop: repeat search iterations
    Propose candidate action sequences
    Imagined rollout: repeat across the horizon
      Predict state with dynamics
      Evaluate reward / goal cost and optional ending prediction
    Evaluate optional horizon value
    Refine action search from candidate scores
  Select and execute an action
  Obtain a fresh observation
```

The rollout advances **imagined time**. Search improves alternatives from the **same current state**. The outer loop advances **real time**. Reward can be evaluated before or after a transition depending on the model's convention.

**Model predictive control (MPC)** means planning a sequence, executing an initial part, observing again, and replanning. Fixed-weight search changes candidate actions or their distribution, not model parameters. With `K` search iterations and horizon `H`, the main rollout makes roughly `K × H` batched dynamics calls, plus any proposal and state-inference work.

### Without an online planner

**No online planner means no online action-search planning loop.** Other loops can still run:

| Pattern                                | Execution loop                                                                                                                         |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| **Direct actor**                 | Observe → infer state → actor → execute → observe. Dreamer and TD-MPC2 actor-only mode skip candidate search                       |
| **Training-time imagination**    | Dreamer generates trajectories to train actor and critic; this is not deployment planning                                              |
| **Video generation / reasoning** | Repeat denoising, flow steps, or token generation; this does not automatically optimize executable actions against a control objective |

Actor plus online planner is sometimes called a **hybrid controller**: the actor proposes actions and the planner selects them. An actor alone is not MPC.

## Control concepts

A **policy** is an action-selection rule. A **learned policy / actor** is a network trained to produce actions, deterministically or stochastically. An MPC planner also induces a policy, although it is not a learned actor. A **policy prior** supplies action proposals to a planner; it need not be a Bayesian prior over model weights.

**Reward and termination are separate predictions.** Reward scores a transition; termination predicts episode ending, and continuation predicts whether it continues. They affect trajectory scoring differently. A time-limit cutoff is not automatically environment termination.

A **value function / critic** estimates longer-term return: `V(z)` for state value or `Q(z,a)` for state-action value. Terminal Q needs an action, often from the actor. Discount `γ` controls the contribution of future rewards. **Terminal value** means value at the planning horizon, not necessarily the episode ending.

A rollout reuses the dynamics weights at each step. A feedforward MLP can support multi-step rollout without recurrent layers by passing its output state into the next call. An explicitly recurrent belief model is a separate architecture choice.

For example, a pushing controller compares action sequences, predicts their consequences, scores goal progress and optional later value, then executes an action and observes the result before replanning.

## Training

Training updates network weights; planning searches actions. A **learning objective** such as prediction loss is different from a **control objective** such as goal distance. Online learning and online planning are independent choices.

| Training stage                              | Components / operations                                                                                    |
| ------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| **Acquire / sample experience**       | Environment interface, replay / dataset, preprocessing / augmentation                                      |
| **Prepare conditions and targets**    | Encoders, masks, labels, optional target networks; generation noise/time conditions                        |
| **Run predictions**                   | Applicable representation, dynamics / generative model, observation decoder, reward / ending heads         |
| **Imagine training trajectories**     | Dynamics + actor + reward / continuation where needed, as in Dreamer                                       |
| **Evaluate actor / critic targets**   | Actor, critic, target networks, return calculations where used                                             |
| **Compute losses**                    | Prediction, reconstruction, consistency / KL, reward, ending, value, actor, language, or generative losses |
| **Backpropagate / update parameters** | Automatic differentiation and optimizer; frozen / target branches excluded as configured                   |
| **Update learning state**             | Target-network update rules, optimizer state, checkpoints, replay state                                    |

These are optional branches of a training workflow, not a universal sequence. A deployed actor can select actions without evaluating its training reward or critic every time. Dataset and optimizer operations are not neural layers and need not run during frozen inference.

## Replacing components

Shared roles do not imply drop-in checkpoint compatibility. Encoders, dynamics, representations, and action interfaces must agree on dimensions and semantics; replacing learned modules generally requires retraining.

A planner can often be replaced while keeping the model fixed if action and scoring interfaces match. A goal cost may replace a learned reward when the representation supports it. Removing a critic can require longer rollouts or different scoring; removing a planner changes the action-selection rule.

Actors generally require fewer model calls per decision. Planners spend computation adapting actions to the current state and objective. Both can inherit model errors; prediction quality alone does not guarantee good control or transfer to new tasks.
