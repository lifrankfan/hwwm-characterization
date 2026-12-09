# DINO-WM on Meta-World ReachV3

This integration provides RGB trajectory collection, a DINO-WM trajectory loader,
a direct training configuration, and a live CEM/MPC runner for `reach-v3`.
All new wrappers hide CUDA devices. Rendering uses Mesa's CPU software renderer.
There are no scheduler submission commands in this workflow.

For the next learning stage, see [the bounded learning pilot](reach-v3-learning.md).
It adds frozen-feature caching and prediction validation. Its separate GPU pilot
launcher defaults to dry-run; submitting it explicitly consumes allocation.

## Environments

The existing `.venv/dino` environment (Python 3.9, Torch 2.3) trains the dynamics
model. Its existing PushT dependencies are unchanged. Reach trajectories do not
require importing Meta-World into that environment.

The new `.venv/reach` environment (Python 3.11) runs Meta-World 3.1.1,
Gymnasium 1.1.1, and MuJoCo 3.3.0. It is an isolated venv that inherits the
existing `.venv/tdmpc2` packages and installs Reach-specific overrides locally;
setup does not modify `.venv/tdmpc2`. It uses inherited Torch 2.7.1 and compatible
Torchvision 0.22.1 for checkpoint inference. Keep the base environment installed.
`environments/reach-v3.txt` pins the direct dependencies.

From the repository root:

```bash
./scripts/setup-reach.sh
./scripts/reach-v3.sh check --steps 100 --image-size 64
./scripts/run-reach.sh --cfg job
```

The expert check requires software rendering and a successful expert trajectory.
It prints the renderer name, expected to contain `llvmpipe` or `softpipe`.
The final command only prints the training configuration.

CPU rendering selects the Mesa EGL vendor using
`/usr/share/glvnd/egl_vendor.d/50_mesa.json`, `LIBGL_ALWAYS_SOFTWARE=1`, and
`EGL_PLATFORM=surfaceless`. Set `REACH_MESA_VENDOR_JSON` if the JSON file is
installed elsewhere. The NVIDIA EGL vendor is excluded. A missing software
backend is an error rather than a reason to request a GPU.

## Collect a small development dataset

```bash
./scripts/reach-v3.sh collect \
  --output data/reach-v3 \
  --train-episodes 3 --val-episodes 1 \
  --steps 100 --image-size 224 --policy mixed
```

This is a pipeline-development dataset, not enough to establish task competence.
`mixed` cycles between expert, perturbed-expert, and random policies. Increase
episode counts deliberately after inspecting coverage and collection cost.
Camera, resolution, seed, policy, and simulator versions are stored in metadata.
Collection refuses to overwrite a nonempty directory.

The layout is:

```text
data/reach-v3/
  metadata.json
  stats.npz
  train/episode_00000.npz
  val/episode_00000.npz
```

Each episode stores **N controls and N+1 observations**:

- `visual`: uint8 RGB images, `(N+1, H, W, 3)`.
- `proprio`: hand XYZ and gripper opening, `(N+1, 4)`.
- `state`: full benchmark observations, retained for diagnostics.
- `action`: bounded `(N, 4)` controls, applied between adjacent observations.
- `reward`, `success`, `terminated`, `truncated`: one value per transition.
- `seed` and `policy`: collection metadata.

The full benchmark state includes privileged target coordinates. It is never
passed to the world model as proprioception. Only the first four measured robot
components enter the model. Expert collection may use the full state.

Training/validation episodes have disjoint seeds. Normalization statistics use
training observations only. Actions retain identity scaling because Meta-World
already bounds them to `[-1, 1]`; this also avoids zero gripper variance in
expert-only data. The loader adds one final action placeholder to satisfy the
upstream training API. That placeholder is excluded from source inputs and is
not recorded as a real transition.

Initial support deliberately requires `frameskip=1`, `num_pred=1`. Unsupported
frameskip settings fail explicitly. Collect at least eight transitions per
episode for the default history and the upstream open-loop validator.

## Train directly on CPU

```bash
./scripts/run-reach.sh training.epochs=1
```

The defaults are frozen DINOv2, the original six-layer dynamics predictor,
history length three, batch size two, and no image decoder. Action/proprioception
embeddings and dynamics are trained. Image decoding is unnecessary for latent
planning. Full CPU training can be slow; this command is not a convergence claim.

The wrapper uses `.venv/dino`, disables W&B networking and CUDA, selects a basic
Hydra launcher, and disables automatic planning-job submission. It rejects
multirun and scheduler-launcher overrides. It never calls `sbatch`, `srun`, or
`salloc`. New outputs go under `outputs/reach-v3/<date>/<time>/`.

An existing DINOv2 cache is reused through `data/torch`. If it is missing,
DINOv2's normal Torch Hub initialization needs network access for pretrained
assets; it does not need a GPU allocation.

Do not pass this ReachV3 configuration to the existing `submit.sh` scripts.
Those scripts remain dedicated to the previous PushT/cheetah workflows and
request GPUs. Reach GPU pilots use separate, explicitly budgeted launchers
described in `reach-v3-learning.md`.

## Plan with a ReachV3 checkpoint on CPU

```bash
./scripts/reach-v3.sh plan \
  --checkpoint outputs/reach-v3/DATE/TIME/checkpoints/model_latest.pth \
  --episodes 1 --max-steps 30 \
  --horizon 5 --execute 1 \
  --samples 16 --topk 4 --iterations 2 \
  --output outputs/reach-v3-development-eval.json
```

The runner loads the adjacent `hydra.yaml`; `--config` can specify another path.
Use `--data-path` if the collected dataset moved. It uses camera/resolution and
normalization metadata from the training dataset.

For each development episode, a second environment with the same seed produces
a successful goal observation using the expert. A separate live environment
retains the original start. Initial benchmark states must match exactly within
tolerance. The controller receives the goal RGB image and goal proprioception,
not the target coordinates or expert actions.

CEM searches bounded future action sequences while historical actions remain
fixed. The learned DINO-WM `rollout` method predicts candidate outcomes. The
objective combines visual-feature MSE and weighted proprioceptive-feature MSE
(`--alpha`, default 1). It executes a short prefix, incorporates live feedback,
and replans. CEM performs no simulator evaluations inside its search loop.

Success is accumulated from `info['success']` at any episode step. Results record
success, action count, planning-call count, and separately scoped CPU timings.
This paired-goal setup is a **development evaluation**, not the official MT1
50-goal protocol or evidence of held-out-goal benchmark performance.

## GPU planning

GPU planning uses `scripts/reach-gpu.sh plan --device cuda` with the same planning
arguments, **inside an allocated Slurm GPU job**. The original `reach-v3.sh`
remains CPU-only. The GPU wrapper keeps MuJoCo rendering on Mesa software while
exposing the allocated GPU to PyTorch. It never submits a scheduler job.
CUDA stage timings synchronize at timing boundaries and therefore include
instrumentation overhead. Reports include hardware/framework versions, peak
allocated PyTorch GPU memory, executed controls, and measured hand trajectories.
The optional `--wall-seconds` soft deadline marks incomplete evaluations; compare
controllers only on matching completed seeds and action budgets.

## Components, stages, and execution loops

Representation, dynamics, objective, and action selection are functional roles,
not four sequential execution stages. DINOv2, action/proprioception embeddings,
the transformer predictor, the goal-distance calculation, and CEM are components.
Encoding, rolling out, scoring, and refitting are stages that call them.

There are three nested loops: imagined rollout advances predicted future time;
CEM iterations refine candidate actions from the same history; MPC executes a
prefix and advances real environment time. Planning changes actions, while
training changes network parameters. No actor, critic, learned reward, or image
decoder is required for this controller.

The supplied `/u/tandreas/dino-wm.md` describes a separate PushT inference
benchmark. Its action width 2, frameskip 5, chunk width 10, fixed fixture, CUDA
transfers, and lack of environment stepping do not describe this ReachV3 runner.
Reach uses four bounded controls with frameskip 1. The training configuration
defaults to three history frames; the one-update smoke checkpoint uses one.
The predictor consumes 196 patch tokens per available history frame, with 404
feature channels under the default embeddings.

Here `--horizon F` means **F future controls**. With `M` observed history frames,
the runner prepends `M-1` known historical controls and passes `M-1+F` controls
to upstream rollout. That produces `F` predictor calls per CEM iteration and
`iterations * F` calls per search. The PushT guide calls the total chunk count
`H` and reports `H-M+1` predictor calls. These horizon parameters have different
meanings; do not copy their numerical values as if their costs were identical.

## Stage-level CPU timings

Coarse timings are emitted for every planning run. Add `--profile-stages` for
the inner CEM stages and actual encoder/predictor calls inside rollout:

```bash
./scripts/reach-v3.sh plan \
  --checkpoint outputs/reach-v3-cpu-smoke-pd1bvwp2/checkpoints/model_latest.pth \
  --samples 4 --topk 2 --iterations 1 --horizon 2 --max-steps 2 \
  --profile-stages --output outputs/reach-v3-stage-profile.json
```

Use a new output filename for another run; existing files are not overwritten.
The example uses an existing smoke checkpoint, not a trained controller. It
executes two live controls using CPU only; it submits no scheduler job.

| JSON field / stage | Timing boundary |
|---|---|
| `setup_seconds` | Model/config/data loading, transform preparation, and CPU runtime setup, once per run |
| `goal_fixture_generation` | Expert produces a matching goal in a separate simulator; development-fixture preparation, outside control cycles |
| `environment_initialization`, `environment_reset` | Create/reset the live simulator and obtain its initial rendered observation |
| `goal_preprocessing`, `goal_encoding` | Prepare and encode the fixed goal once per episode |
| `observation_preprocessing` | Transform/normalize the current history once per control cycle |
| `cem_search` / `mean_planning_seconds` | Action search only; same boundary as the previous reported planning latency |
| `environment_step`, `observation_rendering` | Step the live environment and obtain the next RGB/proprioceptive observation; one call per executed control |
| `control_cycle` / `mean_control_cycle_seconds` | Current-history preprocessing, search, action execution, rendering, and history updates |
| `episode_wall_seconds` | Goal-fixture preparation, environment setup, goal encoding, all control cycles, cleanup, and timing aggregation; excludes model/data loading |
| `run_wall_seconds` | Setup and all episodes, including per-episode console output; excludes writing/printing the final report |

With detailed profiling enabled, `cem_search` contains candidate preparation,
sampling, `candidate_rollout`, goal scoring, elite selection/distribution update,
and action return. `candidate_rollout` contains `encode_observation`,
`encode_actions`, and `predict_window`; observation encoding also contains
`encode_proprioception`. Predictor timing includes token reshaping and the
transformer call. These are measurements of the real call path, not independent
synthetic stage benchmarks. No simulation or rendering runs inside CEM.

Each episode contains `timings.stages`. Every stage reports `calls`,
`total_seconds` (inclusive), `self_seconds` (excluding instrumented child calls),
`mean_seconds`, `p50_seconds`, and `p95_seconds`. **Do not sum inclusive parent
and child times.** Self time includes work not instrumented at a finer level;
it is not just Python overhead. Goal/environment setup stages are separate
roots and do not belong to `control_cycle`.

The report also records samples, search iterations, the future horizon, executed
prefix length, checkpoint predictor depth, maximum history, precision, and the
actual `history_frames_per_call`. History grows from one frame to the checkpoint
limit, so early control cycles can have less work than later cycles.

All timings use CPU `time.perf_counter`. There is no warm-up exclusion; early
calls, rendering initialization, and instrumentation can affect the results.
The report does not estimate GPU time, GPU memory traffic, arithmetic intensity,
or roofline ceilings. Use the timings to identify expensive stages before any
separately authorized GPU profiling. Existing GPU benchmark commands in the
reference documents are not part of this CPU workflow.

## CPU regression and model checks

```bash
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python scripts/test-reach-v3.py
```

The tests cover transition/frame alignment, corrupt data rejection, unsupported
frameskip, causal predictor masking on CPU, fixed historical controls, and
bounded candidate controls. They also run in `.venv/dino`.

For a tiny real-data/model compatibility check, use a separate smoke directory:

```bash
./scripts/reach-v3.sh collect \
  --output data/reach-v3-smoke \
  --train-episodes 2 --val-episodes 1 \
  --steps 8 --image-size 64 --policy expert
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 \
  .venv/dino/bin/python scripts/check-reach-model.py
```

If `data/reach-v3-smoke` already exists, reuse it rather than collecting over it.
The model check uses cached real DINOv2 and the original predictor depth, with
one history frame and one sample to keep CPU memory/time small. It checks one
forward/backward/optimizer update, frozen encoder gradients, and a latent
rollout, then writes a clearly marked one-update checkpoint under
`outputs/reach-v3-cpu-smoke-*`. **That checkpoint is not a trained reaching
policy.** It is useful for testing checkpoint loading and the live loop.

## Implementation files

- `dino_wm/datasets/reach_v3_dset.py`: simulator-independent trajectory loader.
- `dino_wm/conf/env/reach_v3.yaml`: dataset wiring.
- `dino_wm/conf/train_reach.yaml`: direct training defaults.
- `dino_wm/models/vit.py`: attention masks are buffers that follow the model's device.
- `scripts/reach_env.py`: current Meta-World API and matched goals.
- `scripts/reach_planning.py`: checkpoint loading and live CEM.
- `scripts/reach_timing.py`: nested CPU timings and temporary model-call instrumentation.
- `scripts/reach-v3.py`: expert checks, collection, and development evaluation.

Model competence still needs a larger coverage dataset, task-specific training,
one-step/multi-step prediction validation, and evaluation with a chosen budget.

## Validation performed during implementation

All checks used CPU only, with no GPU requests or scheduler submissions:

- Expert policy succeeded within a 100-step check; renderer reported Mesa llvmpipe.
- Collected two training episodes and one validation episode with eight transitions each.
- Ten regression tests passed under both the Python 3.9 DINO environment and the
  Python 3.11 Reach environment.
- Real DINOv2 plus the six-layer predictor completed one backward/optimizer update
  and a latent rollout, using one history frame for the smoke check.
- The native trainer completed one tiny epoch, validation, and checkpoint saving
  with a one-layer predictor and one history frame.
- A Python 3.9 smoke checkpoint loaded in the Python 3.11 planning environment;
  two CEM/MPC calls executed two live actions. This did not achieve reaching success
  and is only a compatibility check.
- Shell syntax, Python compilation, configuration composition, and dependency
  checks passed. The training wrapper rejected multirun.
- Stage-profiling checks counted four predictor calls across two searches with
  future horizon two, and recorded 21 timing stages in a real CPU control run.
  A separate three-history-frame regression verifies five predictor calls per
  iteration for future horizon five, and identical selected actions with and
  without timing instrumentation. Nested self times avoid double counting.

The stage-timing smoke report from this implementation check is
`outputs/reach-v3-stage-profile-KzlXyA/report.json`; it uses the existing one-update
smoke checkpoint and is not a benchmark of trained-controller performance.

References: [Meta-World expert policies](https://metaworld.farama.org/benchmark/expert_trajectories/),
[action space](https://metaworld.farama.org/benchmark/action_space/),
[evaluation](https://metaworld.farama.org/evaluation/evaluation/),
[DINO-WM](https://dino-wm.github.io/).
