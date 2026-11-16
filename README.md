# hwwm-characterization

This setup runs **PushT with DINO-WM** and **cheetah-run with TD-MPC2** on Delta.
PushT trains from the official `pusht_noise` demonstrations. TD-MPC2 trains
online in DMControl and collects its own experience; cheetah needs no dataset archive.

An additional **Meta-World ReachV3 + DINO-WM** development workflow is available
in [docs/reach-v3.md](docs/reach-v3.md). It provides CPU software rendering,
trajectory collection, training configuration, and live CEM/MPC planning.
Its CPU wrappers disable CUDA and do not submit scheduler jobs. ReachV3 dependencies
live in a separate environment; the PushT/cheetah environments stay unchanged.
The [ReachV3 learning pilot](docs/reach-v3-learning.md) adds prediction baselines,
cached-feature training, and a separately reviewed five-minute GPU job preset.
The bounded continuation adds motion/action diagnostics, allocated GPU planning,
matched controller baselines, and a predictor kernel profile. Its separate
launcher defaults to dry run and caps one GPU at ten minutes.
See [initial ReachV3 results](docs/reach-v3-results.md) for the observed learned
reach, validation limits, measured stage/kernel breakdown, and accounting.

The [Reach parameter sweep](docs/reach-sweep.md) prepares CPU-only preflight,
a nine-cell samples/iterations grid matching the PushT experiment, stage timings,
power/energy analysis, and CSV output for future bounded GPU profiling. Setup does not submit a job or run GPU inference.

## Reach-v3 characterization results

The collected **Reach-v3 / DINO-WM A100 results** are published in
[`reach_results/`](reach_results/README.md): the reviewed report, figures, tables,
raw measurements, profiler artifacts, provenance, and presentation notes.
The results explicitly identify the failed hardware-counter capture and other
unmeasured portions of the characterization plan.

## Setup

```bash
cd /u/tandreas/hwwm-characterization
module load miniforge3-python
./scripts/setup.sh
./scripts/check.sh
```

The setup initializes the pinned submodules and creates separate Conda prefixes
in `.venv/dino` (Python 3.9, Torch 2.3.0) and `.venv/tdmpc2` (Python 3.11,
Torch 2.7.1). Dependency lists in `environments/` select the packages needed for
these tasks from the upstream environments; `.lock.txt` constraints record the
installed versions, including transitive dependencies. They do not install the unrelated
Meta-World, ManiSkill, or deformable-environment stacks.

`patches/dinov2-pin.patch` pins DINO-WM's Torch Hub source to DINOv2 commit
`85a24602099d397264d5b30461ad7f3bfd726ca1` (October 2024). Current DINOv2 main
uses annotations incompatible with Python 3.9. Setup applies this patch to the
DINO-WM submodule; `DINOV2_HUB_REPO` can override it. The patch is intentionally
visible as a local submodule modification.

Decord's published 0.6.0 wheel embeds an incorrect Python 3.6 metadata tag even
though its filename declares Python 3 support. `check-deps.py` permits only that
specific `pip check` warning after a successful import; `check.sh` also verifies
actual video decoding. All other dependency-check failures remain fatal.

PushT comes from the [official DINO-WM OSF project](https://osf.io/bmw48/),
[dataset archive](https://osf.io/download/k2d8w/) (2.8 GB compressed, 7.4 GB
extracted). The expected layout is `data/pusht_noise/{train,val}/`, with
states, actions, velocities, sequence lengths, and `obses/episode_*.mp4`.
Set `DATASET_DIR` before setup or launch to use another data directory.
Pretrained DINOv2 and VGG/LPIPS assets are cached in `data/torch` so jobs can
reuse them. Setup downloads these assets on a network-enabled node.

## Quick checks for a 10-GPU-hour budget

To confirm that each GPU training pipeline works, use:

```bash
./scripts/submit-check.sh pusht
./scripts/submit-check.sh cheetah
```

Each is a batch job with one GPU, two CPUs, 16 GB RAM, and a hard three-minute
limit. Running each once uses at most six allocated GPU minutes (0.1 GPU hours,
1% of a 10-GPU-hour budget). Jobs exit sooner when their checks finish; queue
waiting does not allocate a GPU. These launchers do not submit full training.

PushT loads real video data and runs one model forward/backward/optimizer update
with one trajectory per split and a batch size of two. Cheetah steps the real
environment, samples a replay batch, updates the model once, and plans an action.
These checks retain the normal model architectures but use small test batches.
Checkpoint saving and full validation are skipped to keep the checks brief.

Read `logs/slurm/hwwm-check-<task>-<jobid>.out` for `update passed`. A scheduler
`COMPLETED` status with exit code `0:0` confirms the check finished. A timeout
means startup/checking exceeded the limit, not that the model necessarily failed.
The three-minute limit is a cap; successful completion on GPU remains unmeasured.
The CPU-only `./scripts/check.sh` can also verify data loading and simulation
without spending any GPU allocation.

## Small runs for a 10-GPU-hour budget

Use these batch presets for initial characterization:

```bash
./scripts/submit-small.sh pusht
./scripts/submit-small.sh cheetah
```

Each submission has a hard ten-minute wall-time limit, one GPU, four CPUs,
and 32 GB RAM. One submission of each uses at most 20 allocated GPU minutes
(0.333 GPU hours, about 3.3% of a 10-GPU-hour budget). Repeated submissions
consume additional allocation; these scripts do not track your account balance.
The small launcher fixes the time limit at ten minutes even if `JOB_TIME` is set.

PushT trains for one epoch on ten trajectories per split, with batch size 16
and two data-loader workers. Cheetah runs 3,000 steps, uses a 5M model and the
normal training batch size, evaluates one episode, and disables video saving
and compilation. Cheetah starts learning at 2,500 seed steps and performs its
upstream seed-data pretraining there, so the budget includes real updates.
These runs exercise the training pipeline; they are not convergence experiments.

The scheduler can stop an unfinished run at the time limit. DINO-WM saves at
epoch boundaries and TD-MPC2 saves at normal completion, so a timed-out trial
may not produce a checkpoint. Logs still show its progress and timing.
Full-budget commands under Training below do not use these small presets.

## Training

Submit one GPU job per experiment:

```bash
./scripts/submit.sh pusht
./scripts/submit.sh cheetah steps=1000000
```

The scripts default to account `bikd-delta-gpu`, partition `gpuA100x4`, one GPU,
eight CPUs, 64 GB RAM, and a 24-hour wall-time limit. The submitters export `HWWM_ROOT` so copied Slurm scripts find the repository
and its environments. These are batch jobs;
interactive partitions are rejected even when supplied via `SLURM_PARTITION`.
The wall-time limit is a cap, not an estimate of training time. Override using `SLURM_ACCOUNT`,
`SLURM_PARTITION`, `JOB_MEMORY`, `JOB_CPUS`, and `JOB_TIME`, for example:

```bash
JOB_TIME=02:00:00 ./scripts/submit.sh cheetah steps=100000 compile=false
```

Both accept trailing Hydra overrides. PushT uses upstream defaults of 100 epochs,
batch size 32, frame skip 5, and three history frames. TD-MPC2 uses a 5M model,
state observations, and upstream training defaults except disabled W&B.
Use `obs=rgb` to train TD-MPC2 from pixels. W&B is disabled by default for both;
set `WANDB_MODE=online` for DINO-WM, or pass `enable_wandb=true` and the upstream
W&B project/entity options for TD-MPC2 to enable it.

On an allocated GPU node, run directly:

```bash
./scripts/run-pusht.sh
./scripts/run-cheetah.sh steps=1000000
```

Use single runs with these wrappers; DINO-WM's upstream Hydra multirun launcher
contains H100-specific Slurm settings. The wrappers submit through `sbatch`
without relying on that launcher.

## Validation and outputs

`./scripts/check.sh` checks dependencies, composes both training configurations,
loads actual PushT video samples, and steps the cheetah environment on CPU.
For a brief GPU test that updates both models once:

```bash
mkdir -p logs/slurm
sbatch --account=bikd-delta-gpu --partition=gpuA100x4 --gpus-per-node=1 \
  --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --time=00:15:00 \
  --output=logs/slurm/smoke-%j.out scripts/smoke.sh
```

The GPU test uses one PushT trajectory per split and batch size two, then tests
TD-MPC2 simulation, replay sampling, learning, and planning with reduced planning
samples. It does not launch full training. TD-MPC2's normal trainer seeds its
replay buffer before learning; tiny `steps` values below `seed_steps` only collect
experience and evaluate, which is why the smoke test explicitly calls an update.

DINO-WM writes models under `outputs/<date>/<time>/checkpoints/`, TD-MPC2 writes
under `tdmpc2/tdmpc2/logs/cheetah-run/<seed>/<exp_name>/`, and scheduler logs go to
`logs/slurm/`. Data, environments, caches, and outputs are ignored by Git.

## Workload and runtime planning

The downloaded training split contains 18,685 trajectories. With frame skip 5,
four frames per sample, and batch size 32, the current loader constructs
1,981,721 training slices, or 61,929 batches per epoch. The 100-epoch default
therefore requires 6,192,900 training batches plus validation and checkpointing.
At an illustrative one second per batch, one epoch takes about 17.2 hours and
100 epochs about 71.7 days. This is a calculation, not a measured A100 benchmark;
video decoding and shared storage can change throughput substantially.

TD-MPC2 defaults to 10 million environment steps; the documented example passes
`steps=1000000`. At an illustrative 20 steps per second, these take about
5.8 days and 13.9 hours respectively, excluding startup/evaluation overhead.
Measure a short batch run before choosing a full budget. Queue time is separate.

For smaller initial batch runs, with explicit training budgets:

```bash
JOB_TIME=02:00:00 ./scripts/submit.sh pusht training.epochs=1 env.dataset.n_rollout=100
JOB_TIME=02:00:00 ./scripts/submit.sh cheetah steps=10000
```

These are small trial budgets, not equivalent to full training. A wall-time
limit can terminate an unfinished job. The previous GPU smoke job 22667170 was
cancelled before it started, so it provided no timing measurements.
