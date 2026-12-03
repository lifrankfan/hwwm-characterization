# ReachV3 learning pilot and semester GPU budget

The integration is running. This workflow starts measuring whether the dynamics
actually learn ReachV3, while preserving a semester budget of 10 GPU-hours.
The initial CPU preparation/checks used the existing dataset. After explicit
user approval, one bounded GPU pilot completed successfully; its results and
actual allocated GPU time are recorded below.

## What has been prepared

- A dataset audit checks image/action alignment, finite controls, policy coverage,
  and duplicate seeds within/across splits. It hashes every episode and the
  normalization statistics to identify the exact training data.
- A resumable feature cache computes frozen DINOv2 patch features once. Action
  and proprioception embeddings remain trainable and are not cached.
- A bounded trainer uses the native feature-prediction loss, excluding action
  channels from targets. It trains the original six-layer predictor with three
  history frames and saves optimizer/sampler states for resumption.
- Held-out validation measures visual-feature MSE at horizons 1, 3, and 5,
  compared with a persistence baseline: predict the last observed features do
  not change. Validation never uses future observations as model inputs.
- A separate random-action controller supplies a reaching-success baseline.

The cached training path has the same frozen features and prediction loss as
the original model. Regression tests compare losses, parameter gradients, and
multi-step outputs with native DINO-WM. This path accelerates learning; it is
**not an end-to-end profiling workload**, because image encoding is moved to a
separate preparation stage. Gradient clipping at norm 1 is used in the pilot.

## First CPU preparation checks

The existing `data/reach-v3` dataset has 3 training episodes (300 transitions)
and 1 validation episode (100 transitions). It is retained unchanged.

```bash
./scripts/reach-learn.sh audit --data-path data/reach-v3 \
  --output outputs/reach-v3-learning-start/dataset-audit.json
./scripts/reach-learn.sh cache --data-path data/reach-v3 \
  --cache data/reach-v3-learning-start-features --resume
```

The cache manifest records the dataset fingerprint, encoder configuration,
source revision, preprocessing, feature shapes, and individual feature-file
hashes. Resuming verifies that they still match. A partial cache cannot be used
for training. A completed collection resumed with identical settings leaves its
episode/statistics hashes unchanged.

For a short two-thread CPU check:

```bash
./scripts/reach-learn.sh train \
  --cache data/reach-v3-learning-start-features \
  --output outputs/reach-v3-learning-start/model \
  --history 3 --batch-size 1 --max-steps 5 --train-seconds 20 \
  --save-every 2 --validation-windows 1 --threads 2
```

Use `--resume` for an existing training directory and keep seed, learning rate,
history, and batch size unchanged. `--max-steps` is the total checkpoint update
target, not an additional number of updates. `--train-seconds` bounds the update
loop; model setup, checkpoint writes after the loop, and held-out validation add
wall time. A scheduler wall-time limit is the overall job cap.

Longer data collection/training belongs on allocated compute resources.
The currently visible scheduler associations expose only the GPU allocation;
the `noalloc` CPU account rejected a scheduling dry run. No CPU allocation is
available for a sustained CPU pilot.

## Five-minute GPU pilot configuration

`scripts/submit-reach-pilot.sh` defaults to **dry-run only**:

```bash
./scripts/submit-reach-pilot.sh --dry-run
```

It prints the exact job request without calling Slurm. The bounded job configuration is:

| Resource / bound | Requested value |
|---|---|
| Account | `bikd-delta-gpu` |
| Partition | `gpuA100x4` |
| GPUs | 1 A100 |
| CPU / memory | 4 CPUs, 24 GB |
| Overall wall-time cap | 5 minutes |
| Nominal maximum GPU usage from that cap | 5/60 = 0.0833 GPU-hours |
| Share of a 10-GPU-hour semester budget | About 0.83% |
| Training loop | At most 2,000 total updates and 120 seconds |
| Checkpoint interval | Every 25 updates, plus start/end |

Queue waiting does not allocate a GPU. The complete allocated job duration,
including CPU collection and preprocessing, counts toward the cap. The request
uses the normal A100 partition; it requests no interactive or multiple-GPU run.

The worker performs these sequential stages:

1. Collect a **new**, separately versioned dataset at `data/reach-v3-pilot-v1`:
   12 training and 6 validation episodes, 64 transitions each, seeds 1000–1017,
   RGB 224, mixed expert/noisy-expert/random policies. This is 768 training and
   384 validation transitions. Collection uses CPU software rendering.
2. Audit split separation, coverage, and data integrity.
3. Cache the frozen visual encoder's features, using the allocated GPU for this
   neural computation. Existing compatible feature files are reused on resume.
4. Train the six-layer dynamics model on GPU, using cached visual features and
   trainable action/proprioception embeddings.
5. Compare held-out one/multi-step predictions before and after training and
   against persistence. Save the full report and native-compatible checkpoints.

This is a small learning experiment, not a convergence guarantee. A timeout may
leave only completed collection/cache stages or a partial checkpoint. Resumable
artifacts preserve finished work, but **another submission spends additional
allocation**. The worker does not automatically resubmit or start evaluation jobs.

Submitting is a distinct budget-consuming action:

```bash
# Run only when you intend to spend this bounded GPU allocation.
./scripts/submit-reach-pilot.sh --submit
```

The launcher rejects duplicate queued/running `reach-pilot` jobs. It does not
claim to track the remaining semester balance or GPU use by other experiments.
Check the actual scheduler elapsed time after completion; do not substitute
training-loop time for billed job duration. Do not expand budgets before reviewing
the pilot's prediction improvement and persistence comparison.

## Completed pilot: job 22951905

Slurm recorded `COMPLETED`, exit `0:0`, on one A100 with **242 seconds** of
allocated time (4 minutes 2 seconds): **0.06722 allocated GPU-hours**, about
**0.672% of a 10-GPU-hour budget**. This is this job's physical GPU time, not a
claim about the remaining account balance or scheduler billing units.

All 12 training and 6 validation episodes were collected and audited. Frozen
DINO features were cached on CUDA. The dynamics model completed **1,634 updates**
before its 120-second training-loop limit. Both saved checkpoints load on CPU
with finite parameters and the expected dataset fingerprint.

| Forecast horizon | Before-training MSE | After-training MSE | Persistence MSE |
|---|---:|---:|---:|
| 1 | 2.364318 | 0.257002 | 0.055636 |
| 3 | 5.536255 | 0.320478 | 0.131155 |
| 5 | 6.383718 | 0.379207 | 0.220916 |

Error improved at all measured horizons, but persistence still wins. Closed-loop
reaching success was not measured. Review these errors and data coverage before
allocating more training time. No additional GPU job was submitted.

See `outputs/reach-v3-pilot-v1/summary.md`, `completion.json`,
`scheduler-accounting.txt`, and `model/training-report.json` for the result record.
The best/latest checkpoints are in `outputs/reach-v3-pilot-v1/model/checkpoints/`.

## Bounded continuation after the first pilot

The user authorized **up to ten additional GPU minutes** for diagnostics,
continued training, reaching evaluation, and characterization. Job `22952138`
was submitted with one A100 and a ten-minute hard cap. While pending, its eligible
partitions were expanded to A100/A40 (`gpuA100x4,gpuA40x4`), retaining the same
job ID, one GPU, and ten-minute cap. The observed A40 GPU billing weight is 500,
versus 1000 on A100. Hardware metadata distinguishes results from these devices.
This change submitted no second job. Its request record is
`outputs/reach-v3-continuation-v1/submissions.jsonl`; inspect Slurm and the
completion record for its current/final state. Queue waiting is not allocated
GPU time. No additional submission is automatic.

The continuation preserves `outputs/reach-v3-pilot-v1/model` and copies its
checkpoints/config into `outputs/reach-v3-continuation-v1/model`. It reuses the
existing 12/6 episode split and full DINO feature cache. The worker performs:

1. Held-out diagnostics before training: visual errors on the quarter of patches
   with most measured feature motion versus the rest, action-zeroing/negation
   sensitivity with history actions fixed, and teacher-forced one-step errors
   versus autoregressive forecasting. Future frames are used only for offline
   measurements. Sensitivity does not establish correct counterfactual dynamics.
2. Resume the native six-layer predictor and trainable embeddings for at most
   240 seconds of updates, preserving optimizer and RNG states. Save every
   100 updates and validate using the same 12 fixed development segments.
3. Repeat diagnostics and capture one warmed predictor forward call with the
   Torch CPU/CUDA profiler, including matrix-operation shapes and kernel names.
4. Run expert and random baselines on seeds 10000–10002, up to 100 actions each.
5. Run live GPU CEM/MPC on the same seeds/action limits: 16 candidate sequences,
   two CEM iterations, five future controls, and one executed action per replan.
   A soft deadline preserves the overall budget; unfinished evaluations are
   explicitly marked. Restrict controller comparisons to completed common seeds.

The worker has a 570-second internal deadline and the scheduler a 600-second
hard limit. Failed stages are logged; it does not resubmit. Its launcher defaults
to dry run and refuses another submission if the request ledger already exists.
The original pilot's allocated GPU time is separate from this additional cap.

Artifacts under `outputs/reach-v3-continuation-v1` include `workflow.json`, each
stage's log, `diagnostics-before.json`, `diagnostics-after.json`,
`model/training-report.json`, controller reports, and `kernel-profile/`.
`cpu-plan-preflight.json` is a one-action CPU compatibility check, not the
100-action reaching evaluation.

A lightweight **CPU-only, three-hour monitor** reads accounting/results every
30 seconds and refreshes `summary.md`, `completion.json`, and
`scheduler-accounting.txt`. It never runs neural models or submits jobs.
Its PID/state are in `watcher-status.json`; `watcher.log` records transitions or
errors. After Slurm reports a terminal state, the monitor refreshes twice more
over a minute to allow new shared-filesystem artifacts to become visible, then
stops. If its
three-hour deadline expires first, it records `watcher-expired.json` and leaves
the scheduled job unchanged. Refresh the report manually without GPU use:

```bash
.venv/dino/bin/python scripts/report-reach-continuation.py
```

Reports are snapshots, with a generation timestamp. A pending job has no
allocated GPU usage, and absent evaluation artifacts are explicitly identified.
The report excludes deadline-limited trials from matched controller comparisons.
The job also writes its own result summary on exit, independently of the login
monitor; that initial accounting snapshot is taken before Slurm exits the job.
The monitor refreshes the final scheduler elapsed time afterward. If the monitor
disconnects, the manual report command above performs the same refresh.

For a small CPU diagnostic without GPU use:

```bash
./scripts/reach-learn.sh diagnose \
  --cache data/reach-v3-pilot-v1-features \
  --checkpoint outputs/reach-v3-pilot-v1/model/checkpoints/model_best.pth \
  --max-episodes 1 --validation-windows 1 \
  --output outputs/reach-v3-diagnostic-example.json
```

The kernel profile covers **one cached-feature predictor call**, not image
encoding, backpropagation, or the complete controller. The frozen-feature
trainer/profiler uses Torch 2.3; live GPU planning uses the isolated Reach
environment's Torch 2.7. Reports retain versions so results from these scopes
are not silently combined. CUDA stage timing synchronizes at boundaries and
therefore changes overhead. It is an initial characterization, not a production
latency or roofline result. Hardware memory traffic and appropriate compute and
bandwidth ceilings are still required for measured arithmetic intensity.

## Inspect learning results

The completed continuation and goal-margin recheck are documented in
[`reach-v3-results.md`](reach-v3-results.md). They used **9 minutes 18 seconds**
of additional allocated GPU time in total, below the user's ten-minute cap.
One learned reach was observed among two complete original-protocol trials;
the third requested trial timed out. Exact completed records were recovered
from flushed logs and independently verified by CPU action replay. The separate
settled-goal recheck still failed on the original failed seed. Progress reports
now preserve completed trials before a later timeout. All work in this bounded
continuation is finished; larger evaluation and further learning need a new
chosen budget.

After a completed GPU pilot:

```text
outputs/reach-v3-pilot-v1/
  dataset-audit.json
  model/
    hydra.yaml
    training-report.json
    training-report-step-XXXXXX.json
    validation-step-000000.json
    validation-step-XXXXXX.json
    checkpoints/model_latest.pth
    checkpoints/model_best.pth
logs/slurm/reach-pilot-JOBID.out
```

`training-report.json` records update counts, timing, dataset fingerprint,
optimizer settings, before/after validation, and baseline errors. The best
checkpoint is chosen by held-out one-step visual-feature MSE, not task success.
Multi-step results remain important: a lower one-step loss alone is insufficient.

Interpret each horizon's `model_to_persistence_ratio` as follows:

- Below 1: the model predicts those held-out segments better than staying still.
- Above 1: persistence wins; do not claim useful dynamics just because training
  loss fell. More learning, better data coverage, or model/objective changes may
  be needed.
- Null: persistence error is zero, so the ratio is undefined.

The pilot has only 6 validation episodes and samples two fixed segments per
episode. These are development measurements, not broad statistical evidence.

## Evaluate reaching separately

Evaluate the trained checkpoint after reviewing prediction results:

```bash
./scripts/reach-v3.sh plan \
  --checkpoint outputs/reach-v3-pilot-v1/model/checkpoints/model_best.pth \
  --seed 10000 --episodes 2 --max-steps 30 \
  --samples 4 --topk 2 --iterations 1 --horizon 5 \
  --output outputs/reach-v3-pilot-v1/closed-loop-eval.json
```

The `reach-v3.sh` planning wrapper remains CPU-only. Three-history-frame planning
can be considerably slower than the old one-frame smoke model. Sustained runs
belong on allocated compute resources. For allocated GPU inference, use
`reach-gpu.sh plan --device cuda` with the same arguments; it keeps rendering on
CPU and runs model operations on the allocated GPU. The ten-minute continuation
includes a separately timed, bounded evaluation using this path.

For matching task-success seeds and episode limits, the CPU random baseline is:

```bash
./scripts/reach-v3.sh random-baseline \
  --seed 10000 --episodes 2 --max-steps 30 \
  --output outputs/reach-v3-pilot-v1/random-baseline.json
```

The random controller does not render or run neural networks. Compare its
**success rate**, not wall time, with DINO-WM. Both use the same seeded ReachV3
task distribution and success flag. Two episodes only provide an initial check;
increase the evaluation set after deciding on a meaningful project success target.

Neither development evaluation claims the official MT1 protocol. Preserve data,
checkpoint/config, split hashes, seeds, action budget, and reports before scaling.

## Preparation validation

- Six learning tests pass in both Python environments, alongside the ten existing
  Reach integration tests. They cover cached/native loss and gradient parity,
  native/cached rollout parity, persistence indexing, episode boundaries, seed
  leakage rejection, and resumable collection without changing data fingerprints.
- A real CPU feature cache was built for the original dataset. A short five-update
  training run and a one-update resumption produced a native-compatible
  three-history-frame checkpoint. Held-out error improved but remained worse
  than persistence; this is learning-pipeline evidence, not reaching competence.
- The new checkpoint loaded in the live CPU controller and executed two actions.
- A two-seed, 30-step CPU random baseline succeeded in 0/2 episodes. This is an
  initial reference only, not a reliable estimate of random success probability.
- The GPU submission command was printed in dry-run mode only. No GPU request
  was submitted during this preparation.

Continuation checks add motion-patch partitioning, fixed historical actions
during action ablations, teacher-forcing target alignment, refusal of GPU
planning without an allocation, current-state expert controls, a fake-Slurm
ten-minute/single-submission guard, and exclusion of incomplete comparison
trials. Further checks cover consecutive-success goal settling and the remaining
GPU-time guard for the optional two-minute recheck. All 26 distinct
integration/learning/budget regression tests pass on CPU. An actual one-action
CPU plan also verified matching incremental/final reports and explicit goal
protocol metadata.

References: [Delta partitions and job submission](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/running_jobs.html),
[Delta login-node role](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/architecture.html).
