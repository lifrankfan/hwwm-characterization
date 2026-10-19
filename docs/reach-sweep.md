# ReachV3 DINO-WM characterization setup

Prepared on `tyler`, with no GPU execution or submission. Reuses `.venv/reach`,
the trained continuation checkpoint, and the existing validation dataset.
No training or new dependencies are needed in the current workspace.

## Experiment matching the PushT branch

| Parameter | Values |
|---|---|
| Samples (full population) | 100, 300, 600 |
| Iterations | 5, 10, 30 |
| Horizon | 5 future controls, fixed |
| Candidates (retained `topk`) | 30, fixed |
| Calls per cell | 1 first call + 2 warmups + 30 measured + 1 separate stage pass |

This is the full nine-cell Cartesian grid, replacing the previous one-axis sweep.
Cell IDs 0–8 enumerate samples first, then iterations: cell 0 is 100×5; cell 8
is 600×30. The baseline is 300×10. Horizon and top-k sweeps are outside this
experiment, just as in the prior PushT grid. No new Reach performance results
are claimed by setup.

## CPU-only preparation and verification

Run from the repository root:

```bash
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python scripts/reach-sweep.py plan
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python scripts/reach-sweep.py preflight
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python scripts/reach-sweep.py cpu-smoke
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python scripts/test-reach-sweep.py
.venv/reach/bin/python scripts/reach-sweep.py estimate
```

The default mode is `plan`; it imports neither Torch nor CUDA. Preflight checks
assets and package versions. CPU smoke loads the actual trained checkpoint,
preprocesses real validation frames, encodes the goal, and performs a tiny
2-sample, 1-step, 1-iteration CEM call entirely on CPU. It asserts that CUDA was
never initialized. DINOv2 source is loaded from the pinned local cache; missing
weights fail instead of triggering a download. CPU smoke does not update weights
and does not validate GPU memory capacity at the requested populations.

Verified locally: Torch 2.7.1, torchvision 0.22.1, NumPy 1.26.4, Hydra 1.3.2,
einops 0.4.1; `pip check` passed. CPU checkpoint/fixture/CEM smoke passed with
`cuda_initialized=false`. Six sweep/guard/report/energy tests passed.
The model uses the available attention implementation; xFormers is not installed.

Checkpoint: `outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth`.
Configuration: adjacent `model/hydra.yaml`. Dataset: the configuration's
`env.dataset.data_path`, currently `data/reach-v3-pilot-v1`.

## Measurement boundary and outputs

The fixed fixture is validation episode 0, its first three history frames,
the two known actions between those frames, and its final frame as the goal.
Changing samples or iterations leaves the fixture unchanged. Each call starts
fresh CEM state; repeat seeds match across cells. No simulator or renderer runs.

Clean measurements time CPU observation arrays → image transforms and transfer
→ goal encoding → actual Reach `plan_cem` → normalized CPU action sequence.
Model loading, dataset reading, hashing, and logging are outside per-call timing.
The goal is encoded once per call; native candidate-history encoding repeats
inside each iteration. Horizon 5 means five predictor calls per iteration.
There is no learned decoder in this planning workload.

Saved in `outputs/reach-characterization/<job-id>/`:

- `results.jsonl`: first/warmup/measured wall, CUDA stream-span, CPU times and
  epoch timestamps; latency mean/median/p95, throughput, peak allocated/reserved
  CUDA memory, process peak RSS, and separate nested stage breakdowns.
- `power.csv`: 100 ms nvidia-smi device power, utilization, memory, clocks,
  temperature, with UTC timestamps. Five-second before/after windows are included.
- Model/config/fixture/statistics/code hashes in metadata; repository and submodule
  commits, local diff, source snapshots, package versions, and GPU inventory.

The stage pass wraps the same Reach planner methods rather than reimplementing
CEM. Its synchronized timings include instrumentation overhead. Nested inclusive
times overlap; use self times for breakdowns. Clean timing has no stage wrappers.
CUDA-event spans include host launch gaps; allocation peaks are not DRAM traffic.
RSS is the process lifetime high-water mark. Later cells share a loaded model;
“first call” means first for that cell, not a new process cold start.

Completed samples flush immediately. Timeouts and OOM are recorded and exit
nonzero; completed measurements survive. The report excludes unfinished cells.
Existing output paths are never overwritten. `--cell 0` through `--cell 8`
allows targeted future runs in fresh output files; there is no automatic retry.

CPU-only postprocessing after future runs:

```bash
.venv/reach/bin/python scripts/reach-sweep.py report \
  --output outputs/reach-characterization/JOB_ID/results.jsonl > /tmp/reach.csv
.venv/reach/bin/python scripts/reach-sweep-energy.py \
  outputs/reach-characterization/JOB_ID/results.jsonl \
  outputs/reach-characterization/JOB_ID/power.csv > /tmp/reach-energy.json
```

Energy is trapezoid-integrated whole-device power over measured call intervals,
without idle subtraction. Missing boundary coverage or gaps over one second
produce an unavailable result, not fabricated energy. Telemetry is sampled and
may include unrelated device activity; the reserved GPU should be exclusive.

## Differences from the PushT experiment

PushT used random simulator-shaped images, one initial history frame, native
CEM with CPU sampling, and a GPU-resident output. Reach uses real dataset frames,
three-frame history, GPU sampling, action clamping, and CPU output. Reach keeps
FP32 with TF32 disabled to match its earlier measurements; the other branch's
precision configuration differs. Its action width is 4, versus PushT's 10-channel
chunks. Match the grid and methodology, but label these differences in slides:
latencies are not a controlled task-only comparison.

This does not measure task success, prediction accuracy, disk throughput, or
closed-loop episode performance. Kernel counters and a hardware roofline remain
separate work, as they were pending in the prior PushT experiment. Timing knees
can be investigated using the sample/iteration curves; no knee is assumed.

## Future jobs — not executed during setup

Both scripts refuse execution without `--allow-gpu` and a Slurm GPU allocation.
Neither submits a job by itself. The following are reference commands only;
choose a future GPU budget before using them:

```bash
# Later: single-cell pilot, 100 samples × 5 iterations, 3 measured calls.
HWWM_ROOT="$PWD" sbatch --export=ALL scripts/reach-sweep-job.sh --allow-gpu

# Later, after pilot review and semester-balance accounting: full nine-cell grid.
HWWM_ROOT="$PWD" sbatch --export=ALL scripts/reach-sweep-full-job.sh --allow-gpu
```

The pilot reserves one A100 for at most five minutes (0.0833 GPU-hours), with a
240-second soft deadline and 285-second process timeout. It does not test the
600-sample memory limit. The full template reserves one A100 for at most nine
hours, with a 32,040-second soft deadline and 32,340-second process timeout.
Slurm enforces the outer limit. A deadline cannot interrupt the current Python
call, so the process/Slurm caps provide the hard bound. Startup and telemetry
also consume allocated time. The full cap is a ceiling, not a completion promise
or permission to spend nine hours. These templates do not know your semester
balance. There are no arrays, resubmissions, or training jobs.

## Rough GPU-hour estimate

Existing Reach results report **0.582 seconds/search** at 16 samples, 2 iterations,
horizon 5 on A100. A simple sample×iteration extrapolation gives:

`0.582 / (16*2) * (100+300+600) * (5+10+30) * 34 / 3600 = 7.73 GPU-hours`.

The 34 calls include first call, warmups, measured calls, and one stage pass.
The per-cell estimates are:

| Samples | 5 iterations | 10 iterations | 30 iterations |
|---|---:|---:|---:|
| 100 | 5.2 min | 10.3 min | 30.9 min |
| 300 | 15.5 min | 30.9 min | 92.8 min |
| 600 | 30.9 min | 61.8 min | 185.5 min |

For planning, **roughly 8–9 GPU-hours** allows some startup/measurement overhead
if that scaling holds. This is not an upper bound. The source Reach timing was
synchronized, used a smaller batch, and had evolving history; occupancy, memory
pressure, and the separate stage pass can change scaling. Populations of 300/600
have not been GPU-validated here and could OOM; no automatic chunking changes
the workload to hide that possibility.

For comparison, the other branch's PushT fit of 5.740 ms per sample-iteration
would predict 2.44 GPU-hours for the same call count. That is a contrasting
scenario, not a measured Reach lower bound. Source: `vpal2`'s
`reports/dino_wm/pusht/a100/2026-10-17/results_table.json`; Reach source:
[previous Reach measurements](reach-v3-results.md).

The full experiment may consume most of the 10-hour semester allowance or fail
to finish within it. Previous allocations must be deducted separately. Recalibrate
with a later authorized pilot before choosing a full-run limit. Fewer repeats
would reduce cost but would no longer match the 30-repeat PushT protocol.
