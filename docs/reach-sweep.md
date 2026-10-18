# ReachV3 DINO-WM parameter characterization

Preparation only: no new GPU measurements have been collected. Use the existing
`.venv/reach` environment and continuation checkpoint; no training is needed.

The default command prints a deterministic, randomized, one-at-a-time sweep:

```bash
.venv/reach/bin/python scripts/reach-sweep.py plan
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python scripts/reach-sweep.py preflight
```

These commands do not submit jobs or initialize CUDA. Preflight checks packages,
checkpoint presence, validation fixture dimensions, and cached encoder assets;
it does not prove that CUDA inference works or deserialize the model.

| Axis | Values | Baseline |
|---|---|---|
| Future horizon | 1, 2, 3, 5, 8, 12 | 5 |
| Samples (full population) | 100, 300, 600 | 300 |
| CEM iterations | 5, 10, 30 | 10 |
| Candidates (retained elites, `topk`) | 2, 4, 8, 12, 16, 30 | 30 |

Samples mean the full sampled population; candidates mean the retained top-k
elites. For example, the baseline samples 300 sequences and keeps the top 30.
The iteration baseline is the middle requested value, 10. Horizon and candidate
sweep values remain provisional; 30 was added to the earlier candidate grid.
There are 15 unique configurations; this is not a Cartesian product. Retained
candidates stay at 30 during the samples sweep, so elite fraction changes.
The same validation episode, full history, historical actions, final-frame goal,
and per-repeat seeds are used throughout. The goal does not move with horizon.
This measures workload cost, not closed-loop task success.

Unlike the PushT harness described in `dino-wm.md`, this Reach planner supplies
`M-1` historical actions plus `H` future controls: there are exactly `H` predictor
calls per iteration, or `H*K` per search. It samples on GPU, clamps controls, and
uses top-k elite selection. Native repeated history encoding remains intact.

Each configuration gets two warmups, five uninstrumented latency repeats, then
one separately synchronized stage pass. End-to-end includes CPU transforms,
input transfer, goal encoding, CEM search, and CPU action return. Model/data loading
and simulator execution are excluded. Goal encoding is intentionally included
on every call; the existing live controller caches it outside repeated cycles.
The CSV key `candidate_steps_per_second` counts all sampled sequences (`samples *
horizon * iterations / seconds`), not just retained candidates.
Raw wall times, CUDA stream spans (including host launch gaps), peak allocated
and reserved memory, and sampled-sequence-step throughput are saved. Reserved memory
can reflect earlier configurations. Nested stage times overlap; use self times
for breakdowns, and never sum inclusive times. Stage instrumentation adds overhead.

## Future GPU execution, only after a budget is chosen

No submission script runs automatically. The following is a future manual command,
**not part of setup**. Run from the repository root and choose a fresh output path:

```bash
HWWM_ROOT="$PWD" sbatch --export=ALL scripts/reach-sweep-job.sh --allow-gpu \
  --output "$PWD/outputs/reach-sweep-v1/results.jsonl"
```

One job requests one GPU for at most five minutes (0.0833 GPU-hours). The Python
soft deadline is 240 seconds including model startup; the process timeout is
285 seconds and Slurm enforces 300 seconds. A call already in progress can cross
the soft deadline. No retries, training, or job arrays are launched. This cap does
not establish the remaining balance of the 10-hour semester allowance; prior
jobs and any future submissions must be counted separately. Do not override the
Slurm time/GPU limits. Direct execution requires `--allow-gpu` and a Slurm GPU
allocation, and should use the timeout wrapper. A partial sweep is expected if
large points exceed the cap. OOM stops the run; inspect the saved boundary before
choosing smaller points. Every completed sample flushes immediately. Existing
output files are never overwritten. Stage output may be absent after a timeout.

## Slide data and ridgepoints

```bash
.venv/reach/bin/python scripts/reach-sweep.py report \
  --output outputs/reach-sweep-v1/results.jsonl > /tmp/reach-sweep.csv
```

Plot each axis against median/p95 latency, peak allocated memory, and sampled-sequence
steps/second; reuse the baseline in all four plots. Sampled-sequence throughput saturation
or a sharp memory/latency increase supplies a possible knee interval between
adjacent sampled values. Refine only that interval in a later small run. Five
repeats support a pilot, not a stable tail-latency claim. A linear horizon or
iteration curve may have no knee; do not force one or treat an OOM as a measured
latency. Missing points are unmeasured, not zero. Repeat promising points with
more samples and reverse order to assess thermal/order effects.

A hardware roofline ridgepoint is a different quantity: peak compute divided by
memory bandwidth, with workload arithmetic intensity located relative to it.
These timings and allocation peaks do not measure DRAM traffic or establish
compute/bandwidth boundedness. Hardware-counter profiling and appropriate peak
measurements would need a separate, explicitly budgeted capture. No roofline
or numerical knee is claimed by this preparation.
