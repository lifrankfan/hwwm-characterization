# TD-MPC2 latency profiler

## View collected results

The summary script needs only Python's standard library. From the `tdmpc2` root:

```bash
# One task, across all collected runs.
python benchmarks/summarize_profiles.py --task cheetah-run

# Multiple tasks.
python benchmarks/summarize_profiles.py --tasks cheetah-run cheetah-jump

# One specific run, or pass multiple run directories/report files.
python benchmarks/summarize_profiles.py results/20261013T151628675506Z-cheetah-run-upstream

# Save tables to a text file and show only warm-start measurements.
python benchmarks/summarize_profiles.py --task cheetah-run \
  --case warm_started --output summary.txt
```

The default table pools raw checkpoint samples by task and recomputes median/p95
for the seven eager stages and instrumented totals/residual. All `first_step` task
groups precede all `warm_started` groups. Stage percentages are the mean of each
decision's stage time divided by its seven-stage total; the seven shares sum to
100% before rounding. These elapsed spans include launch gaps, not just GPU work.
Use `--details` to include the original per-checkpoint tables before the final
summary. Without filters, all tasks/runs are selected. Incompatible settings for
the same task are rejected; select matching run directories explicitly. Raw,
aligned samples are required for pooling. Malformed JSON is skipped with a warning.

## Run profiling

### Unchanged compiled planner attribution pilot

```bash
bash benchmarks/profile.sbatch --task cheetah-run \
  --checkpoint checkpoints/cheetah-run-1.pt --compiled-attribution-pilot
```

This opt-in mode runs only the original whole compiled planner, with upstream
settings. It first collects an unprofiled baseline, then launches a separate
Nsight Systems process, retaining compilation/warm-up/capture evidence and ten
warmed-up decisions for each planner-state case (`--pilot-decisions` overrides).
No internal stage timers or additional compilation boundaries are inserted.
Both processes export compiler debug artifacts; optimization settings remain
`reduce-overhead`. Nsight must be installed on the GPU node.

The separate `*-cheetah-run-compiled-pilot/` directory contains `baseline.json`,
`trace.json`, `compiled.nsys-rep`, a SQLite export, compiler artifacts/cache,
`compiled_attribution.json`, and `compiled_summary.txt`. Existing eager summaries
ignore these files. Graph-node tracing can significantly perturb latency; use
the baseline for deployment latency and the trace for attribution evidence.

All kernels initially remain unattributed. Artifact matches are investigation
leads, not proof. Inspect compiler operation/call-site capture metadata (including
proposal versus scoring calls) and capture/replay identities before assigning
individual kernel event IDs. Use `mapping_template.json` as a starting point:

```json
{
  "trace_sha256": "<hash from mapping_template.json>",
  "assignments": [{
    "event_ids": [1],
    "stages": ["encode_observation"],
    "rationale": "Explain the operation capture metadata and replay-node connection",
    "evidence": [{"path": "compiler_artifacts/review.txt", "line": 1,
                  "quote": "Exact supporting text"}]
  }]
}
```

List multiple stages for genuinely mixed kernels; these count once under
`shared`. Re-analyze without a GPU:

```bash
python benchmarks/analyze_compiled_attribution.py results/<pilot-directory> \
  --mapping results/<pilot-directory>/reviewed_mapping.json
```

The analyzer checks trace identity, evidence references and exclusive event
assignment. Human review must establish that evidence actually proves the mapping.
Shares use summed planner kernel durations, excluding copies; they are not
elapsed-stage latency shares. Reports also retain per-decision busy time, overlap,
transfers, baseline/profiled latency, and attribution coverage. Unmapped stages
show zero attributed share, which does not mean zero work. If replay capture metadata
cannot be established, retain the unattributed result rather than changing the
planner or assigning durations arbitrarily.

The Slurm script loads `pytorch-conda` and activates `tdmpc2` inside the job.
From the `tdmpc2` repository root:

```bash
# Profiles cheetah-run-{1,2,3}.pt with upstream planning settings.
bash benchmarks/profile.sbatch --task cheetah-run

# Profiles cheetah-jump-{1,2,3}.pt with custom planning settings.
bash benchmarks/profile.sbatch --task cheetah-jump --preset custom \
  --num-samples 64 --horizon 3 --iterations 2 --num-elites 8

# Short smoke run, including a Chrome trace, inside an existing GPU allocation.
module load pytorch-conda
conda activate tdmpc2
python benchmarks/profile_inference.py --task cheetah-run \
  --checkpoint checkpoints/cheetah-run-1.pt --preset custom \
  --horizon 1 --num-pi-trajs 0 --warmup 2 --repeats 5 --trace
```

The regular Slurm launcher defaults to eager execution. The Python CLI defaults
to both eager and compiled end-to-end execution. Use `--execution
eager` for a quick eager-only check. Eager seven-stage profiling is always
collected. `--checkpoint-dir` selects another directory; `--checkpoint` selects
one file. Checkpoint suffixes denote training seeds, not model sizes. Model size
defaults to 5 and input seed defaults to 1. Planning overrides require `--preset
custom`. Use `--help` for all arguments.

`bash benchmarks/profile.sbatch` creates the log directory and submits the job;
`SLURM_ACCOUNT` can override its account. Direct `sbatch benchmarks/profile.sbatch`
is supported from the TD-MPC2 root. The launcher uses the job's activated `tdmpc2`
environment; set `PYTHON` to an explicit interpreter if needed.

Each run creates a unique directory under `results/`, containing one JSON report
per checkpoint, a manifest, and optional traces. Timings are milliseconds with raw
samples, median, and interpolated p95. Each checkpoint reports `first_step` and
`warm_started` independently. A failed run retains its manifest and completed
checkpoint reports.

End-to-end timing uses the original agent's `act()` from CPU observation to CPU
action. Loading and environment reset are excluded; no simulator steps run.
Warm-started timing excludes compilation and warm-up. Cold compiled timing
includes compilation on its single first call.
Compilation uses upstream's `reduce-overhead` mode. Stage timings use a separate
eager instrumented pass, with CUDA events and no intermediate synchronization:

| Stage | Work |
| --- | --- |
| encode_observation | GPU observation encoding |
| prepare_proposals | Actor/dynamics proposal rollout, initialization and warm start |
| sample_candidates | Gaussian sampling, clamping and assignment |
| roll_out_and_score | Reward decoding, dynamics, optional termination, reward accumulation |
| estimate_tail | Terminal actor, critic and terminal-value addition |
| update_distribution | Score sanitization, elite selection, weights, mean/std update |
| select_action | Final elite sampling, clamping and previous-mean update |

Repeated occurrences are summed per decision before computing statistics.
CUDA-event spans include host launch gaps, rather than only GPU kernel time.
The instrumented planning span encloses all seven stages. The transfer/boundary
residual subtracts the stage sum from the instrumented end-to-end wall measurement
of the **same** decision; it includes transfers, boundary gaps and instrumentation.
Do not subtract stage medians from baseline wall medians or compare the eager
stage total as a decomposition of compiled end-to-end latency.

All checkpoints use the same fixed reset observation. Warm-start state is prepared
with an untimed first decision for each checkpoint and then restored for every
sample. RNG state is also restored, providing a repeatable execution-cost workload,
not an evaluation of task quality or naturally varying control trajectories.
The instrumented mirror is checked for exact eager action/mean parity before
profiling. It requires the pinned upstream commit and supports single-task,
state-observation MPC only; upstream agent code is unchanged.


## Cold start and stage rooflines

Current `cold_first_inference_v2` reports measure exactly **one first call** per
mode and checkpoint in a fresh subprocess: no warm-up and no first-ten average.
Compiled cold latency includes compilation. A single cold sample has no p95.
Older reports called repeated warmed `t0=True` decisions `first_step`; those
are not cold-start data and must not be pooled with the current protocol.

The simulator is initialized/reset before timing to obtain a valid observation,
then freed. No MuJoCo steps run in any timed region. `roll_out_and_score` includes
the learned neural dynamics model, which is part of controller inference.

Use `profile.sbatch` for regular latency/traces and `roofline.sbatch` for
hardware-counter collection. Both select A100s and check the GPU name. Only the
roofline job reserves an exclusive node, requests Delta's `perf,nvperf`
constraints, and pauses DCGM with automatic resume on exit. Whole-node billing
applies to roofline jobs. The regular launcher rejects `--roofline`.

The roofline launcher defaults to one candidate count (512) across seven stages;
no sweep runs unless explicitly requested. Supply `--checkpoint` for one model.
For example:

```bash
bash benchmarks/roofline.sbatch --task cheetah-run \
  --checkpoint checkpoints/cheetah-run-1.pt
```

Both scripts create unique job logs using `%j`. Their `bash` launchers create the
log directory automatically; direct `sbatch` requires it to exist. No job is
submitted by merely editing these scripts.

```bash
# 3 candidate batch sizes x all seven eager stages.
bash benchmarks/roofline.sbatch --task cheetah-run \
  --checkpoint checkpoints/cheetah-run-1.pt --roofline \
  --roofline-values 64 256 1024

# Other shape/work sweeps: change the axis and values as below.
bash benchmarks/roofline.sbatch --task cheetah-run \
  --checkpoint checkpoints/cheetah-run-1.pt --roofline \
  --roofline-axis horizon --roofline-values 1 3 5 10
```

| Axis/input | Suggested values | Shape/work affected |
| --- | --- | --- |
| `num_samples` N | 64, 128, 256, 512, 1024 | Actions `[H,N,A]`, latent batch `[N,Z]`; primary batch/reuse sweep |
| `horizon` H | 1, 3, 5, 10 | Action tensor length; sequential dynamics/reward calls |
| `num_pi_trajs` P | 0, 8, 24, 64 | Policy proposal batch `[P,Z]`, actions `[H,P,A]` |
| `num_elites` K | 8, 32, 64, 128 | Elite actions `[H,K,A]`, top-k and reductions |
| `iterations` | 1, 3, 6 | Repeated optimization work; intensity may barely move |
| Task | cheetah, dog, humanoid, etc. | Observation `[1,O]` and action dimension A; matching task checkpoint required |
| Model size | 1, 5, 19, 48, 317 | Latent width Z and network widths; matching architecture checkpoint required |

Sweeps change one parameter relative to upstream defaults, regardless of custom
planning overrides. Checkpoint suffixes 1/2/3 are seeds, not model sizes.
Arbitrary observation/action resizing is invalid for a fixed checkpoint.
Changing random input values generally leaves dense network FLOPs unchanged.
Batch size one matches the controller; batched environments need planner changes.
Large action spaces add two iterations upstream; workload metadata records the
effective settings and shapes.

Sweeps alone produce latency curves. Rooflines additionally require FLOPs,
memory traffic, GPU time, and ceilings. The collector measures FP32 add/multiply/
FMA counts (FMA = 2 FLOPs), DRAM read/write bytes and summed kernel duration with
Nsight Compute. Intensity = FLOPs/bytes; throughput = FLOPs/seconds. TF32 is off.
Independent GEMM and streaming-add calibration provide empirical reference roofs,
not guaranteed hardware peaks. GPU clocks remain uncontrolled.

Each `results/*-roofline-TASK/` contains `roofline.json`, `roofline.txt`,
`roofline.svg` (hover points for sweep values), `hardware_ceilings.json`,
per-value workload shapes/settings, Nsight reports, CSV counters, and logs.
Partial points survive failures. Counter replay perturbs timing and excludes
host launch gaps; use the latency profiler for wall latency. These are eager
scalar FP32/DRAM rooflines, not compiled-stage decompositions. Tensor Core work,
sort, RNG and special functions need separate interpretation; low scalar FLOP
rate alone does not prove a memory bottleneck.

Job 22953762 failed with "driver resource was unavailable" and collected no
roofline points. Exclusive allocation avoids other user jobs but cannot disable
site monitoring. NVIDIA lists concurrent DCGM/other profilers as possible causes:
https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#faq . If this
persists with the profiling constraints and DCGM paused, contact cluster administrators.


The exclusive-node retry, job **22954502** on `gpua022`, also failed before
collecting any stage counters. Its calibration, workload shapes and diagnostics
are in `results/20261017T174625451254Z-roofline-cheetah-run/`. This confirms that
node exclusivity alone does not resolve this cluster's profiling-resource issue;
DCGM remains a possible cause, not an established diagnosis.


The earlier failed jobs omitted Delta's required `perf,nvperf` constraints and
DCGM pause/resume. The new roofline launcher includes both, following the
[Delta profiling guide](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/debug_perf.html).
The updated launcher has not yet been validated with a GPU collection job.
