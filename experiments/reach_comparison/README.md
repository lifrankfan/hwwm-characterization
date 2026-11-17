# Reach-v3 comparison study

This is a **new, separate measurement suite**. Existing `scripts/reach-*`,
`reach_results`, checkpoints, and training setup are unchanged. The suite imports
the existing fixture loader and CEM planner; it does not train or replace them.
Full-profile measurements go to `reach_new_results/run-JOB_ID/`.
A40-short measurements go to `reach_a40/run-JOB_ID/`.

## Run on the GPU server

### A40 profile: maximum 2.5 allocated GPU hours

Use this separate profile for the shorter A40 budget. Transfer the updated suite
to the server, then freeze a new prepared directory (code changes invalidate the
old preparation hashes). From the repository root:

```bash
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python experiments/reach_comparison/study.py prepare --profile a40-short
sbatch experiments/reach_comparison/run-a40-short.sbatch
```

Preparation defaults to `reach_a40/prepared-v1/`, results to
`reach_a40/run-JOB_ID/`, and the scheduler log to `reach_a40/slurm-JOB_ID.log`.
Run preparation before submission so the log's parent directory exists.
For a subsequent frozen setup, use `--prepared reach_a40/prepared-v2` and set
`REACH_A40_PREPARED="$PWD/reach_a40/prepared-v2"` when submitting.

After the A40 job finishes, generate its report with:

```bash
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python experiments/reach_comparison/report.py reach_a40/run-JOB_ID
```

| Scheduled measurement | Phase cap |
|---|---:|
| Three supplementary processes: N16/64/256, I1/3/6, reuse parity and ten pairs/process, separate memory | 3 × 20 min = 60 min |
| One native process: unchanged N300/E30/I10/H5, warmup, ten clean calls, memory and separate energy | 40 min |
| Stage equivalence, shapes, attribution, stream spans and diagnostic memory | 20 min |
| Full native timeline | 15 min |
| Compute/copy calibration | 3 min |
| **Phase caps** | **138 min** |
| **Allocation overhead margin** | **12 min** |
| **Slurm hard allocation cap** | **150 min** |

The matched supplementary comparisons run first. All CEM configurations, clean
sample counts and correctness checks remain unchanged. Native baseline coverage
is reduced to **one process**, so it cannot provide three-process uncertainty on
A40. Live quality and all counter phases are explicitly `not_scheduled`; do not
interpret missing quality as failed episodes. There is no automatic reserve.
The original four-hour profile remains the default for `run.sbatch`.

Slurm limits allocation duration to 2.5 hours even if the A40 is slower than
expected. Completing every scheduled phase is not guaranteed; individual timeouts
retain partial records. Increasing the sbatch time alone does not extend internal
phase limits. Afterward use the same CPU-only `report.py` command shown below.

### Original full profile

Copy/commit this new directory and `reach_new_results/{README.md,.gitignore}` to
your Reach branch on the server first. Submit from the repository root. The
existing `.venv/reach`, checkpoint, dataset and cached DINOv2 assets must already
be installed there. No package downloads occur during allocation.

```bash
cd /u/tandreas/hwwm-characterization

# Login node: CPU-only asset/config inspection and frozen hashes; no model execution.
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python experiments/reach_comparison/study.py prepare

# One A100, regular partition, maximum four allocated GPU hours.
sbatch experiments/reach_comparison/run.sbatch
```

The launcher uses the account/partition from the existing repository:
`bikd-delta-gpu`, `gpuA100x4`, four CPUs, 32 GiB host RAM, one GPU. Override with
ordinary `sbatch --account=... --partition=...` flags if needed. Verify your site
balance before submitting: four physical GPU-hours are not automatically four
billing units. There is no automatic second allocation.

After the job releases its GPU, replace `JOB_ID` below:

```bash
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python experiments/reach_comparison/report.py reach_new_results/run-JOB_ID
```

This creates `analysis/RESULTS.md`, `question-status.json`, CSV evidence tables and
PNG/PDF figures. Matplotlib is needed only for figures. Run reporting where
`nsys` is installed to export the saved timeline. An existing prepared directory
or run directory is never overwritten. If code/assets change, use a new preparation:

```bash
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python experiments/reach_comparison/study.py prepare --prepared reach_new_results/prepared-v2
REACH_NEW_PREPARED="$PWD/reach_new_results/prepared-v2" sbatch experiments/reach_comparison/run.sbatch
```

Custom assets: `prepare --checkpoint /path/model_best.pth --config /path/hydra.yaml`.
Dataset location comes from that configuration. `HWWM_ROOT` overrides the checkout
root for the launcher; `REACH_PYTHON` overrides its interpreter; `NCU` selects a
site-installed Nsight Compute executable. The suite requires dataset metadata
`action_scaling: identity` for its physical-action adapter. The trained Reach
configuration's `normalize_action: true` is supported and preserved: that flag
does not by itself imply nonidentity physical actions, and the existing loader
also uses it to select proprioception normalization. Do not change it to bypass
an action-scaling check.

## Four-hour budget and one-hour reserve

| Phase | Independent processes | Cap each | Total cap |
|---|---:|---:|---:|
| Native N300/E30/I10/future-H5 | 3 | 25 min | 75 min |
| Comparison, sweeps and reuse | 3 | 15 min | 45 min |
| Equivalence, stages, shapes, memory | 1 | 15 min | 15 min |
| Native timeline | 1 | 10 min | 10 min |
| Calibration | 1 | 5 min | 5 min |
| One counter permission/streaming probe | 1 | 3 min | 3 min |
| History and prediction counter samples | 2 | 7.5 min | 15 min |
| Paired-goal quality pilot | 1 | 50 min | 50 min |
| **Planned phase caps** | | | **218 min (3 h 38 min)** |
| **Launch/export/accounting margin** | | | **22 min** |

The Slurm wall limit is four hours; a launcher timeout stops earlier, and every
phase has a kill timeout. Phases run sequentially on one GPU. They can finish
early. Slower GPUs, unconverged warmup, profiler failures or slow loading can
leave partial evidence. Raw records are flushed after each call, and failures
remain in logs and `phase-status.json`. The scheduler is the ultimate hard cap.
Jobs release their GPU at completion; there is no persistent interactive shell.

The extra hour is **not spent automatically**. After reviewing the first report,
rerun one specific phase, for example the quality pilot:

```bash
sbatch --time=01:00:00 experiments/reach_comparison/run.sbatch --only quality
```

This creates a separate run directory and retains the phase's original cap.
Valid names are printed by `study.py plan`. One reserve job keeps the total
allocation caps at five GPU-hours; repeatedly submitting reserve jobs would
exceed that budget. Do not run normal and reserve jobs concurrently. The report
does not silently merge independent runs or differing nodes. A reserve counter
capture is an explicit retry; use it only after resolving the permission issue.

## What each plan question gets

| Question | New evidence | Limit on the answer |
|---|---|---|
| 1. What dominates the critical path? | Native and comparison clean calls; exact stage parity; exclusive nested wall regions; paired instrumentation overhead; native GPU timeline and launch correlation | Diagnostic stage samples are small. Host NVTX spans and kernel sums are not clean wall durations. Rollout assembly remains explicitly unresolved between history/prediction. |
| 2. Which shapes explain it? | Real native-size module inputs/strides/dtypes; operator shapes; actual predictor/encoder count checks | Census is one iteration, labeled separately. Attention operations are in operator trace; no invented complete FLOP totals. |
| 3. Which resource is limiting? | Strict-FP32 GEMM calibration; large streaming probe with measured DRAM traffic; bounded native history/predictor FLOPs/traffic/duration/occupancy captures; timeline | Counter availability is external. First 64 launches are samples, not 95% stage coverage. Later layouts, cache/stalls and unsupported tensor work remain gaps. Roofline points are sampled scalar work only. |
| 4. Does it change with task/GPU/batch? | Three independent candidate N16/64/256 blocks; serial I1/3/6 blocks; matched fixture and native reference | One Reach task and one GPU. PushT comparisons remain descriptive; collecting other tasks/devices requires additional allocations and harnesses. |
| 5. Cheapest useful improvement? | Within-decision action-independent history reuse; five-seed exact parity per comparison process; ten alternating-order pairs per block; independent memory passes; native-size parity check | Timing result is N64/E8/I3/H3. No native-size speedup inferred from it. No action embeddings, goal-between-call cache, precision or planner behavior changes. |
| 6. Deployable? | Paired three-seed/ten-action live Reach pilot for native/comparison/cached; success/distance/latency/deadlines/censoring; memory; separate native GPU energy; scheduler ledger | Pilot is not a statistical noninferiority test or full benchmark. Cached energy, site tariffs, other-task quality and heterogeneous-device costs remain unmeasured. |

The root plan covers four workloads. This suite targets **its six questions for
Reach-v3**, not all four workloads. No four-hour single-device run can guarantee
every requested counter, hardware comparison and statistically supported quality
answer. The report marks collected, partial and pending evidence rather than
inventing a conclusion. It supplies the measurements for an evidence-based review;
hardware recommendations and bottleneck causality are not generated automatically.

## Protocol details

- Native reference: N300/E30/I10/H5 additional future actions; 50 expected
  predictor calls. Supplementary comparison: N64/E8/I3/H3 additional future
  actions; nine expected predictor calls, matching the earlier PushT study's
  *call count*, not its task, action dimensions or planner implementation.
- Same saved validation episode/history/goal, seed 2000, restored Python/NumPy/
  CPU/CUDA RNG outside each timed call. Each process is independently loaded.
  CEM starts mean zero/std one each decision; no artificial warm start.
- Boundary: CPU observations and goal through preprocessing, transfers, goal
  encoding, CEM, native CPU sequence return, and selection of physical action
  `[4]`. Identity action scale is checked in preparation. Full-plan SHA256 and
  physical action are saved. Native sequence D2H is not counted twice.
- Strict FP32 reference; TF32 disabled. Warmup uses three windows of five calls,
  median spread <=2%, p95 spread <=5%, up to 25 calls. It stops earlier to preserve
  ten measurement calls under budget; nonconvergence stays visible. Half-block
  median drift limit is 5%; replay hashes must agree. Ten samples provide a
  descriptive nearest-rank p95, not reliable p99.
- Clean calls precede diagnostic/memory observers. Profiler, memory and power
  are separate passes. The power pass uses 100 ms GPU telemetry, timestamped
  integration and gap coverage. Five-second idle windows do not establish steady
  idle: above-idle joules remain null. No whole-system energy claim.
- Reuse preserves the native candidate batch: the first `encode_obs` computes
  its normal full batch, stores feature clones, and returns fresh clones on
  repeated identical inputs within that decision. It never caches action
  encodings. Exact costs/elites/distributions/terminal features/plans/RNG checks
  gate paired timings; a failed check stops that phase.
- Quality uses newly declared seeds 41000–41002, the dataset camera/image size,
  expert goal generation with one success settling step, matched seeded starts,
  and ten physical actions per configuration. Histories grow naturally from one
  frame. It returns/replans after each first physical action. Goal encoding is
  included each decision to match the chosen boundary. `info.success` is the
  outcome; `info.obj_to_target` provides meters. Missing distance stays null.
  A 1 Hz action target is a diagnostic deployment assumption, not an environment
  requirement. Timed-out episodes are censored; action-budget exhaustion is a
  completed failure. These seeds are not claimed held-out from all development.
- Nsight counter replay is bounded and never `--set full`. A failed initial
  probe prevents both native counter captures. No privileged changes to DCGM or
  driver settings. Cache control is `all`, clock control `none`; durations and
  scalar FLOPs are from those replay samples, not substituted clean times.
- Sources, checkpoint, cached encoder sources/weights, dataset fixtures and
  resolved config are hashed before allocation and checked before/after running.
  Code snapshots are retained. Changed sources invalidate the completed study.

## Artifacts and interpretation

Each run has `prepared/manifest.json`, snapshots, `allocation.json`, `budget.csv`,
`phase-status.json`, logs, and per-phase raw files. Reporting adds:

- Clean latency/scaling, paired reuse, memory, stage and quality CSVs.
- Stage-to-launch mapping, kernel rankings and transfers when Nsight export is
  available; unmatched launches stay unmapped.
- Counter raw/base-unit tables and scalar samples; unknown coverage stays null.
- Energy integration coverage, descriptive quality Wilson intervals, missing
  episodes, scheduler accounting, and a question-by-question evidence report.
- PNG/PDF plots for scaling, stages, reuse/capacity and quality; a sampled scalar
  roofline only when compatible measured traffic and calibration exist.

Report plots are generated from raw saved files by `report.py`; rerunning reporting
does not run inference. Cross-task graphing must retain workload/GPU/software and
endpoint differences. Read warmup/drift/parity status before accepting a plotted
point. Native and supplementary results must never be pooled into one baseline.

## Validation performed locally

`test_protocol.py` exercises budget bounds, convergence/quantile rules, interval
unions, partial JSONL recovery, counter units/FMA accounting and censoring-related
report behavior with synthetic data. Python syntax is checked without loading
checkpoints. GPU/model, Meta-World/EGL, Nsight and cluster Slurm integration must be
validated by the actual run; they are not available in this Windows checkout.

Source documents: `../../characerization_plan.md` and the copied
`MEASUREMENT_SPEC.md` (historical specification; branch descriptions in that
snapshot refer to its creation time).
