# Reach-v3 / DINO-WM characterization results

**Measured on NVIDIA A100-SXM4-40GB, October 18, 2026 (America/Chicago).**
This collection contains the reviewed results of three manually executed
interactive allocations: **22996001 (A), 22996465 (B), and 22997072 (C)**.
It covers Reach-v3 only, using the task-specific DINO-WM checkpoint and CEM planner.

Start with the **[results report](RESULTS.md)** and
**[presentation notes](presentation_notes.md)**.

<!-- PLAN AUDIT LINK -->
Read the **[plan-coverage audit](PLAN_AUDIT.md)** for the six-question assessment, recovered measurements and corrections. No new GPU work was needed.

## Main findings

| Measurement | Result |
|---|---:|
| Baseline median latency, three independent ten-call processes | 51.820–51.823 s / decision |
| Prediction share of the separate instrumented pass | 88.42% |
| Candidate-history encoding share | 11.39% |
| Captured GPU kernel launches | 11,988 |
| Top eight kernel names' share of summed kernel time | 95.05% |
| Actual aggregate GPU allocation time | 1.498 GPU-hours |
| Site allocation charge, interactive partition | 2.997 allocation hours |

Baseline settings: **300 samples, 30 elites, 10 iterations, five future
controls, three history frames, FP32 with TF32 disabled**. One decision starts
with real CPU observation/goal arrays and returns a normalized CPU action
sequence of shape `[5,4]`. Simulator execution and rendering are excluded.

The baseline processes ran on `gpua001`; scaling, stage and timeline runs used
`gpua021`. Cross-block energy comparisons can be affected by node and hardware
state; per-phase hardware records are retained. Stage percentages use the
instrumented pass, not clean latency. Kernel time shares do not establish
compute or bandwidth saturation.

## What is included

| Location | Contents |
|---|---|
| [RESULTS.md](RESULTS.md) | Reviewed findings, methodology, limitations and plan coverage |
| [presentation_notes.md](presentation_notes.md) | Observation → interpretation → hardware implication/limit commentary |
| [figures/](figures/) | PNG/PDF workload, latency, stage, kernel-family, timeline, scaling/energy and memory figures |
| [tables/](tables/) | Numeric source tables, individual calls, stages, shapes, kernel ranking, transfer data and accounting |
| [metadata/](metadata/) | Manifest, findings, model config, correctness/capture metadata references, calibration, uncertainty and completeness status |
| [raw/](raw/) | Original per-job calls, stage intervals, power traces, logs, hardware metadata and trace artifacts; text paths normalized |
| [profiler/](profiler/) | Nsight CSV exports and the derived SQLite timeline |
| [code/](code/) | Archived measurement/analysis source snapshots |
| [methodology/](methodology/) | Requested characterization plan and manual-run instructions |
| [SHA256SUMS](SHA256SUMS) | Checksums of every other file in this collection |

Useful tables:

- [Latency and energy](tables/summary.csv)
- [Stage summary](tables/stage_summary.csv), [instrumentation overhead](tables/instrumentation-overhead.csv)
- [Memory](tables/memory.csv), [matrix shapes](tables/gemm-shapes.csv)
- [Kernel ranking](tables/kernel-ranking.csv), [exclusive GPU-stage attribution](tables/gpu-stage-time.csv)
- [Stage-to-launch mapping](tables/stage-to-launch.csv), [transfers](tables/transfers.csv)
- [Budget ledger](tables/budget.csv), [job accounting](metadata/budget.json)

## Measurement gaps — this is not a complete hardware characterization

The **Nsight Compute counter probe failed with exit 9** because a driver profiling
resource was unavailable. The tool suggested concurrent profiling, such as
DCGM, as a possible cause; the responsible process was not identified.
The [failure log](raw/22997072/counters.log) and
[counter status](metadata/counter-coverage.json) are included.

There are **no usable hardware-counter FLOPs, DRAM-traffic, occupancy, cache or
stall measurements**, and therefore no measured workload DRAM roofline.
[roofs.json](metadata/roofs.json) contains calibration, including an effective
copy-payload bandwidth measurement; it is not a workload roofline.
Timeline coverage of the top eight kernels is not counter coverage.

Also not collected: a second-device comparison, precision sensitivity,
paired closed-loop task-quality evaluation, or iteration/horizon follow-up
scaling. There is no assembled slide deck; individual figures and notes are
provided. Unknown counter-derived quantities remain null rather than zero.

## capture metadata and portability

[manifest.json](metadata/manifest.json) records the checkpoint/configuration,
input and source hashes, frozen settings, jobs and validation results.
[export-manifest.json](metadata/export-manifest.json) records original/package hashes and subsequent audit revisions; newly derived files are identified separately.

Text copies replace machine-specific repository prefixes with `REPO_ROOT` or
paths under `reach_results/`. Original raw numeric measurements are unchanged; derived summaries and classifications corrected by the audit are documented in PLAN_AUDIT.md.
PNG/PDF and binary profiler artifacts are copied byte-for-byte; native profiler
files may retain machine paths from capture. Code snapshots are capture metadata
archives, not relocated executable entrypoints. Use the repository's `scripts/`
entrypoints and configure asset paths when reproducing the experiment.

Model weights and dataset files are **not included**. Their hashes identify
which external assets were used. Private account-balance output, virtual
environments and unrelated experiments are not included. The originals under
`outputs/` remain unchanged.

Verify the collection from this directory:

```bash
sha256sum -c SHA256SUMS
```

The original workflow and limitations are documented in the
[requested plan](methodology/characterization_plan.md) and
[manual run instructions](methodology/manual-runs.md). Exporting this collection
does not run inference, reserve a GPU, or submit a scheduler job.
