# Final characterization deliverables

Dedicated results destination for the four required deliverables, with immediate
collection priority on **DINO-WM Reach-v3 attention and hardware counters on A40
and H200**. Created November 30, 2026. This directory organizes future captures
and the evidence needed to integrate them; it does not represent completed new
measurements. Existing result directories and launch scripts are unchanged.

## Layout

```text
characterization_final_results/
  README.md
  collection_status.json
  existing_evidence.json
  schema.json
  01_stage_shape_kernel/
    unified_a40.json
  02_amdahl_interventions/
    stage_bounds.json
    paired_interventions.json
  03_rooflines/
    measured_points.json
  04_energy/
    decision_energy.json
    stage_energy.json
  captures/
    dino_wm/reach_v3/a40/
    dino_wm/reach_v3/h200/
    dino_wm/pusht/a40/
    tdmpc2/cheetah_run/a40/
    tdmpc2/reach_v2/a40/
  figures/
  analysis/
```

Create a unique `run-JOB_ID/` beneath the appropriate capture directory for each
new collection. Do not overwrite or combine captures with different GPU,
checkpoint, workload, math mode or input boundary identities. The four-workload
unified table is **A40-only**. H200 Reach captures belong in separate roofline and
hardware-comparison rows; A100 historical data must not fill missing A40/H200 rows.
Confirm the TD-MPC2 Reach environment version before accepting its rows; Reach-v2
is the task named in the root plan, not a substitute for DINO Reach-v3.

## Required deliverables

### 1. Unified stage × shape × kernel table on A40

Destination: `01_stage_shape_kernel/unified_a40.json`.

Four workloads: TD-MPC2 Cheetah Run, TD-MPC2 Reach, DINO-WM PushT, DINO-WM Reach.
Use one row per workload/configuration/stage/shape/kernel mapping. Keep operation
family, actual shapes/strides/dtypes, invocation counts, native iteration/step,
timing method, time share denominator and launch correlation/coverage explicit.
Unmapped work remains visible. CPU operator time, synchronized wall intervals,
CUDA stream spans and kernel-time sums are not interchangeable.

The Reach A40 `timeline.nsys-rep` already exists. Exporting and correlating that
trace is a first step toward the kernel column, without rerunning inference.
Its existing CPU-only operator census is shape evidence, not GPU kernel timing.

### 2. Amdahl bounds and two measured interventions

Destinations: `02_amdahl_interventions/stage_bounds.json` and
`02_amdahl_interventions/paired_interventions.json`.

For an eligible stage fraction `f` and assumed stage speedup `s`, record
`whole_call_speedup_bound = 1 / ((1 - f) + f / s)`.
For ideal elimination, record `1 / (1 - f)`, with infinity represented explicitly
rather than as a finite number. Identify the measured share and timing domain.
Shares must refer to exclusive contributions on a compatible decision boundary;
summed kernel shares with overlap do not automatically establish critical-path
fractions. Instrumented wall shares give explicitly qualified estimates, not a
corrected clean timing decomposition.

The two intervention families from the earlier study are **TD-MPC2 graph replay**
and **DINO-WM within-decision history reuse**. Preserve workload/GPU-specific
paired samples, order, correctness checks and process counts. Do not treat them
as sequential changes to one model or multiply their speedups. Do not assume
the complete history-encoding group can be eliminated: reuse retains the first
encoding and adds storage/copy work.

### 3. Nsight Compute roofline points

Destination: `03_rooflines/measured_points.json` and raw files under `captures/`.

Priority: DINO Reach A40 and H200 **predictor attention, predictor GEMMs, and
history encoder**. Record initial and later window/layout instances where needed
to establish representativeness. For TD-MPC2, use the actual dynamics/prediction
and encoder modules; do not invent attention or a repeated image-history encoder
if the loaded architecture does not contain them. Record absent stages as
`not_applicable` with an architectural reason.

Retain raw `.ncu-rep`, exported metric values and units, exact kernel identity,
shape/stride instance, metric definitions, replay/cache/clock policy and hardware
state. Start with a bounded tool/permission probe; a skipped or failed probe is
not a measured zero. Select captures from stage-specific native rankings and
report achieved coverage. A first-launch sample is not complete-stage coverage.

Required roofline inputs: FLOPs with an explicit accounting recipe, **actual
DRAM read+write bytes**, compatible elapsed time, and same-device/math-mode
calibration. FMA counts as two operations; distinguish scalar/tensor work and
analytic useful work from executed/padded work. Aggregate intensity as
`sum(FLOPs)/sum(bytes)`, never as an average of intensities. Do not pair cold-cache
replay traffic with clean warm-run timing without an explicit qualification.
Logical copy payload bandwidth is not automatically a measured DRAM roof.

### 4. Energy per decision

Destination: `04_energy/decision_energy.json`.

Collect repeated measured-call GPU energy for each workload/device/configuration
needed by the comparison, with explicit CPU/sequence/physical-action endpoint,
telemetry timestamps, cadence, integration rule, window coverage, gaps, power
limits and hardware identity. Keep total GPU energy separate from above-idle
estimates, and establish idle settling before baseline subtraction. GPU energy
does not include CPU/system energy or establish a billing charge.

The earlier Reach A40 run already contains one native power pass; A100 has three.
These can be imported with their sample counts and original scope. They do not
supply missing PushT/TD-MPC2 energy, H200 energy or paired cached-energy results.

## Stage-level energy and power: separate measurement track

Destination: `04_energy/stage_energy.json`.

Stage energy remains requested supporting evidence, separate from required
whole-decision energy. Do **not** estimate it by multiplying decision joules by
stage time share. A 100 ms telemetry cadence cannot resolve short, interleaved
GPU stages. Choose and document either a sufficiently resolved native measurement
or repeated isolated-stage windows with warmup, baseline and overhead controls.
Label isolated-component measurements as such; they cannot be summed into an
observed native decision energy breakdown. Record average/peak watts, sampling
resolution, repeated invocation count, timestamp alignment and uncertainty.

## Each new capture must retain

- `manifest.json`: exact model/task/environment, assets/source hashes, configuration,
  native versus supplementary status, horizon semantics, shapes, precision,
  output boundary, hardware/software and tool versions.
- `status.json` and `budget.json`: scheduled/completed/partial/unsupported steps,
  failure reasons, allocated GPUs, elapsed time and actual billing only if known.
- Raw clean calls, stage intervals, shape census, profiler traces and mappings.
- Counter reports, metric exports, calibration, coverage and formula definitions.
- Raw power samples, decision/stage windows and integration results where collected.
- Correctness/parity records linking instrumented or optimized calls to reference.

`schema.json` defines required fields for integration. Metric values remain null
when unknown; aggregate files start with empty `rows` arrays. Status is carried
separately so an empty table cannot be mistaken for zero cost.

## Collection handoff

The dedicated implementation is now in
[`experiments/reach_final`](../experiments/reach_final/README.md), with preparation,
bounded A40/H200 batch launchers, CPU evidence assembly and explicit package import.
The existing `run-a40-short.sbatch` still omits counters and targets `reach_a40`;
use the new launchers for this collection. New captures write to:

```text
characterization_final_results/captures/dino_wm/reach_v3/a40/run-JOB_ID/
characterization_final_results/captures/dino_wm/reach_v3/h200/run-JOB_ID/
```

The authorized scope is **Reach only, 2.5 hours per GPU**, one A40 and one H200.
The other three workloads require imported evidence. No jobs have been submitted.
Existing evidence references in `existing_evidence.json` are references, not proof
that all required raw captures are available on this branch. The collection uses
the supplementary N64/E8/I3/future-H3 configuration. Selected-invocation counters
and isolated-component energy have explicit limits documented in the new README.
Full-stage counter coverage and native per-stage energy attribution are not
automatically established by these measurements.

Per-run status is stored in `allocation.json`, `phase-status.json`,
`completion.json` and `analysis/acceptance.json`. The prepared manifest is in
`prepared/manifest.json`. These are the implementation equivalents of the generic
status/budget/manifest requirements above.
