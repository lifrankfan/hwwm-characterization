# DINO-WM PushT Performance Results: Slide Plan

## Purpose and audience

Create a technical results deck for a hardware-systems audience. The deck should
explain where observation-to-action latency, memory traffic, and energy go in the
DINO-WM planning system on an NVIDIA A100. Keep simulator execution outside the
measurement boundary.

The core deck should contain 13 slides and take about 12 to 15 minutes to
present. Put configuration detail and complete raw tables in an appendix.

## Visual system

- Use a flat, technical layout with one main visual per slide.
- Use the same color for each execution stage throughout the deck: preprocessing
  in gray, DINO encoding in blue, world-model rollout in orange, cost evaluation
  in purple, and CEM update/action selection in green.
- Use native, editable charts and tables. Use screenshots only for Nsight
  timelines and roofline reports, and crop them to the evidence being discussed.
- Use seconds for end-to-end latency, milliseconds for kernels and transfers,
  GiB for capacity, GB/s for bandwidth, watts for power, and joules for energy.
- Show median and p95 latency. State the repeat count (`n=30`) and distinguish
  cold-start measurements from steady-state measurements.
- Avoid pie charts, radar charts, 3D charts, decorative dashboards, and generic
  GPU imagery. Do not use log scales unless the linear chart is unreadable.
- Give result slides evidence-based takeaway titles after the analysis is final.
  Use plain topic titles for setup and methodology slides.

## Core deck

### Slide 1: DINO-WM PushT performance characterization

**Purpose:** Identify the system, workload, hardware, and measurement boundary.

**Visual:** Minimal title slide with a thin execution strip along the bottom:
`observation + goal` to `selected five-action chunk`. Label `NVIDIA A100 40 GB`
and `simulator excluded`. Do not use a stock GPU image.

### Slide 2: Questions answered by the study

**Purpose:** Frame the analysis around four measurable questions: total latency,
stage contribution, kernel bottlenecks, and energy.

**Visual:** Four aligned questions around a small central system label. Use plain
text and thin rules rather than cards or icons. Include a short boundary note:
model quality and simulator time are outside scope.

### Slide 3: Observation-to-action execution path

**Purpose:** Explain the measured system before showing results.

**Visual:** Editable left-to-right pipeline diagram:

`observation/goal preprocessing` to `DINO encoders` to `CEM sampling` to
`world-model rollout` to `cost + elite selection` to `distribution update` to
`selected action chunk`.

Draw a loop around the CEM stages and label the loop count. Place the simulator
outside the diagram in gray with a dashed boundary. Annotate CPU execution, GPU
execution, and host-device transfers only where measurements confirm them.

### Slide 4: Experimental design and measurement layers

**Purpose:** Show the 3 by 3 CEM sweep and explain why clean and instrumented
runs are separate.

**Visual:** A 3 by 3 matrix with samples `{100, 300, 600}` on rows and iterations
`{5, 10, 30}` on columns. Put completion state and full job duration in each
cell. Beside it, use a vertical measurement stack:

1. Clean CUDA-event timing
2. Intrusive per-stage timing with NVTX
3. Nsight Systems timeline
4. Focused Nsight Compute kernel metrics
5. NVML power sampling

Do not combine clean timing and profiler-instrumented timing in one statistic.

### Slide 5: CEM latency scaling

**Purpose:** Quantify how samples and iterations affect steady-state planning
latency.

**Visual:** Native line chart with iterations on the x-axis and median latency on
the y-axis. Use one line per sample count and add p95 whiskers. Direct-label the
three lines rather than using a distant legend. Annotate the approximately linear
iteration scaling only if the completed data supports it across all sample
levels.

Add a small callout with the cold first-call latency range. Do not mix cold-start
points into the steady-state lines.

### Slide 6: Total job time versus one planning call

**Purpose:** Reconcile scheduler-visible runtime with the latency of one
observation-to-action decision.

**Visual:** One waterfall for a representative/default configuration showing
environment setup, model load, warmup, measured planning repetitions, and final
serialization. Add a compact comparison marker for Slurm elapsed time. Use a
second, smaller waterfall for the largest configuration only if it adds a
different conclusion.

### Slide 7: Planning-stage latency breakdown

**Purpose:** Identify which stages dominate and how the breakdown changes with
CEM scale.

**Visual:** 100% stacked bars for low, representative, and high CEM points, with
an adjacent absolute-time stacked bar for each point. Use the fixed stage colors.
Show preprocessing, encoding, sampling, world-model rollout, cost evaluation,
elite/update, and action selection. Label stages below 3% outside the bar or
combine only when the raw instrumentation cannot separate them.

This slide requires intrusive stage measurements and must not be inferred from
the clean timing sweep.

### Slide 8: CPU, GPU, and memory-transfer behavior

**Purpose:** Show capacity use and interaction between host and device.

**Visual:** Split composition:

- Left: grouped bars for peak GPU allocated memory, GPU reserved memory, and CPU
  peak RSS across CEM configurations.
- Right: CPU/GPU swimlane excerpt from Nsight Systems with H2D and D2H transfers
  highlighted and labeled with duration and bytes.

Add a small transfer summary table only if there are multiple meaningful copy
types. Do not treat reserved GPU memory as active tensor memory.

### Slide 9: GPU timeline and kernel concentration

**Purpose:** Connect the stage-level view to actual GPU execution.

**Visual:** Cropped Nsight Systems timeline for one representative planning call,
with NVTX stage ranges above CUDA kernels. Below it, use a Pareto chart of kernel
families by total GPU time with a cumulative-time line and a marked 95% cutoff.

Group templated kernel names into stable families such as GEMM, convolution,
attention, reduction, sorting/top-k, and elementwise operations. Preserve a raw
kernel-name table in the appendix.

### Slide 10: Compute and memory characteristics of dominant kernels

**Purpose:** Determine whether the expensive kernels are limited by arithmetic,
memory bandwidth, latency, or launch overhead.

**Visual:** Native roofline scatter plot. Use arithmetic intensity on the x-axis
and achieved performance on the y-axis. Size each point by total kernel time and
color it by execution stage. Label only the dominant kernel families.

Place a narrow table beside the plot with achieved occupancy, DRAM bandwidth,
L2 hit rate, tensor-core utilization, and the primary stall reason for the top
kernels. Use Nsight Compute metrics from a few representative calls, not all 30
repetitions.

### Slide 11: Power and energy by planning stage

**Purpose:** Separate instantaneous power from total energy cost.

**Visual:** Top half: GPU power versus time for one representative call, aligned
with colored NVTX stage bands. Bottom half: stacked energy bars by stage for low,
representative, and high CEM points. Show both total joules and dynamic joules
after subtracting the measured idle baseline.

If CPU energy counters are unavailable on Delta, show CPU utilization and memory
instead and state the limitation. Do not estimate CPU energy from utilization.

### Slide 12: CEM compute-cost surface

**Purpose:** Summarize the hardware cost of changing samples and iterations.

**Visual:** Two aligned 3 by 3 heatmaps using identical row and column order:
median latency and energy per selected action. Add a third heatmap for peak GPU
memory only if it changes materially across configurations.

Do not label a configuration "optimal" without a task-quality or success metric.
The study can identify the least expensive configuration and scaling trends, but
cannot establish the best planning configuration algorithmically.

### Slide 13: Findings and edge-device implications

**Purpose:** Close with the measured bottlenecks and what they imply for future
hardware work.

**Visual:** Three evidence-backed findings on the left, each paired with its key
number. On the right, use a compact bottleneck-to-design-response mapping, such
as memory-bound rollout to bandwidth pressure or launch-bound CEM operations to
kernel fusion opportunities.

Treat Jetson implications as qualitative unless the model is measured on a
Jetson or projected with an explicit roofline and memory-capacity model. End
with the next experiment rather than an unsupported performance prediction.

## Appendix

### A1: Hardware and software environment

**Visual:** Editable two-column table covering GPU, CPU allocation, framework,
CUDA, checkpoint hash, precision, and profiler versions.

### A2: Complete sweep results

**Visual:** Editable table with all nine CEM configurations, job elapsed time,
cold first call, median, p95, p99, GPU memory, CPU RSS, mean power, and energy.

### A3: Profiler configuration and metric definitions

**Visual:** Compact table defining the Nsight Systems trace domains, Nsight
Compute metric sets, NVML sampling interval, idle baseline procedure, and
measurement boundaries.

### A4: Kernel details and limitations

**Visual:** Ranked kernel table followed by short limitations: synthetic
simulator-shaped inputs, simulator excluded, FP32 released path, profiler
overhead, NVML sampling resolution, and results specific to an A100 40 GB.

## Data required before final slide production

- Completed clean sweep JSON for all nine CEM configurations.
- Intrusive per-stage timing JSON for low, representative, and high points.
- Nsight Systems reports and exported CUDA/NVTX/kernel statistics.
- Nsight Compute reports for kernels covering at least 95% of GPU time.
- NVML timestamped power logs plus an idle-power baseline.
- CPU RSS/utilization logs and CPU energy only if Delta exposes a valid counter.
- Slurm accounting records for complete job duration and node assignment.

## Production and quality checks

1. Freeze a single results table and derive every chart from it.
2. Mark missing metrics as pending; never replace them with estimates in a
   results chart.
3. Build charts as editable slide objects and keep raw-profiler screenshots
   legible at presentation scale.
4. Add short source notes containing job IDs, result paths, and profiler report
   names to the relevant slides.
5. Render every slide and inspect titles, labels, units, clipping, and color
   consistency before delivery.
6. Verify that the spoken takeaway on each results slide follows directly from
   the displayed evidence.
