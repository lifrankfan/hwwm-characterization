# DINO-WM End-to-End Performance Characterization Plan

## Status

- Target system: pretrained DINO-WM, beginning with PushT
- Primary GPU: one NVIDIA A100 on UIUC Delta
- Training or checkpoint modification: prohibited
- Architecture changes: prohibited
- Approved runtime variables: CEM sample count and optimization iteration count
- Execution status: approved

## Objective

Characterize the latency, compute, memory, data movement, power, and energy of
the pretrained DINO-WM decision path. The primary measurement begins when a
current simulator observation and goal observation are available and ends when
the planner returns the selected action chunk. PushT is characterized first;
later environments begin only after the PushT analysis is complete.

The study is descriptive rather than a task-quality optimization. CEM settings
are therefore called **hardware operating points**, not algorithmically optimal
settings. Task success, reward, and model retraining are outside scope.

## Baseline

The baseline is the released pretrained PushT checkpoint and the checked-out
DINO-WM source at the repository's recorded submodule commit. The model's
default precision and PyTorch eager execution are retained. There is no
separate released compiled DINO-WM implementation; compilation is not part of
the initial baseline.

Two published configurations anchor the CEM experiments:

- Paper latency reference: 100 samples and 10 CEM iterations.
- Repository PushT reference: 300 samples and 30 CEM iterations.

Other planner parameters remain fixed at their released PushT values:

- Planning horizon: 5 model steps.
- Elite count: 30.
- Action chunk returned by the planner: 5 actions.
- Objective: final predicted latent-to-goal latent MSE.
- Weights and architecture: unchanged.

References:

- [DINO-WM paper](https://arxiv.org/abs/2411.04983)
- [DINO-WM repository](https://github.com/gaoyuezhou/dino_wm)

## Measurement boundaries

### Primary end-to-end boundary

`current observation + goal observation -> selected five-action chunk`

Included:

1. CPU observation conversion, normalization, resize, crop, and normalization.
2. Host-to-device transfers.
3. Goal-observation DINOv2 encoding.
4. CEM distribution initialization.
5. Candidate action sampling.
6. Candidate observation expansion.
7. DINO-WM latent rollout for every candidate.
8. Goal objective evaluation.
9. Sorting, elite selection, and distribution update.
10. Final selected action-chunk extraction.
11. Framework launch and synchronization overhead inside the boundary.

Excluded:

- Simulator stepping, resetting, rendering, and video recording.
- Dataset or video file I/O.
- Weights download and training.
- Experiment logging to external services.
- Task success evaluation.

### Secondary boundaries

- Cold process startup, imports, checkpoint loading, and first inference.
- Warm single planner invocation.
- Sum and distribution of planner invocations across a prerecorded observation
  sequence, if such a sequence is available without timing the simulator.
- Isolated world-model rollout and its internal encoder/predictor stages.

## Stage decomposition

NVTX ranges and separate intrusive timing runs use the following hierarchy:

1. `preprocess`
   - NumPy-to-Tensor conversion
   - NHWC-to-NCHW conversion
   - Resize and center crop
   - Pixel normalization
   - Proprioception normalization
2. `h2d`
   - Current observation transfer
   - Goal observation transfer
3. `goal_encode`
   - DINOv2 visual encoder
   - Proprioception encoder
4. `cem_init`
   - Mean and variance allocation
5. `cem_iteration[i]`
   - Candidate observation and goal expansion
   - Random candidate generation
   - `world_model_rollout`
     - Initial observation DINOv2 encode
     - Action/proprioception encoding
     - Transformer predictor step 1 through step 5
     - Latent concatenation and action replacement
   - Objective calculation
   - Sort and top-k selection
   - Elite mean and standard-deviation update
   - Host synchronization caused by scalar extraction, if present
6. `action_select`

The released implementation re-encodes the sample-expanded current observation
inside every CEM iteration. This behavior is retained for the baseline and
measured explicitly. Any cached-encoding implementation is a future
optimization experiment, not a baseline result.

## Experiment matrix

### CEM scaling

Run the full Cartesian product:

| Samples | Iterations |
|---:|---:|
| 100 | 5, 10, 30 |
| 300 | 5, 10, 30 |
| 600 | 5, 10, 30 |

For every point:

- Record a cold first call separately.
- Perform warm-up calls before steady-state measurement.
- Collect 30 steady-state repetitions when memory capacity permits.
- Record mean, median, standard deviation, minimum, maximum, p50, p90, p95,
  and p99 wall and CUDA time.
- Record peak allocated and reserved CUDA memory.
- Record CPU RSS and process CPU time.
- Record any out-of-memory result as a capacity finding; do not silently change
  the algorithm or retry with chunking.

### Deep-profile operating points

- Low: 100 samples x 5 iterations.
- Paper reference: 100 x 10.
- Repository reference: 300 x 30.
- High: 600 x 30, only if it fits the A100 without changing the algorithm.

## Timing methodology

Clean timing and profiler collection are separate jobs.

- End-to-end CPU-visible latency: `time.perf_counter_ns()` around the complete
  boundary with CUDA synchronization immediately before and after it.
- GPU elapsed time: CUDA events around GPU-bearing regions.
- Intrusive stage timing: explicit synchronization at stage boundaries in a
  dedicated run; never mixed with clean latency statistics.
- Cold measurements: new process and first invocation.
- Warm measurements: stable model, allocator, and CUDA context after warm-up.
- GPU clocks and power policy: normal Delta defaults, recorded for each job.

## GPU kernel analysis

### Nsight Systems

Collect CUDA API, kernel, memory-copy, NVTX, OS runtime, and CPU scheduling data.
Use the trace to quantify:

- GPU busy and idle fractions.
- Kernel-launch gaps and CPU launch bottlenecks.
- Synchronization sites.
- Host-to-device and device-to-host transfers.
- Per-stage kernel totals.
- Repeated work across CEM iterations.
- Kernel launch count and duration distributions.

### Nsight Compute

Analyze kernels accounting for at least 95% of GPU execution time at each deep
profile point. Collect, subject to tool and permission availability:

- SM and tensor-core utilization.
- Achieved occupancy.
- Warp issue and stall reasons.
- DRAM, L2, and L1/TEX throughput.
- Arithmetic intensity and roofline placement.
- FLOP mix and instruction mix.
- Memory transaction efficiency.
- Register and shared-memory pressure.

Replay overhead is kept out of clean timing and energy results.

## CPU and host-memory analysis

Collect:

- Process user/system CPU time.
- CPU utilization and thread count.
- Peak and time-series resident memory.
- Voluntary/involuntary context switches and page faults.
- Cycles, instructions, IPC, cache references, and cache misses through `perf`
  when Delta permissions permit.
- CPU scheduling and CUDA launch behavior from Nsight Systems.

## Data movement and memory

Measure:

- Input tensor bytes before and after preprocessing.
- Pageable and pinned H2D transfer microbenchmarks.
- Synchronous and non-blocking H2D variants as diagnostic measurements.
- D2H scalar and final-action transfers.
- CUDA memory allocated/reserved before model load, after model load, and at
  single-call peak.
- Memory scaling with CEM samples and iterations.
- Nsight-reported transfer duration and bandwidth.

Diagnostic transfer variants do not replace the released baseline path.

## Power and energy

Use NVML/`nvidia-smi` time-series sampling to record board power, clocks,
utilization, temperature, and memory use. Integrate power over time to obtain:

- Joules per planner call.
- Joules per CEM iteration.
- Joules per candidate trajectory.
- Average and peak GPU power.
- Total and idle-subtracted dynamic energy.

Short stages are repeated in dedicated windows long enough to exceed the power
sampler's temporal resolution. Stage-level energy is reported as an estimate
with the sampling interval and uncertainty disclosed.

Use RAPL for CPU package energy only if exposed to the job. If unavailable,
report CPU energy as unavailable rather than estimating it. GPU and CPU energy
are never combined unless both are directly measured over matching boundaries.

## Portability interpretation

A100 results support a qualitative edge-device assessment using:

- Model and activation working-set size.
- Arithmetic intensity and bandwidth demand.
- Kernel launch count and CPU dependence.
- Tensor-core and precision dependence.
- Transfer volume.
- Planner scaling with sample and iteration count.
- Energy per candidate and per CEM iteration.

These results do not constitute a Jetson Nano benchmark. Final Jetson latency,
memory capacity, thermal throttling, and energy claims require execution on
physical Jetson hardware.

## Reproducibility artifacts

Each job records:

- Git repository and DINO-WM submodule commits.
- Checkpoint path, size, and cryptographic digest.
- Slurm job ID, node, allocation, and final accounting.
- GPU name, UUID, driver, clocks, power limit, and temperature.
- CPU model, allocated cores, and memory.
- Python, PyTorch, CUDA, cuDNN, Nsight Systems, and Nsight Compute versions.
- Full command line and planner configuration.
- Raw per-repetition data in JSON or JSONL.
- NVML samples in CSV.
- Nsight reports and exported statistics.
- Human-readable summary tables and plots.

## Execution sequence

1. Validate checkpoint, configuration, environment, and profiler tools without
   allocating a GPU.
2. Run a short A100 pilot at 100x5, 100x10, and 300x30 to validate correctness,
   memory, timing, and power collection.
3. Run the full 3x3 clean timing and memory sweep.
4. Analyze scaling and select dominant stages and kernels.
5. Collect Nsight Systems traces at the deep-profile points.
6. Collect focused Nsight Compute metrics for kernels covering at least 95% of
   GPU time.
7. Run CPU counter, transfer, and stage-energy experiments.
8. Consolidate raw artifacts and produce the PushT findings report.
9. Review PushT conclusions before moving to other released environments.

## Acceptance criteria

- The primary boundary excludes simulator execution and external logging.
- Clean timing contains no Nsight or per-stage synchronization overhead.
- Paper and repository CEM reference points are both measured.
- Every result is tied to a commit, checkpoint digest, job, node, and command.
- Percentages reconcile to measured totals, with profiler overhead disclosed.
- OOM, unavailable counters, and unsupported profiler metrics are reported
  explicitly.
- No architecture, weights, or training behavior is changed.
