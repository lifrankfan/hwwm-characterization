# Reach final characterization collection

Collect DINO-WM Reach-v3 on **one A40 and one H200**, in separate regular batch
jobs with a **2:30:00 wall-time limit each**. Maximum requested GPU allocation is
five GPU-hours total. Existing experiments and result directories are preserved.
The new output root is `characterization_final_results/`.

## Run from the repository root on the cluster

Use the existing Reach environment, populated DINO-WM submodule, trained checkpoint,
validation data and cached DINO weights from the earlier Reach experiments.
These assets are not downloaded or trained by this suite. The default checkpoint
is `outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth`; use
`--checkpoint PATH --config PATH` during preparation if your paths differ.

1. Make Nsight Compute (`ncu`) and Nsight Systems (`nsys`) available through the
   site's module system or explicit `NCU` and `NSYS` executable paths. Inspect:

   ```bash
   .venv/reach/bin/python experiments/reach_final/collect.py tools
   sinfo -h -p gpuA40x4,gpuH200x8 -o '%P %G %l'
   ```

   Both profiler versions must succeed. A40 uses your established `gpuA40x4`
   partition. **H200's `gpuH200x8` and account `bikd-delta-gpu` are templates to
   verify against your site allocation**, not locally confirmed availability.
   Override with `sbatch --partition=ACTUAL_PARTITION --account=ACTUAL_ACCOUNT ...`
   if needed. Partition selection must actually provide the requested GPU;
   the worker checks its device name and requires exactly one visible GPU.

2. Prepare a new, immutable manifest on the login node (no CUDA/model execution):

   ```bash
   CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python experiments/reach_final/collect.py prepare
   ```

   Preparation verifies existing assets/configuration and records hashes, source
   snapshots, packages and profiler versions. It refuses to overwrite an existing
   prepared directory. After changing source/assets, choose a new directory with
   `--prepared PATH` and export `REACH_FINAL_PREPARED=PATH` before submission.

3. Submit the two regular, noninteractive jobs:

   ```bash
   sbatch experiments/reach_final/run-a40.sbatch
   sbatch experiments/reach_final/run-h200.sbatch
   ```

   Each requests one GPU, four CPUs, 32 GiB host memory and 2.5 hours. Both use
   `.venv/reach/bin/python`, overridable with `REACH_PYTHON`. Submit from the
   repository root, and keep the prepared sources/assets unchanged until both
   finish. No job is automatically submitted by a Python command.

4. After completion, export/analyze on CPU with Nsight Systems installed:

   ```bash
   .venv/reach/bin/python experiments/reach_final/assemble.py characterization_final_results/captures/dino_wm/reach_v3/a40/run-A40_JOB_ID --nsys "$(command -v nsys)"
   .venv/reach/bin/python experiments/reach_final/assemble.py characterization_final_results/captures/dino_wm/reach_v3/h200/run-H200_JOB_ID --nsys "$(command -v nsys)"
   ```

   Replace job placeholders. If `nsys` is not on PATH, supply its actual executable
   path. Assembly exits **2** when evidence fails acceptance; it still writes
   diagnostic tables and `analysis/acceptance.json`. `--allow-partial` changes the
   exit code only, not acceptance. Keep `.nsys-rep`, `.ncu-rep`, CSV, JSONL and logs.

5. Integrate the analyzed packages into the deliverable directories:

   ```bash
   .venv/reach/bin/python experiments/reach_final/integrate.py \
     characterization_final_results/captures/dino_wm/reach_v3/a40/run-A40_JOB_ID/analysis/evidence-package.json \
     characterization_final_results/captures/dino_wm/reach_v3/h200/run-H200_JOB_ID/analysis/evidence-package.json
   ```

   Later pass explicitly reviewed packages from the other three workloads to the
   same command. The import registry preserves earlier packages, rejects changed
   imports and duplicate identities, and keeps H200 out of the unified A40 table.
   Moving packages across machines requires updating their capture metadata paths or
   preserving the original directory layout; the raw sources must accompany them.

## Measurements and budget

All new model measurements use the **supplementary comparison configuration**:
N=64 candidates, E=8 elites, I=3 CEM iterations, three history frames and three
future prediction steps (nine predictor calls). This aligns the work counts with
the earlier PushT comparison; it does not make different tasks/checkpoints a
controlled accuracy comparison. The earlier N=300 native Reach setting is not
rerun in this budget. FP32 storage and disabled TF32 are retained.

| Phase | Maximum seconds | Evidence |
|---|---:|---|
| Counter permission/metric probe | 120 | Measured DRAM traffic and timing on a streaming kernel |
| Calibration | 180 | Strict FP32 GEMM throughput references |
| Diagnostics | 600 | Five-seed instrumented parity, three exclusive wall-stage decompositions |
| Native timeline | 600 | Full decision, nested shape/stride NVTX ranges and CUDA kernel correlation |
| History encoder counters | 900 | First candidate-history encoding, excluding goal encoding |
| Four predictor counter captures | 2,400 | Early and late predictor, first-layer attention and first MLP linear |
| Three clean process blocks | 900 | Adaptive warmup, ten decisions/block, drift checks and memory |
| Three paired process blocks | 720 | Five-seed exact parity/block, ten alternating history-reuse pairs/block |
| Power/energy | 600 | Three decision windows and three windows per isolated target |
| **Phase caps total** | **7,020** | Remaining 1,980 seconds reserved for setup/termination margin |

`collect.py plan` prints the machine-readable schedule. Each child process has a
timeout; the launcher has an 8,940-second outer timeout inside Slurm's 9,000-second
limit. Preparation and CPU trace export happen outside the GPU allocation.
These caps guarantee a bounded job, **not that every capture will finish**.

## How evidence is accepted

- Counters profile selected method invocations **inside the original CEM call**.
  They are not a disconnected random-tensor attention microbenchmark. The native
  attention implementation, layouts and precision are retained. Wrapped calls
  must reproduce the exact full CPU action sequence.
- A permission/metric probe runs first. If access fails (for example
  `ERR_NVGPUCTRPERM`), expensive counter captures are marked blocked. Other useful
  phases can finish. Site administrators must enable counter access; the suite
  does not attempt privileged changes or repeated retries.
- Native kernel attribution uses CUDA launch correlation and the innermost
  containing CPU NVTX range, retaining parent identities. It does not incorrectly
  join GPU time to overlapping CPU time. Unmapped kernels remain visible. Kernel
  duration sums are not critical-path wall shares.
- Counter coverage compares kernel names **with multiplicity** against the same
  selected native invocation; at least 95% of its kernel duration must match.
  This is a coverage diagnostic, not proof of identical kernel parameters or
  coverage of every layer, CEM iteration and future step. Whole-stage counter
  coverage remains unknown. Early/late predictor captures expose some layout
  variation; they are not an exhaustive shape sweep.
- Roofline coordinates use measured DRAM read/write bytes, replay kernel time,
  and FP32 thread instruction counts: `FADD + FMUL + 2*FFMA`, with no warp
  multiplier. Unsupported arithmetic is not silently estimated. These are
  **scalar FP32 points**, not total tensor-core/FLOP claims. The built-in
  `SpeedOfLight_RooflineChart` section is also saved when available. Empirical
  GEMM and streaming-bandwidth references are not theoretical hardware peaks.
- Per-stage Amdahl bounds use exclusive synchronized wall shares with hypothetical
  2x stage acceleration and ideal elimination. They are instrumented approximations
  with zero assumed optimization overhead, not observed speedups. Observed history
  reuse pairs are reported separately; TD-MPC2 graph replay requires imported data.
- Power sampling requests 50 ms cadence, using UTC host timestamps. Integration
  clips trapezoids to each measured window, excludes gaps over 0.5 seconds and
  requires at least 99% coverage. Three windows of at least five seconds are
  collected per target. Decision energy is window joules divided by decision count.
  Native inputs are copied with their strides for repeated isolated stage windows.
- Stage windows measure **isolated components**, with no idle subtraction. They
  include telemetry/synchronization effects and hardware sensor averaging. Parent
  predictor captures overlap child attention/GEMM captures and must never be summed
  into an alleged native energy breakdown. Short native-stage energy attribution,
  all pipeline stages, above-idle energy and paired optimized energy remain outside
  this measurement scope.

Profiler option references: [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)
and [NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).

## Remaining integration work and local validation

The other three A40 workloads are **import-only**: TD-MPC2 Cheetah, TD-MPC2 Reach
and DINO-WM PushT. Their packages use the same `scope`, `tables`, `acceptance` and
capture metadata structure as `analysis/evidence-package.json`; required table fields
are documented in `characterization_final_results/schema.json`. Unknown values
must remain null. Importing a package never automatically certifies all four
deliverables. Review task versions, shapes, math modes, input/output boundaries,
counter coverage, parity and both intervention families first.

CPU validation command:

```bash
python -m unittest discover -s experiments/reach_final -p 'test_*.py' -v
```

The local checkout has no populated model submodules, cluster checkpoint/data,
GPU or Nsight runtime. Numerical/contract tests and source/shell syntax can be
validated here; actual model loading, GPU counter permissions, profiler exports,
H200 scheduling and completion within the caps require the cluster run. No new
GPU measurements or jobs have been launched while preparing this suite.
