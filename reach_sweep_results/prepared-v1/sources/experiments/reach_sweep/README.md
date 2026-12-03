# Reach A40 sweep: two separate one-hour jobs

This experiment preserves `reach_final` and `reach_comparison`. It reuses their native Reach planner and profiling helpers without editing them. All new captures go under `reach_sweep_results/`.

**Exactly two allocations, each requesting one A40 for at most 01:00:00. Maximum aggregate allocation: two GPU hours.** Queue waiting is separate from execution time. No jobs are submitted automatically.

## Configurations

| ID | Candidates N | Iterations I | Future horizon H | Elites E | Predictor calls/decision |
|---|---:|---:|---:|---:|---:|
| n64-i3 | 64 | 3 | 3 | 8 | 9 |
| n16-i3 | 16 | 3 | 3 | 8 | 9 |
| n64-i1 | 64 | 1 | 3 | 8 | 3 |
| n256-i3 | 256 | 3 | 3 | 8 | 9 |
| n64-i6 | 64 | 6 | 3 | 8 | 18 |

History stays at three frames. The supplied action sequence length is five. Precision is FP32 with TF32 disabled. The boundary is CPU observations/goal to the first physical CPU action, excluding simulation, rendering and loading. These are one-variable sweeps, not a full N x I grid.

## What the two jobs attempt

1. **measurements:** all five configurations, three independent clean processes with six measured calls each; peak memory; three instrumented decisions and one exact staged/native parity seed per configuration; one shape/NVTX/Nsight Systems trace; three whole-decision power windows; then isolated history-encoder, early/late predictor, attention and GEMM power windows. Each power window lasts at least five seconds and records its invocation count.
2. **counters:** a permission/metric probe and empirical calibration, then five selected invocation targets for every configuration. Attention and GEMM across all configurations come first, followed by history encoder and early/late predictor. Counter captures use scalar FP32 instruction counts, DRAM bytes and duration, with the fixed `--print-units base` CLI. No expensive additional section suite is enabled.

This is a **bounded attempt**, not a guarantee that all 25 counter captures or all isolated energy windows finish. Completed records survive phase timeouts. A failed probe blocks further counter attempts and is recorded. Clean warmup is capped at 15 calls; failure to converge is retained and prevents acceptance as a stable baseline. Six calls/process are for means/medians and block variation, not reliable tail percentiles. The earlier history-reuse results remain separate; this budget does not repeat paired interventions or task-quality evaluation.

Per-phase caps total 3,255 seconds for measurements and 3,090 seconds for counters. The controller stops scheduling work before 3,480 seconds; the shell timeout is 3,540 seconds plus at most five seconds for termination; Slurm provides the final 3,600-second cap. Preparation, CPU tests and result export run outside GPU allocations.

## 1. Prepare on the login node

Start in the repository root after pulling these files. Use the existing working Reach virtual environment, checkpoint, validation data, cached DINO weights and submodule changes. Do not reuse a `prepared-reach-final-*` directory: this sweep needs its own manifest.

```bash
.venv/reach/bin/python -m unittest discover \
  -s experiments/reach_sweep -p 'test_*.py' -v

.venv/reach/bin/python experiments/reach_sweep/collect.py tools

export REACH_SWEEP_PREPARED="$PWD/reach_sweep_results/prepared-v1"
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python \
  experiments/reach_sweep/collect.py prepare \
  --prepared "$REACH_SWEEP_PREPARED"
```

Preparation verifies assets and saves hashes; it does not use a GPU. Existing prepared directories are never overwritten. If the prepared snapshot already exists or sources change, choose `prepared-v2` and use that same path for both jobs.

Optional: inspect the complete phase plan without loading models:

```bash
.venv/reach/bin/python experiments/reach_sweep/collect.py plan
```

## 2. First separate interactive-queue job: measurements

Run this from the repository root on the login node. It requests an allocation and runs the script directly; an interactive shell is not needed.

```bash
srun --account=bikd-delta-gpu --partition=gpuA40x4-interactive \
  --nodes=1 --ntasks=1 --gpus-per-node=1 --cpus-per-task=4 \
  --mem=32G --time=01:00:00 --job-name=reach-sweep-meas \
  bash experiments/reach_sweep/run-part.sh measurements
```

Record the job ID printed by Slurm. This part writes:

```text
reach_sweep_results/captures/measurements-run-JOB_ID/
```

## 3. Second separate interactive-queue job: counters

After the first allocation exits, request a new allocation with this command. If opening a new login session, re-export `REACH_SWEEP_PREPARED` to the same absolute prepared path first. Keep the repository and assets unchanged between jobs.

```bash
srun --account=bikd-delta-gpu --partition=gpuA40x4-interactive \
  --nodes=1 --ntasks=1 --gpus-per-node=1 --cpus-per-task=4 \
  --mem=32G --time=01:00:00 --job-name=reach-sweep-ncu \
  bash experiments/reach_sweep/run-part.sh counters
```

This part writes `reach_sweep_results/captures/counters-run-JOB_ID/`. Both commands must request separate allocations; do not run them inside one existing one-hour allocation. Each job exits when its work finishes, so it may use less than one hour. This experiment has no automatic retries or third job.

## 4. Assemble results on CPU after both allocations end

Substitute the two actual job IDs. Supplying Nsight Systems exports native kernel/shape correlation on CPU; this can take several minutes and needs no GPU allocation.

```bash
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python experiments/reach_sweep/report.py \
  reach_sweep_results/captures/measurements-run-MEAS_JOB_ID \
  reach_sweep_results/captures/counters-run-NCU_JOB_ID \
  --nsys "$(command -v nsys)"
```

If `nsys` is not on PATH, use the absolute executable path printed by `collect.py tools`. Omitting `--nsys` still exports other tables and shapes, but kernel correlation/coverage remains missing.

The report verifies both parts used the same prepared snapshot and A40 hardware. It writes under `reach_sweep_results/analysis/`:

- `README.md`, `summary.json`, `phase_coverage.json`: completion and evidence gaps per configuration.
- `latency.csv`, `memory.csv`: independent-process medians, stability flags and peak allocated/reserved bytes.
- `stages.csv`: per-decision instrumented stage times, shares and qualified Amdahl bounds.
- Configuration-specific `shapes.json` and `native_kernels.csv`: stage/shape/kernel correlation where Nsight export succeeds.
- `energy.csv`: measured GPU joules/window and per invocation, power, sample coverage, native versus isolated scope.
- `counter_kernels.csv`, `counter_coverage.csv`: selected scalar roofline samples and achieved native-invocation coverage.

Every CSV also has a JSON equivalent. Empty fields mean unavailable, not zero. No plots are generated during the GPU allocation.

## Interpretation

Whole-decision energy is integrated GPU power divided by the recorded number of decisions; no idle baseline is subtracted. Isolated energy is per selected invocation, not native per-stage energy attribution. Predictor parents include attention/GEMM children, so neither energy nor counter targets are additive. Counter replay is separate from native latency, and low arithmetic intensity alone does not establish bandwidth saturation. Stage wall shares and native kernel-duration shares have different denominators. Calibration is from the counter allocation; clocks may differ from the measurement allocation.

Prioritize completed stage/shape/energy comparisons and clearly disclose partial counter captures. Report failed warmup/drift gates rather than treating a completed process as a validated measurement. A clean exit from `report.py` means export succeeded, not that the experiment obtained every requested measurement.
