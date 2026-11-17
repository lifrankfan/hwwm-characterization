# Reach-v2 characterization

This harness was adapted from the existing neighboring TD-MPC2 checkout's eager profiling implementation. The model source remains the repository's pinned `tdmpc2` submodule. `TDMPC2_ROOT` can override that source root; checkpoints and real replay inputs are explicit arguments. The original core Cartesian sweep is available for compatibility but is **not used** by this study.

The study follows `docs/profiling/FOUR_TASK_CHARACTERIZATION_AGENT_PLAN.md`, scoped to Reach-v2. `capture.sbatch` contains this deployment's environment and asset paths. `run_study.py` runs validation, empirical calibration, three independent 100-call clean blocks, first-step calls, exclusive stages, memory, operator shapes, Nsight Systems, one bounded counter probe, one-variable candidate/iteration sweeps, and power. Each process is capped at four minutes, the workflow at 23 minutes, and the allocation at 25 minutes. No training is performed.

CPU validation, from this directory:

```bash
/u/mbove/miniconda3/envs/tdmpc2/bin/python -m unittest discover -s profiling/tests -v
```

Launch from the repository root (use new output directories for a new study):

```bash
sbatch --partition=gpuA100x4 --output=results/tdmpc2/reachv2/a100/2026-10-18/slurm-%j.out profiling/tdmpc2/reachv2/capture.sbatch "$PWD/results/tdmpc2/reachv2/a100/2026-10-18"
sbatch --partition=gpuA40x4 --output=results/tdmpc2/reachv2/a40/2026-10-18/slurm-%j.out profiling/tdmpc2/reachv2/capture.sbatch "$PWD/results/tdmpc2/reachv2/a40/2026-10-18"
```

Clean timings include CPU observation → GPU planning → CPU normalized physical action. They exclude environment stepping and NumPy conversion/delivery. Native GPU planning and transfer leaves are reported separately in intrusive stage captures; their event sums must not be substituted for clean latency. Replay warm-start state follows the prior replay decision, with a bootstrap before each block, and is not a closed-loop quality evaluation.

Raw artifacts are under ignored `results/`; durable manifests, tables, notes and figures are under `experiments/`. To regenerate the study summary after collection:

```bash
/u/mbove/miniconda3/envs/tdmpc2/bin/python profiling/tdmpc2/reachv2/summarize_study.py
```

`analyze_planner_profiles.py` also supports Nsight SQLite import, kernel selection, and detailed per-device reports. Counter coverage, unavailable capabilities and quality limitations must remain explicit. Calibration uses analytic GEMM work and streaming-copy bytes; it does not establish planner DRAM traffic.

## Candidate-count follow-up

The follow-up captures **N=256,512,1024 on both devices**, including a fresh N=512 control in each allocation. Other planner settings, checkpoint, replay bank, precision, and CPU-thread count are held fixed. Every device/N pair has:

- The 16-case native/staged equivalence suite.
- Three independent clean processes with 100 measured calls each.
- Three independent stage processes with 30 measured calls each and a matched clean reference to quantify instrumentation overhead.
- One operator/shape trace, one separate memory pass, and three Nsight timeline calls in one capture.

Candidate order rotates between the independent clean/stage blocks. Stage shares use exclusive event intervals, not clean latency. Block ranges show observed variation, not confidence intervals. The Nsight calls share a process and are not independent blocks.

Launch from the repository root with fresh output paths:

```bash
mkdir -p results/tdmpc2/reachv2/candidate-scaling
sbatch --partition=gpuA100x4 --output=results/tdmpc2/reachv2/candidate-scaling/a100-%j.out profiling/tdmpc2/reachv2/candidate_capture.sbatch "$PWD/results/tdmpc2/reachv2/candidate-scaling/a100"
sbatch --partition=gpuA40x4 --output=results/tdmpc2/reachv2/candidate-scaling/a40-%j.out profiling/tdmpc2/reachv2/candidate_capture.sbatch "$PWD/results/tdmpc2/reachv2/candidate-scaling/a40"
```

The allocation cap is 20 minutes per device; the runner budget is 18 minutes. `PYTHON_BIN`, `CHECKPOINT`, and `INPUT_BANK` environment variables override this site's defaults. The runner stops if correctness, clean timing, stage attribution, shapes, or memory fail. Nsight failures remain in the phase ledger and are checked during analysis. If optional stats export encounters the known SQLite timestamp check, analysis recovers stats directly from SQLite without rerunning the workload.

Regenerate the candidate report and figures:

```bash
python profiling/tdmpc2/reachv2/analyze_candidates.py
```

Use `--raw`, `--output`, and `--jobs` for a different study. Results are separate from the initial study under `experiments/tdmpc2/reachv2/2026-10-18-candidates/`. Capture-time modified-source hashes and exact commands are preserved in each device's `source_hashes.json` and `phases.json`.

## Core completion pass and requirement audit

The [main report](../../../experiments/tdmpc2/reachv2/2026-10-18-completion/report.md) adds warmup convergence; three-process native/CPU/NumPy boundary timing; three-process I=3/6/12 clean timing and stages; exact ATen shapes/strides/dtypes; resident/live memory; strict-FP32 compute/DRAM roofs; baseline energy; and the already measured `inference_mode` runtime experiment. The supplement validates every iteration's candidate values, elite indices/actions, weights, mean and standard deviation, then collects bounded stage counters. **Precision sensitivity and task quality are deferred by explicit user instruction.**

```bash
source /u/mbove/setup_tdmpc2.sh
sbatch --partition=gpuA100x4 profiling/tdmpc2/reachv2/completion_capture.sbatch /absolute/fresh/a100
sbatch --partition=gpuA40x4 profiling/tdmpc2/reachv2/completion_capture.sbatch /absolute/fresh/a40
# Each supplement follows its corresponding completion allocation.
sbatch --partition=gpuA100x4 --dependency=afterany:JOB_ID profiling/tdmpc2/reachv2/supplement_capture.sbatch /absolute/fresh/a100-supplement
sbatch --partition=gpuA40x4 --dependency=afterany:JOB_ID profiling/tdmpc2/reachv2/supplement_capture.sbatch /absolute/fresh/a40-supplement
python profiling/tdmpc2/reachv2/analyze_completion.py
```

Completion jobs have one-hour allocation limits and 55-minute runner limits; supplements have 25-minute limits and a 15-minute counter phase. `PYTHON_BIN`, `CHECKPOINT`, and `INPUT_BANK` override deployment defaults. The supplement expects its main output as a sibling without the `-supplement` suffix. It skips successful existing counter captures, skips the suite after a failed probe, and stops on driver-resource failure. Always use fresh output directories.

The original main jobs were stopped after the user deferred precision and quality; the queued supplement was narrowed before it ran. Captured source versions and `scope_change.json` preserve that history. Raw precision/quality files are retained but excluded from the current report. Legacy quality files used hand-body distance, which is not the native Reach TCP distance; no quality conclusion is drawn from them.

The CPU suite includes direct per-iteration source-algorithm equivalence and counter-unit/FMA tests. Offline analysis exports nine applicable PNG/PDF figures, source tables, achieved counter coverage, physical/account budgets, a requirement audit and a common stage summary. Figure 9 is deferred. Counter replay rates use replay time with replay traffic; native kernel time and clean latency remain separate.

## A40 stage energy and shape follow-up

`run_stage_energy.py` captures all native ATen operator shapes and measures the
seven reporting groups as sustained isolated fixtures. It extracts the group
operations from `profiling/stages.py`, captures inputs from one real replay
decision, and requires exact outputs and RNG/planner state at all 27 group
occurrences before measuring energy. Proposal preparation excludes comparison
of candidate slots that are deliberately uninitialized until sampling.

Each energy bundle executes all occurrences of one group from the captured
decision. Three consecutive blocks per group are integrated using the existing
power sampler with resident idle baselines. These are **isolated-stage energy
estimates**, not additive native stage energy. Fixed inputs, resident fixtures,
cache reuse, dependencies and Python dispatch differ from the native planner.
The full shape census comes from a separate native staged pass.

Submit from the repository root with a fresh output path:

```bash
sbatch --output=results/tdmpc2/reachv2/stage-energy/a40-%j.log \
  profiling/tdmpc2/reachv2/stage_energy_capture.sbatch \
  "$PWD/results/tdmpc2/reachv2/stage-energy/UNIQUE_RUN_ID"
```

The batch script requests one A40 for at most 12 minutes and uses the existing
external TD-MPC2 checkout (same pinned base revision; modified source hashes
are recorded). It never allocates A100s. Confirm current accounting before a
rerun. The log parent directory must exist. Raw power, integration windows,
validation, extracted stage operations, metadata and shapes remain under the
chosen output path. Successful completion automatically writes durable CSVs,
JSON and `report.md` under `experiments/tdmpc2/reachv2/stage-energy/UNIQUE_RUN_ID/`.
