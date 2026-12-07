# TD-MPC2 Cheetah Run characterization

The Cheetah Run harness reproduces the Reach-v2 baseline, candidate scaling, completion, and counter supplement on Delta A100 and A40, plus isolated stage energy and native operator shapes on A40. It uses the seed-1 model-size-5 checkpoint, one shared 64-observation native DeepMind Control trajectory, and eager strict FP32. The native wrapper emits 17 state values and accepts 6 actions. Each decision advances two simulator steps.

## Environment and launch

Submit from the repository root. Each launcher uses the Slurm account `bche-delta-gpu` and sources `setup_capture.sh`. Capture uses `/u/czhu3/.conda/envs/tdmpc2/bin/python`, the repository's `tdmpc2` checkout, and `tdmpc2/checkpoints/cheetah-run-1.pt`. The default replay path is `results/tdmpc2/cheetah/$RUN_ID/inputs/cheetah-run.pt`. Set `PYTHON_BIN`, `TDMPC2_ROOT`, `CHECKPOINT`, or `INPUT_BANK` to override these locations. Delta's standalone Nsight Systems and CUDA 12.9 Nsight Compute paths can be overridden with `NSYS_BIN` and `NCU_BIN`.

```bash
export RUN_ID=unique-cheetah-run
harness="$PWD/profiling/tdmpc2/cheetah/reachv2"
raw="$PWD/results/tdmpc2/cheetah/$RUN_ID"
mkdir -p "$raw/logs"
sbatch --output="$raw/logs/preflight-%j.out" "$harness/preflight_capture.sbatch" "$raw/preflight"
```

After preflight succeeds, copy `preflight/environment.json` into the run root as `environment.json`. Record each submitted job in `jobs.tsv` in the raw run root, with phase, device, and numeric job ID in three tab-delimited columns.

| Phase | Script | Partition | Capture path relative to raw run root |
|---|---|---|---|
| preflight | `preflight_capture.sbatch` | `gpuA100x4` | `preflight` |
| baseline | `capture.sbatch` | `gpuA100x4`, `gpuA40x4` | `baseline/a100`, `baseline/a40` |
| candidate-scaling | `candidate_capture.sbatch` | `gpuA100x4`, `gpuA40x4` | `candidate-scaling/a100`, `candidate-scaling/a40` |
| completion | `completion_capture.sbatch` | `gpuA100x4`, `gpuA40x4` | `completion/a100`, `completion/a40` |
| supplement | `supplement_capture.sbatch` | `gpuA100x4`, `gpuA40x4` | `completion/a100-supplement`, `completion/a40-supplement` |
| stage-energy | `stage_energy_capture.sbatch` | `gpuA40x4` | `stage-energy/a40` |

Pass the appropriate absolute capture path as the sole argument to each batch script. Submit each supplement after its corresponding completion job succeeds. Use fresh output paths. If calibration or a timeline capture requires a retry, `recovery_capture.sbatch` accepts a device and one or more of `baseline`, `candidate-scaling`, and `completion`. It preserves original phase directories before recapturing.

## Reports and verification

Delta's module Python provides NumPy and Matplotlib for report generation. The stage-energy job writes its report after successful capture.

```bash
module load pytorch-conda
/sw/rh9.4/user/python/conda-env/pytorch-2.8-cu128/bin/python "$harness/analyze_run.py" "$RUN_ID"
(cd "$harness" && /u/czhu3/.conda/envs/tdmpc2/bin/python -m unittest discover -s profiling/tests -v)
```

Reports and tables land in `experiments/tdmpc2/cheetah/$RUN_ID`. Clean timing measures the CPU-state to CPU-action boundary with separate native GPU and NumPy delivery measurements in the completion study. Exclusive CUDA event intervals include instrumentation and launch gaps. Counter replay uses its own timing and traffic. Isolated stage energy holds fixture inputs fixed and describes each group's sustained measurement; the bundles cannot be summed into native planner joules. Precision sensitivity, closed-loop quality, and Figure 9 follow the deferred scope of the Reach-v2 reference.
