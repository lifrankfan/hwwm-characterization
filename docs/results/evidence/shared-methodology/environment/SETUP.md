# Inference setup and profiling

For the GPU research study, follow the [research plan](../../cross-model-comparisons/platform-study/gpu-research-plan.md)
and [study execution protocol](../../cross-model-comparisons/platform-study/gpu-study-protocol.md). Retained run locations,
data access, and current validity limits are in the [engineer handoff](../../cross-model-comparisons/platform-study/run-data.md). The study uses
independent process blocks, controlled replay, convergence gates, and separate
native attribution. The compact profiler below remains useful for installation
checks and isolated stage measurements.

Run from the repository root. Requires Linux x86-64, conda, curl, unzip, and an NVIDIA GPU. On Delta, first run `module load miniforge3-python`.

## Files

| File | Purpose |
| --- | --- |
| `setup/dino.yaml` | Tested DINO-WM Python and package versions |
| `setup/tdmpc2.yaml` | Tested TD-MPC2 Python and package versions |
| `setup/dino-pusht.patch` | Pin compatible DINOv2; avoid unused PointMaze imports |
| `benchmarks/profile_inference.py` | Stage and end-to-end inference profiling |
| `benchmarks/profile.sbatch` | Submit safely and run the profiler on Delta |

## Install

```bash
export ROOT="$PWD"
export CONDA_PKGS_DIRS="$ROOT/.cache/conda"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
git submodule update --init --recursive
conda env create -p "$ROOT/.envs/dino_wm" -f setup/dino.yaml
conda env create -p "$ROOT/.envs/tdmpc2" -f setup/tdmpc2.yaml
git -C dino_wm apply ../setup/dino-pusht.patch   # once per fresh checkout
```

Existing environments and the applied patch can be reused; skip installation if already set up.

## Pretrained checkpoints and input data

```bash
mkdir -p data checkpoints/tdmpc2
curl -L --fail --retry 3 https://osf.io/download/k2d8w/ -o data/pusht_noise.zip
unzip -q -o data/pusht_noise.zip -d data
curl -L --fail --retry 3 https://osf.io/download/xvzs4/ -o checkpoints/outputs.zip
unzip -q -o checkpoints/outputs.zip 'outputs/pusht/*' -d checkpoints
curl -L --fail --retry 3 \
  https://huggingface.co/nicklashansen/tdmpc2/resolve/8fb2a82efb3bae96941da440128fe1332e4394fd/dmcontrol/cheetah-run-1.pt \
  -o checkpoints/tdmpc2/cheetah-run-1.pt
```

Skip downloads/extraction when artifacts already exist. For `--task dog-run`, download `dog-run-1.pt` from the same checkpoint revision.

## Run

Custom Delta wrapper; supply your allocation and submit from the repository root:

```bash
export SLURM_ACCOUNT="<your-slurm-account>"
bash benchmarks/profile.sbatch dino --trace
bash benchmarks/profile.sbatch tdmpc2 \
  --horizon 3 --iterations 2 --trace
squeue -u "$USER"
sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode
```

The launcher allows one queued/running job per model, user, and checkout. Repeated or simultaneous calls skip duplicate submissions; Slurm query failures abort submission. DINO and TD-MPC2 can run concurrently. These are finite batch jobs, not persistent GPU shells. Use `bash`, not direct `sbatch`; direct submissions fail at job startup.

Default: one A100. Set `SLURM_PARTITION=gpuA40x4` to use A40. Cancel with `scancel JOB_ID`. The launcher refuses submissions inside an existing allocation; run inference there directly:

```bash
.envs/dino_wm/bin/python benchmarks/profile_inference.py dino --output results/dino.json --trace
.envs/tdmpc2/bin/python benchmarks/profile_inference.py tdmpc2 \
  --horizon 3 --iterations 2 --output results/tdmpc2.json --trace
```

JSON measurements and optional Chrome traces go to `results/`; Slurm logs go to `logs/`. Use `--samples`, `--elites`, `--horizon`, `--iterations`, `--warmup`, and `--repeats` to change workload. Default: 64 candidates, 8 elites, horizon 5, 3 iterations, 3 warm-ups, 20 repeats.

## Measurement boundaries and verification

- Inference only: pretrained checkpoints, evaluation mode, gradients disabled; no optimizer or learning updates.
- Direct calls measure encoding, dynamics, scoring, planning, and transfers. End-to-end spans CPU observation to CPU selected action. Loading, data decoding, simulation, rendering, and logging are excluded. DINO's decoder is not needed for action selection.
- JSON records synchronized wall median/p95, CUDA stream span, allocated/reserved/incremental peak memory, workload, GPU, PyTorch, and checkpoint hash. Stream span includes launch gaps. Stage calls overlap; do not sum them. Memory includes models and prepared fixtures. Trace collection is separate from timing.
- Fixed observations measure execution cost, not task performance. DINO uses PushT validation episode 0; TD-MPC2 uses a simulator reset state. Their workloads differ.

Validated on A100 GPUs on 2026-10-11; both exited 0, stage outputs were finite, and trace labels passed checks. With 2 warm-ups and 5 repeats:

| Model | Candidates / horizon / iterations | End-to-end median | Peak allocated |
| --- | --- | --- | --- |
| DINO-WM / PushT | 64 / 5 / 3 | 2207.52 ms | 4312.12 MiB |
| TD-MPC2 / cheetah-run | 64 / 3 / 2 | 9.24 ms | 41.85 MiB |

Raw stage measurements: `results/dino-22812647.json`, `results/tdmpc2-22812648.json`. These short runs validate the harness, not a matched model comparison.

Base commit: `2264f116b2d3d0061f1e0171a3342b92ddf3b707`. DINO-WM: `0a9492fa12044b852ae9e001cc74604b79c8bb0c`; TD-MPC2: `e9f59321933cbc8e11a002b842adc7d4ffae8ff1`. Data, environments, caches, and raw outputs are ignored by git.
