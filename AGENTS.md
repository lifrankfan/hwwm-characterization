# Repository Guidelines

## Project Structure & Module Organization

This repository profiles pretrained world-model inference on NCSA Delta.

- `benchmarks/profile_inference.py`: stage and observation-to-action GPU measurements.
- `benchmarks/profile.sbatch`: duplicate-protected Slurm submission and execution.
- `dino_wm/` and `tdmpc2/`: upstream Git submodules; keep integration code in `benchmarks/` and reproducible compatibility changes in `setup/`.
- `setup/`: separate conda environment definitions and the DINO compatibility patch.
- `docs/`: world-model overview, TD-MPC2 details, and SVG comparisons.
- `SETUP.md`: installation, artifact downloads, commands, and measurement boundaries.
- `docs/run-data.md`: engineer handoff, retained run directories, and data-access limitations.

Environments, caches, datasets, checkpoints, logs, and results are ignored by Git.

## Build, Test, and Development Commands

Run from the repository root. Follow `SETUP.md` for dependencies and checkpoints; there is no separate build step.

```bash
git submodule update --init --recursive
conda env create -p "$PWD/.envs/dino_wm" -f setup/dino.yaml
conda env create -p "$PWD/.envs/tdmpc2" -f setup/tdmpc2.yaml
bash -n benchmarks/profile.sbatch
```

Submit inference with your allocation account:

```bash
export SLURM_ACCOUNT="<your-slurm-account>"
bash benchmarks/profile.sbatch dino --warmup 2 --repeats 5
bash benchmarks/profile.sbatch tdmpc2 --horizon 3 --iterations 2 --warmup 2 --repeats 5
```

Use `bash`, rather than direct `sbatch`, to preserve submission safeguards. Within an existing GPU allocation, run the profiler directly using the appropriate environment and `--output` path.

## Coding Style & Naming Conventions

Use four-space indentation in repository-owned Python, `snake_case` functions and variables, and descriptive stage names. Match surrounding code; preserve upstream submodule style. No root formatter or linter is configured. Keep documentation concise and user-agnostic; maintain consistent component names and SVG colors. Keep the training SVG standalone.

## Testing Guidelines

CPU protocol and analysis checks are available with `.envs/tdmpc2/bin/python -m unittest discover -s benchmarks -p 'test_*.py' -v`; no coverage target is configured. For benchmark changes, run short GPU smoke checks for each affected model. Verify finite outputs, JSON workload/device/checkpoint metadata, and Slurm exit status. Check trace labels when changing profiling stages. Preserve fixed weights, timing boundaries, and CUDA synchronization; overlapping stage measurements must not be summed. For documentation changes, check links, anchors, tables, and SVG XML.

## Commit & Pull Request Guidelines

No established commit convention exists. Use concise, imperative commit subjects. PRs should describe the change, validation, and relevant workload/GPU details. Include updated visual previews for diagram changes. Never commit credentials, account identifiers, downloaded artifacts, or generated benchmark results.
