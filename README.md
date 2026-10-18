# Hardware world-model characterization

This repository contains reproducible inference-only profiling for DINO-WM and
TD-MPC2. The model implementations remain pinned upstream Git submodules; the
parent repository owns all profiling code, Slurm launchers, experiment records,
results, and reports.

## Repository structure

```text
hwwm-characterization/
├── dino_wm/                         # upstream DINO-WM Git submodule
├── tdmpc2/                          # upstream TD-MPC2 Git submodule
├── profiling/
│   ├── common/                      # shared setup/download helpers
│   ├── dino_wm/pusht/
│   │   ├── *.py                     # timing and analysis harnesses
│   │   └── slurm/*.sbatch           # Delta launch scripts
│   └── tdmpc2/cheetah/
│       ├── *.py
│       └── slurm/*.sbatch
├── experiments/
│   └── dino_wm/pusht/a100/2026-10-17/
│       ├── README.md                # experiment scope and completion status
│       └── manifest.yaml            # commits, jobs, sweep, and artifact paths
├── results/
│   ├── README.md                    # data-retention policy
│   └── raw/                         # all currently collected raw measurements
├── reports/
│   └── dino_wm/pusht/a100/2026-10-17/
│       └── results_table.json       # frozen chart/report input
└── docs/
    ├── profiling/                   # profiling plans
    └── slides/                      # result decks
```

## Submodules

Clone with the pinned model sources:

```bash
git clone --recurse-submodules git@github.com:lifrankfan/hwwm-characterization.git
cd hwwm-characterization
git submodule update --init --recursive
```

Profiling instrumentation is intentionally outside the submodules. The clean
DINO-WM sweep invokes the released `CEMPlanner` directly. Intrusive stage timing
uses a separate harness with CUDA events and NVTX ranges so the clean timing
path is not modified.

## Current result status

- DINO-WM PushT A100 CEM sweep: 8 of 9 configurations collected.
- `600 samples × 30 iterations`: pending and user-held at the repository freeze.
- NVML GPU power/energy: collected for the same eight configurations.
- Batch-1 DINO-WM and TD-MPC2 A100 characterization: collected.
- Nsight Systems stage traces and Nsight Compute kernel counters: not yet
  collected; report placeholders remain explicitly marked pending.

See `experiments/dino_wm/pusht/a100/2026-10-17/README.md` for the exact boundary,
parameters, jobs, and reproduction commands. See `results/README.md` for the
raw-data inventory and guidance for future large profiler traces.

No model weights, datasets, Conda environments, or training outputs are stored
in Git.
