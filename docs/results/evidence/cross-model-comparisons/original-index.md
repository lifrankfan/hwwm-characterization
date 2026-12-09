# Result data

This directory contains all profiling data collected before the `vpal2` branch
freeze. It includes the complete raw DINO-WM PushT sweep, standalone DINO-WM and
TD-MPC2 characterization runs, initial model profiles, Slurm logs, environment
captures, and GPU power traces.

## Layout

```text
results/raw/
├── dino_wm/pusht/a100/2026-10-17/
│   ├── sweep_22953166/          # eight completed CEM sweep cells
│   └── slurm/                   # corresponding array-task stdout
├── model_characterization/     # DINO-WM and TD-MPC2 full A100 runs
├── model_profile/              # initial inference-only model profiles
└── legacy/                     # previously copied summaries and A40 data

results/a40_2026-12/            # final A40 energy, ncu, nsys and chart data (see its README)
```

The `600×30` sweep cell, Nsight Systems traces, and Nsight Compute reports are
not present because they had not run. Their absence is recorded in the
experiment manifest rather than represented by estimated data.

All current files are small enough to retain in Git (the complete sweep is
approximately 8.7 MB). Future `.nsys-rep`, `.ncu-rep`, SQLite exports, model
weights, and datasets can be much larger and remain ignored. Store those under
the Delta project filesystem and record their path plus SHA-256 checksum in the
corresponding experiment manifest.
