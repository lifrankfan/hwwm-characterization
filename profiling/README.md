# Profiling harnesses

The scripts in this directory characterize pretrained world-model inference.
They do not train either model, and the PushT simulator is outside the timed
observation-to-action boundary.

## Layout

```text
profiling/
├── common/
│   └── download_weights.sh
├── dino_wm/pusht/
│   ├── analyze_dino_pusht_results.py
│   ├── characterize_dino_wm.py
│   ├── profile_dino_pusht_planner.py
│   ├── profile_dino_wm.py
│   └── slurm/
│       ├── dino_pusht_characterize_a100.sbatch
│       ├── dino_pusht_e2e_a100.sbatch
│       ├── dino_pusht_nsys_a100.sbatch
│       ├── dino_pusht_pilot_a100.sbatch
│       ├── dino_pusht_profile.sbatch
│       ├── dino_pusht_stages_a100.sbatch
│       └── dino_pusht_sweep_array_a100.sbatch
└── tdmpc2/cheetah/
    ├── characterize_tdmpc2_wm.py
    ├── profile_tdmpc2_wm.py
    └── slurm/
        ├── tdmpc2_cheetah_characterize_a100.sbatch
        └── tdmpc2_cheetah_profile.sbatch
```

## Measurement design

- Clean planner timing calls the released DINO-WM `CEMPlanner.plan()` and wraps
  it with CPU wall/process timers and CUDA events.
- Intrusive stage mode reproduces the same tensor operations in the profiling
  harness and adds CUDA events plus NVTX ranges.
- GPU power is sampled externally through `nvidia-smi`/NVML every 100 ms.
- Nsight Systems and Nsight Compute output must be reported separately from
  clean measurements because profiler instrumentation perturbs timing.

## Checkpoints

Download checkpoints on a login node; this command does not request a GPU:

```bash
cd /u/vpal/hwwm-characterization
bash profiling/common/download_weights.sh
```

Weights are stored under `/projects/bikd/models/vpal/` and are not committed.
The released PushT checkpoint omits its frozen DINOv2 encoder, so the profiler
uses the official DINOv2 ViT-S/14 backbone pinned at revision
`85a24602099d397264d5b30461ad7f3bfd726ca1`.

## DINO-WM PushT sweep

The existing frozen sweep is array job `22953166`. To reproduce it:

```bash
cd /u/vpal/hwwm-characterization
sbatch profiling/dino_wm/pusht/slurm/dino_pusht_sweep_array_a100.sbatch
```

The Slurm script records repository commits, hardware/software information,
per-call timing, allocator peaks, 100 ms GPU telemetry, and idle power windows.
See `experiments/dino_wm/pusht/a100/2026-10-17/` before launching additional
jobs; the frozen dataset intentionally has one pending cell.

## Standalone model characterization

```bash
cd /u/vpal/hwwm-characterization
sbatch profiling/dino_wm/pusht/slurm/dino_pusht_characterize_a100.sbatch
sbatch profiling/tdmpc2/cheetah/slurm/tdmpc2_cheetah_characterize_a100.sbatch
```

These suites report cold start, checkpoint/model loading, component latency,
batch/horizon scaling, precision modes, throughput, and synchronized CUDA
memory for inference only.
