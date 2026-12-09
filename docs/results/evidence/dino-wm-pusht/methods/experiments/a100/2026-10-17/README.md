# DINO-WM PushT A100 profiling — 2026-10-17

## Scope

The measured end-to-end boundary is a simulator-shaped current observation and
goal observation to the selected five-action chunk. PushT simulator execution,
file I/O, training, and task-success evaluation are excluded.

## Fixed configuration

- GPU: one NVIDIA A100-SXM4-40GB
- Planner horizon: 5
- CEM top-k: 30
- Warmup calls: 2
- Measured calls: 30 per configuration
- Samples: 100, 300, 600
- Iterations: 5, 10, 30
- Released FP32/default model path
- Checkpoint: `model_latest.pth`, epoch 2

The sweep contains one Slurm job per configuration. Eight configurations
completed. `600×30` remains pending in user-held state and has no fabricated
measurements.

## Collected layers

- CPU-visible planner latency and CUDA-event latency
- Cold first call and warmups
- CPU process time and peak RSS
- CUDA peak allocated/reserved memory
- 100 ms NVML GPU power, utilization, clocks, temperature, and memory use
- Idle power windows before and after the Python process
- Hardware, Python, repository, and submodule capture metadata

Nsight Systems stage traces and Nsight Compute kernel counters were not
collected at freeze time. Slides and reports label those sections as pending.

## Data locations

- Complete raw sweep snapshot:
  `results/raw/dino_wm/pusht/a100/2026-10-17/sweep_22953166/`
- Slurm output for all eight completed cells:
  `results/raw/dino_wm/pusht/a100/2026-10-17/slurm/`
- Frozen report input:
  `reports/dino_wm/pusht/a100/2026-10-17/results_table.json`
- Presentation:
  `docs/slides/DINO_WM_PushT_Results_corrected_reviewed.pptx`

Each completed configuration directory includes per-call JSONL, aggregate JSON,
power-marker JSONL, `gpu_power.csv`, idle-window timestamps, `nvidia-smi` dumps,
`lscpu`, Python version, commit IDs, and snapshots of the launch/profiling code.

## Reproduction

```bash
cd /u/vpal/hwwm-characterization
git submodule update --init --recursive
bash profiling/common/download_weights.sh
sbatch profiling/dino_wm/pusht/slurm/dino_pusht_sweep_array_a100.sbatch
```

Do not combine clean timing with stage/Nsight timing; instrumentation overhead
must remain separately reported.
