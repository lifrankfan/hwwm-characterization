# A100 world-model inference characterization

Date: 2026-10-05  
GPU: NVIDIA A100-SXM4-40GB  
Scope: pretrained world-model inference only; no environment simulation, training, or planner.

## Final jobs

| Model | Slurm job | Slurm elapsed | Script wall | Python process | Exit |
|---|---:|---:|---:|---:|---:|
| DINO-WM PushT | 22682137 | 569 s | 565 s | 355.43 s | 0 |
| TD-MPC2 Cheetah | 22682138 | 152 s | 148 s | 63.24 s | 0 |

## Model overview

| Metric | DINO-WM PushT | TD-MPC2 Cheetah |
|---|---:|---:|
| Parameters | 52,319,499 | 4,958,826 |
| CUDA weight allocation | 469,981,184 B | 63,839,232 B |
| Checkpoint/model load | 116.20 s | 4.49 s |
| Cold first inference | 295.62 ms | 261.59 ms |
| Native warm inference | 24.60 ms | 1.358 ms |
| Native workload | Encode 3 images + H=5 latent rollout | Encode state + H=3 dynamics/reward rollout |

## Component latency

All values are warm FP32 CUDA-event means at batch 1.

### DINO-WM

| Stage | Mean | P95 |
|---|---:|---:|
| Input H2D transfer | 0.085 ms | 0.085 ms |
| Visual encoder | 5.981 ms | 6.035 ms |
| Proprio encoder | 0.106 ms | 0.115 ms |
| Action encoder | 0.117 ms | 0.126 ms |
| Combined context encode | 6.358 ms | 6.369 ms |
| One predictor step | 3.342 ms | 3.370 ms |
| Decode one frame | 2.015 ms | 2.030 ms |
| Full encode + H=5 latent rollout | 24.595 ms | 24.776 ms |
| Full encode + H=5 rollout + final decode | 29.527 ms | 29.905 ms |

### TD-MPC2

| Stage | Mean | P95 |
|---|---:|---:|
| Input H2D transfer | 0.027 ms | 0.030 ms |
| State encoder | 0.175 ms | 0.186 ms |
| One dynamics step | 0.265 ms | 0.274 ms |
| Reward head | 0.218 ms | 0.227 ms |
| Policy prior | 0.542 ms | 0.554 ms |
| Full Q ensemble | 0.680 ms | 0.792 ms |
| Core encode + H=3 dynamics/reward | 1.358 ms | 1.372 ms |

## Horizon scaling

| Horizon | DINO latent-only | TD-MPC2 encode + rollout |
|---:|---:|---:|
| 1 | 6.891 ms | 0.607 ms |
| 3 | 13.985 ms | 1.427 ms |
| 5 | 21.058 ms | 2.280 ms |
| 10 | 39.095 ms | 4.343 ms |

## Batch scaling

### DINO-WM H=5

| Batch | Reused-context latency | Reused throughput | Full-encode latency | Full throughput |
|---:|---:|---:|---:|---:|
| 1 | 21.264 ms | 47.0 traj/s | 27.762 ms | 36.0 traj/s |
| 8 | 77.162 ms | 103.7 traj/s | 86.036 ms | 93.0 traj/s |
| 32 | 288.648 ms | 110.9 traj/s | 317.008 ms | 100.9 traj/s |
| 300 | 2653.414 ms | 113.1 traj/s | 2894.534 ms | 103.6 traj/s |

The batch-300 single-call peak was 19,814,731,776 CUDA-allocated bytes for full
encoding and 19,559,407,104 bytes with context reuse.

### TD-MPC2 H=3

| Batch | Latency | Throughput |
|---:|---:|---:|
| 1 | 1.445 ms | 692 traj/s |
| 8 | 1.562 ms | 5,121 traj/s |
| 32 | 1.550 ms | 20,646 traj/s |
| 512 | 1.524 ms | 335,953 traj/s |

The batch-512 single-call peak was 79,788,032 CUDA-allocated bytes.

## Precision

| Model | FP32 | BF16 | Observation |
|---|---:|---:|---|
| DINO-WM native workload | 24.669 ms | 30.551 ms | BF16 was slower at batch 1 |
| TD-MPC2 native workload | 1.356 ms | 2.060 ms | BF16 was slower at batch 1 |

These models are too small at batch 1 to amortize autocast and Tensor Core setup;
BF16 should not be assumed faster without a larger-batch measurement.

## Interpretation

- DINO-WM latency is dominated by repeated transformer predictor calls; its
  visual context encoder contributes about 6.36 ms at batch 1.
- Reusing DINO context at batch 300 saves roughly 241 ms, but the latent
  predictor still scales almost linearly and consumes about 18.2 GiB peak CUDA
  allocation.
- TD-MPC2 is severely under-utilizing the A100 at batch 1. Its latency remains
  nearly flat through batch 512, yielding very high batched throughput.
- Cold-start latency is much larger than warm latency for both models, so model
  services should warm up before collecting latency measurements.
- Full-job time is dominated by shared-filesystem environment activation and
  checkpoint/import overhead, especially for DINO-WM; it should not be confused
  with model latency.

The adjacent JSON files contain every measured repetition summary, memory field,
software version, input shape, and workload definition.
