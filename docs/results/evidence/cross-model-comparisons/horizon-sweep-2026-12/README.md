# Horizon (H) latency sweep, A40 and A100 (Dec 2026)

H = 3/5/7 at N64 E8 I3, matching the H200 horizon sweep. Strict FP32 (TF32 off). Each value is
the mean of three independent process medians taken after warm-up converged. Rows were appended to
`../a40-2026-12/figures/poster_charts/latency_scaling_data.csv` (A40 = primary, A100 = reference, same convention as the N/I sweeps).

| Workload | Harness | Per process |
|---|---|---|
| DINO-WM PushT, TD-MPC2 cheetah-run | architecture-lifan3 `benchmarks/study.py` (sha256 6066a4da…), the same harness as the H200 grid | warm-up to convergence, replay exactness check, 30 clean calls |
| DINO-WM Reach-v3 | Tyler's `experiments/reach_comparison` Worker, unchanged, via `scripts/reach_horizon.py`, which only adds the H5/H7 configs. Checkpoint sha256 26743a87… is the same one behind the Nov 16/17 A40/A100 Reach rows. | warm-up to convergence, 10 clean calls, half-drift < 5%, identical plans |

Jobs: A40 25095687 (gpub072, 49 min), A100 25095689 (gpua062, 38 min), account bikd-delta-gpu.
Raw outputs are in `raw/` (Delta copy: /projects/bikd/runs/vpal/hsweep/).

Cross-checks: the Reach-v3 H3 values reproduce the existing comparison rows. On the A40 we got 3052 ms vs 3082 ms; on the A100, 2202 ms vs 2201 ms.

| ms | A40 H3 | H5 | H7 | A100 H3 | H5 | H7 |
|---|---|---|---|---|---|---|
| DINO-WM PushT | 1323 | 3046 | 4767 | 1002 | 2204 | 3405 |
| DINO-WM Reach-v3 | 3052 | 4784 | 6500 | 2202 | 3404 | 4606 |
| TD-MPC2 cheetah-run | 12.67 | 17.66 | 22.17 | 12.64 | 17.52 | 22.21 |
| TD-MPC2 Reach-v2 | 12.71 | 17.42 | 22.07 | 12.69 | 17.48 | 22.39 |

TD-MPC2 Reach-v2 uses the official `mw-reach-1.pt` (HF nicklashansen/tdmpc2, sha256 e8e638d1…, the same file Michael used),
downloaded to /projects/bikd/models/vpal/tdmpc2/. Jobs: A40 25104048, A100 25104049. Our envs have no Meta-World v2, so
`scripts/fixed_obs_hook/` replaces TD-MPC2's `make_env` with one fixed, real 39-d Reach observation (Meta-World v3
reach-v3-goal-observable, seed 1, after the wrapper's zero step; saved as `reach_obs.npy` in each run). The obs layout is the same
as v2, and the simulator is outside the timed boundary.

H200 TD-MPC2 cheetah-run N64 H5 I=1 (plus an I=3 re-check against the existing 11.27 ms): `scripts/td_h200_iter.sbatch`, job 25104107.
