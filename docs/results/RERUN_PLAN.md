# A40/H200 coverage gaps and rerun queue

This plan lists the measurements missing from [RESULTS_DATA.md](RESULTS_DATA.md) and a prioritized Delta job queue that fills them **with the harness that produced the existing data**. Every job runs from an `architecture-lifan3` checkout, the same environments and fixtures as the [platform-study captures](evidence/cross-model-comparisons/platform-study/README.md). The jobs use `study.py` for latency, stage attribution, and memory; `energy_study.py` for NVML decision energy; and `counters.sbatch` for Nsight Compute counters. New results stay comparable with the retained A40/H200 rows.

## Coverage matrix

`L` clean latency · `S` stage shares · `M` peak memory · `C` hardware counters · `E` whole-decision GPU energy · `Es` isolated stage energy · `—` nothing measured. Rows are grouped by harness, because the same N/I/H under a different harness is a different dataset.

### Architecture harness (`study.py`; PushT and cheetah-run, strict FP32)

| Model / task | N | I | H | E | A40 | H200 |
| --- | --- | --- | --- | --- | --- | --- |
| DINO-WM / PushT | 64 | 3 | 5 | 8 | L S M C E | L S M **(no E, no C)** |
| DINO-WM / PushT | 16 | 3 | 5 | 8 | L S M | L S M |
| DINO-WM / PushT | 256 | 3 | 5 | 8 | **—** | L S M |
| DINO-WM / PushT | 64 | 3 | 3 | 8 | **—** | L S M |
| DINO-WM / PushT | 64 | 3 | 7 | 8 | **—** | L S M |
| DINO-WM / PushT | 64 | 1 | 5 | 8 | **—** | L S M |
| DINO-WM / PushT | 64 | 6 | 5 | 8 | L S M | L S M |
| TD-MPC2 / cheetah-run | 64 | 3 | 5 | 8 | L S M C E Es | L S M **(no E, no C)** |
| TD-MPC2 / cheetah-run | 256 | 3 | 5 | 8 | **—** | L S M |
| TD-MPC2 / cheetah-run | 1024 | 3 | 5 | 8 | L S M C | L S M |
| TD-MPC2 / cheetah-run | 64 | 3 | 3 | 8 | **—** | L S M |
| TD-MPC2 / cheetah-run | 64 | 3 | 7 | 8 | **—** | L S M |
| TD-MPC2 / cheetah-run | 64 | 1 | 5 | 8 | **—** | L S M (gate failed) |
| TD-MPC2 / cheetah-run | 64 | 6 | 5 | 8 | L S M | L S M |
| TD-MPC2 / cheetah-run | 512 | 6 | 3 | 64 | L E (energy-study pass only) | **—** |
| TD-MPC2 / cheetah-run | 1024 | 6 | 3 | NA | Es (isolated bundles only) | **—** |

The A40 `E` cells come from vpal2's paired `energy_study.py` runs, which reuse this harness's fixtures. The A40 `Es` cells are vpal2's isolated stage-bundle sweeps. **No H200 energy or power exists for any workload.**

### Other harnesses (A40 only; no H200 counterpart)

| Workload / harness | Configurations | A40 | H200 |
| --- | --- | --- | --- |
| TD-MPC2 / Reach-v2 (mjbove2) | N256/512/1024 × I6 H3; N512 × I3/I12 H3; E64 | L S, plus C M at I6, plus E Es at N512 I6 | **—** (sweep pending, no captures) |
| TD-MPC2 / cheetah-run (cyz4) | Same grid as Reach-v2 | L S, plus C M at I6, plus E Es at N512 I6 | **—** |
| DINO-WM / Reach-v3 (Tyler) | N16/64/256 × I3; N64 × I1/I6; H3, E8; N300 I10 H5 | L S M E Es | **—** |
| DINO-WM / PushT and Reach-v3 (vpal2 counters) | N64 I3 H3 | S C | **—** |

## Priority queue

Run every command from the root of an `architecture-lifan3` checkout that has `.envs/`, checkpoints, and `data/` (see [environment setup](evidence/shared-methodology/environment/SETUP.md)). Set `export SLURM_ACCOUNT=<allocation>` first. For energy jobs, also set `export HWWM_PROFILE_ROOT=$PWD` and `E=<main checkout>/docs/results/evidence/cross-model-comparisons/a40-2026-12/energy/scripts`. Time estimates scale the retained job lengths (H200 DINO grid: 23 min; H200 TD 100-call grid: 3.3 min; A40 DINO is about 3.6× slower than H200).

| # | Fills | GPU | Command | Limit |
| --- | --- | --- | --- | --- |
| 1 | First H200 decision energy, TD baseline (eager vs graph) | H200 | `PARTITION=gpuH200x8 TIME_LIMIT=00:30:00 bash $E/energy_study.sbatch tdmpc2 --execution graph --samples 64 --iterations 3 --horizon 5 --elites 8` | 30 min |
| 2 | First H200 decision energy, DINO baseline (native vs history reuse) | H200 | `PARTITION=gpuH200x8 TIME_LIMIT=00:50:00 bash $E/energy_study.sbatch dino --execution cached --samples 64 --iterations 3 --horizon 5 --elites 8 --warmup 3 --block-seconds 30` | 50 min |
| 3 | H200 latency, stages, and memory at the cross-branch bridge config N512 I6 H3 E64 | H200 | `SLURM_PARTITION=gpuH200x8 bash benchmarks/study.sbatch tdmpc2 --samples 512 --iterations 6 --horizon 3 --elites 64 --diagnostics` | 45 min |
| 4 | H200 decision energy at N512 I6 H3 (pairs with A40 3.35 J/decision) | H200 | `PARTITION=gpuH200x8 TIME_LIMIT=00:30:00 bash $E/energy_study.sbatch tdmpc2 --execution graph --samples 512 --iterations 6 --horizon 3 --elites 64` | 30 min |
| 5 | A40 study-harness latency and stages at N512 I6 H3 (A40 has only the energy-study timing) | A40 | `SLURM_PARTITION=gpuA40x4 bash benchmarks/study.sbatch tdmpc2 --samples 512 --iterations 6 --horizon 3 --elites 64 --diagnostics` | 45 min |
| 6 | A40 TD grid: four missing configs, run as one collection with the H200 100-call grid settings | A40 | `SLURM_PARTITION=gpuA40x4 bash benchmarks/study.sbatch tdmpc2 --grid --diagnostics --repeats 100 --window 20 --max-warmup 300` | 45 min |
| 7 | A40 DINO grid: four missing configs, run with the H200 DINO grid settings | A40 | `SLURM_PARTITION=gpuA40x4 HWWM_STUDY_TIME_LIMIT=03:00:00 bash benchmarks/study.sbatch dino --grid --diagnostics` | 3 h |
| 8 | First H200 counters: TD dynamics N64 / N1024, DINO predictor N64 | H200 | `SLURM_PARTITION=gpuH200x8 bash benchmarks/counters.sbatch tdmpc2 next`, then the same with `--samples 1024`, and `... dino predict` | 10 min each |
| 9 | Decision energy along the candidate axis (TD N256/N1024; DINO N16/N256) | A40 + H200 | `energy_study.sbatch` as in #1/#2 with `--samples` changed; 8 jobs | 30–90 min each |
| 10 | Decision energy along the horizon and iteration axes (H3/H7, I1/I6) | A40 + H200 | Same, 16 jobs | 30–90 min each |
| 11 | H200 isolated TD stage energy at N64 I3 H5 and N512 I6 H3 | H200 | `submit_all.sh` section 2, run from a `tdmpc2-profiling-cyz4` checkout (`CYZ4_ROOT`) | 40 min each |

Time limits for jobs 1–8 total about 7.5 GPU-hours: 3 on H200 and 4.5 on A40, before the exclusive-node counter jobs. Jobs 9–10 add about 15 more.

**Before submitting:**

- Run job 1 alone first. The energy scripts are new on H200, and `energy_study.py` falls back to NVML index 0 when the device UUID is unavailable.
- `counters.sbatch` requests `--constraint=perf,nvperf --exclusive`. Confirm that H200 nodes offer that constraint. `--exclusive` on `gpuH200x8` bills the whole node.
- Keep the A40 grid reruns (6–7) as new collections; do not merge them into the November A40 anchors. Their overlapping configs (TD N1024 and I6; DINO N16 and I6) measure run-to-run reproducibility.
- The H200 TD eager timing has a documented, unresolved measured-window instability ([host-stability protocol](evidence/cross-model-comparisons/platform-study/host-stability-protocol.md)). Report new H200 TD latency with block ranges, not as a stable curve.

## Out of scope for this queue

H200 coverage for Reach-v2, Reach-v3, and the cyz4 I6/H3 cheetah grid needs those branches' own harnesses (CUDA-event stage groups, Reach fixtures), not `study.py`. Job 3 places one shared configuration (N512 I6 H3 E64, cheetah-run) on both GPUs under the architecture harness. That is the comparable bridge. Port a Reach workload to H200 only if a cross-workload H200 comparison is needed.

After collection, copy each new run directory into the matching `captures/` folder, excluding `*.trace.json` and `*.ncu-rep`. Register it in `scripts/build_data_report.py` next to the existing `collect_architecture()` entries, then rebuild and validate.
