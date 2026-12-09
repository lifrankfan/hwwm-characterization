# Energy collection jobs (Delta)

These jobs fill the gaps listed in `energy_review/energy_findings.md`, section 6. Nothing has been submitted yet.

| # | Job | GPUs | Question it answers |
|---|---|---|---|
| 1 | `energy_study.py` TD-MPC2, eager vs CUDA graph, N64 I3 H5 | A40, H200 | Does cutting latency 71–80% remove TD-MPC2's idle-dominated energy? |
| 1 | `energy_study.py` DINO-WM PushT, native vs history reuse, N64 I3 H5 | A40, H200 | Does energy fall by the same ~10–13% as latency (energy ≈ time x cap)? Also adds the first PushT and H200 decision energy. |
| 1b | TD-MPC2 eager vs graph, N512 I6 H3 | A40 | Ties into the existing 3.6 J/decision baseline |
| 2 | `run_stage_energy_sweep.py` TD-MPC2 stage bundles, N64 I3 H5 and N1024 I6 H3 | A40 | Does rollout/Q power climb toward the cap as N grows, or stay at about 140 W? |
| 2 | Same, N64 I3 H5 and N512 I6 H3 | H200 | Stage energy on the third GPU, comparable to the existing A40 N512 rows |

**Rough cost:** about 9 single-GPU jobs of 10–40 minutes each, around 3–4 GPU-hours in total.

## Method
- **Counter-based energy.** `energy_study.py` reads NVML's cumulative energy counter at block edges and cross-checks it against a 50 ms power sampler. It logs SM clock, utilization and the enforced power limit for each block.
- **Paired arms.** Both arms run in one process on the same validated replay fixture. The block order is ABBA, 3 pairs per arm, each block 10 s or longer (30 s for DINO-WM). The intervention is checked for exact equality of actions, scores and RNG state before anything is measured, using `study.prepare_intervention`. It runs both `first_step` and `warm_start` cases.
- **Idle baseline.** It waits 30 s to settle, then takes a 15 s idle window before and after. That gives above-idle J/decision for both arms.
- **Stage sweep.** `run_stage_energy_sweep.py` is cyz4's `run_stage_energy.py` with N/I/H/elite flags. It accepts any GPU and scales its occurrence counts with I. The measurement code (`run_power`, fixtures, 27-style exactness checks) is untouched.
- **Strict FP32, GPU-only.** Same as the existing data.

## Setup
1. `energy_study.*` needs an **architecture-lifan3** checkout with `.envs/{dino_wm,tdmpc2}`, the PushT and cheetah checkpoints, and `data/` (see that branch's `SETUP.md`). Set `HWWM_PROFILE_ROOT` to it. Lifan's own `/u/lfan2/...` wasn't readable before, so you may need your own checkout.
2. The stage sweep needs a **tdmpc2-profiling-cyz4** checkout (`CYZ4_ROOT`). `setup_capture.sh` defaults to Claire's Python env, checkpoint and input bank under `/u/czhu3`. If you can't read those, export `PYTHON_BIN`, `TDMPC2_ROOT`, `CHECKPOINT` and `INPUT_BANK`.
3. Run these:
   ```bash
   export SLURM_ACCOUNT=<delta-gpu-account> HWWM_PROFILE_ROOT=... CYZ4_ROOT=...
   DRY_RUN=1 bash submit_all.sh   # print the commands
   bash submit_all.sh             # submit
   ```

## Outputs
- **Decision energy:** written to `$HWWM_PROFILE_ROOT/results/energy-<model>-<partition>-*/`. `energy.json` holds a per-case summary with `energy_reduction_pct` vs `latency_reduction_pct`. Alongside it are `energy_blocks.csv`, `power_samples.csv` and the start/end nvidia-smi output.
- **Stage energy:** written to `$CYZ4_ROOT/results/tdmpc2/cheetah/$RUN_ID/stage-energy-sweep/<gpu>/<label>-<jobid>/`. Each run has per-stage `energy_blocks.csv`, `power_samples.csv`, `stage_energy.csv`, `planner_config.json` and `validation.json`.

## Not yet tested on Delta
These scripts compile and pass a shell syntax check, but they haven't been run. Run one short job first, such as TD-MPC2 on the A40, before submitting everything. Possible failure points:
- `torch.cuda.get_device_properties(0).uuid` is missing on old torch. In that case it falls back to NVML index 0, which is correct when Slurm exposes one GPU.
- The staged-planner fragment extraction in `run_stage_energy_sweep.py` assumes the `profiling/stages.py` code layout. It's config-independent, but it has only been exercised at N512 I6 H3.
