# A40 results, December 2026 (final poster / paper data)

Everything here was collected on NCSA Delta A40 nodes (`gpub001`, `gpub016`)
between 2026-12-01 and 2026-12-04, plus the chart data and scripts built on top
of it. All measurements are strict FP32 (TF32 off). Files are copied as they
came off the cluster; nothing has been re-derived or edited by hand.

Config shorthand: `N` = candidate plans, `I` = CEM/MPPI iterations, `H` = horizon,
`E` = elites. A40 roofs used throughout: 22.21 TFLOP/s FP32, 561.7 GB/s DRAM,
ridge 39.54 FLOP/B.

## Layout

```text
a40_2026-12/
├── energy/                 NVML energy per decision and per stage (Dec 3)
│   ├── energy_findings.md  written review of all team energy data + the Dec 3 results (sections 7-8)
│   ├── scripts/            energy_study.py, stage sweep, sbatch files, submit_all.sh
│   ├── decision/           paired native-vs-optimized decision energy, job 24921314 (gpub016)
│   └── stage/
│       ├── raw/            TD-MPC2 cheetah-run isolated stage bundles, job 24925492 (gpub016)
│       └── reports/        report.md + summary tables derived from raw/ (duplicates of raw/ removed)
├── ncu/                    Nsight Compute stage rooflines for DINO-WM
│   ├── scripts/            ncu_worker.py, analyze_ncu.py, sbatch files, pusht_strict_fp32.py
│   ├── dino_pusht_n64-i3-h3_job24884572/   PushT, N64 E8 I3 H3, every kernel replayed
│   └── dino_reach_n64-i3-h3_job24885283/   Reach-v3, N64 E8 I3 H3, every kernel replayed
├── nsys/                   Nsight Systems exports
│   ├── dino_pusht_timeline/  nsys stats CSVs (kernel, memcpy, NVTX) for the DINO-WM PushT A40 timeline
│   └── overlap/              copy/compute + GPU idle analysis of four captures (overlap_results.txt)
└── figures/                chart data CSVs, the scripts that draw them, and rendered PNG/SVG/PDF
    ├── gpu_time_breakdown/   compute- vs memory-side split of GPU kernel time and of wall-clock time
    ├── poster_charts/        latency scaling, cross-GPU speedup, optimization speedups, memory, stage share, stage roofline
    ├── roofline_kernel_mix/  A40 roofline with per-stage points and kernel-family mix
    └── arch_diagrams/        DINO-WM, TD-MPC2 and planning-pipeline diagrams
```

## What each folder holds

### `energy/`
- **`decision/`** comes from `energy_study.py`. Native and optimized arms run in one
  process in ABBA order (3 pairs per arm, blocks of 10 s or longer, 30 s for DINO-WM).
  Each has 15 s idle windows before and after, and actions, scores and RNG state are
  checked for exact equality first. Energy is read from the NVML cumulative counter and
  cross-checked against a 50 ms power sampler (`power_samples.csv`). Per-block results are
  in `energy_blocks.csv` and everything else is in `energy.json`. `source/` has the exact scripts and arguments that ran.
  - `energy-tdmpc2-a40-n64`: TD-MPC2 N64 I3 H5 E8, eager vs CUDA graph
  - `energy-tdmpc2-a40-n512-i6-h3`: TD-MPC2 N512 I6 H3 E64, eager vs CUDA graph
  - `energy-dino-a40-n64`: DINO-WM **PushT** N64 I3 H5 E8, native vs history reuse
    (`execution: cached`). The `task: cheetah-run` field in its `energy.json` is an unused
    argument default and does not mean the task was cheetah-run.
- **`stage/raw/`** comes from `run_stage_energy_sweep.py` (cyz4's stage-energy harness with N/I/H flags).
  It holds one folder per stage with power samples, energy blocks and a summary, plus
  `stage_energy.csv`, `validation.json` (exactness checks) and operator shapes.
- **`energy_findings.md`** is the written analysis. Sections 7 and 8 summarize these runs.
  Note that `scripts/README.md` predates the runs and still says "nothing has been submitted yet".

### `ncu/`
This is hardware-counter evidence behind the DINO-WM bars. It uses the same method as the
TD-MPC2 bars: scalar FP32 FLOPs over DRAM bytes, cold-cache kernel replay, time-weighted per stage.
Each run folder has `capture-details.txt` (job, node, tool versions, commit) and `analysis/`
with `group_roofline.csv`, `stage_roofline.csv`, `iteration_consistency.csv`, `kernels.csv`, `summary.json`.
`scripts/README_reach_ncu.md` explains how to rerun them. The script copies are the latest versions from the project folder.

### `nsys/`
- `dino_pusht_timeline/` holds `nsys stats` exports from the DINO-WM PushT A40 timeline. They are the input to
  `figures/gpu_time_breakdown/dino_a40_split.py`.
- `overlap/overlap_results.txt` is the output of `nsys_overlap.py` on four captures: DINO-WM PushT job
  24884572, DINO-WM Reach-v3 job 24885283, and TD-MPC2 Reach-v2 and Cheetah-run at N512 I6 H3. It shows
  no kernel/kernel or copy/compute overlap. DINO-WM GPU idle is 7% (PushT) and 0.4% (Reach), and
  TD-MPC2 GPU idle is about 79%. `wallclock_breakdown.py` turns this into the wall-clock chart data.
  The TD-MPC2 capture metadata JSONs are included.

### `figures/`
Each chart has its data CSV (`*_data.csv`) next to the script that draws it.
- `gpu_time_breakdown/gpu_time_breakdown_data.csv` is the **corrected** DINO-WM split (from ncu + nsys)
  and is the chart used in the paper. `wallclock_breakdown_*` is the same split as a share of wall-clock
  time, including GPU idle and D2D copies. `make_chart_v4_wallclock.py` draws it.
  `gpu_time_breakdown_dino_a100_version_*` is an earlier A100-based DINO-WM variant, kept for reference.
- `td_split.py` reads `td_counter_kernels.csv` and `td_stage_launch_mapping.csv`. The per-task copies are in
  `td_{cheetah,reach}_a40/` as `counter_kernels.csv` and `stage_launch_mapping.csv.gz`. The mapping files
  are gzipped from 17 MB to 0.75 MB each. Run `gunzip -k` and rename them before running the script.

## What was left out, and why

| Left out | Reason | Where it is |
|---|---|---|
| `old_heuristic_dino_gpu_time_breakdown*` (same data as `gpu_time_breakdown_data_old_hallucinated_dino.csv`) | **Superseded and not valid.** The DINO-WM split was estimated by heuristic, not measured. It was replaced by the ncu/nsys-based `gpu_time_breakdown_data.csv`. | laptop `figures/gpu_time_breakdown/`, project folder |
| `*.sqlite`, `*.nsys-rep` (6 files, 0.4 to 1.3 MB each) | Repo policy (`.gitignore`) keeps profiler databases out of git | laptop `figures/overlap_nsys/` and `figures/gpu_time_breakdown/dino_a40_nsys/`; SHA-256 below |
| `__pycache__/`, `latency_scaling.png.tmp`, `.prev_opt.png` | Build junk | — |
| Poster `.pptx` files and `poster/` build | Not result data | laptop `poster/`, project folder |

SHA-256 of the profiler databases that were left out:

```text
2d0a2b020768a93604b64cbb7fb73eb289cb0990329a2a2c7dc072291e702d84  figures/gpu_time_breakdown/dino_a40_nsys/timeline.nsys-rep
5b47b3cb3af91fbb2611bc14297dbab761cedc89c4621006758f05556383cbe4  figures/gpu_time_breakdown/dino_a40_nsys/timeline.sqlite
e99c6588d0aac741044dee3260dd96e1956aa1cd706689701cfdaa41b9bf18ff  figures/overlap_nsys/dino_pusht_24884572/native.sqlite
8ea7b270ade46fe6a5124d44db6d5976dd91a6ec454ce06b9c1a9f0398675713  figures/overlap_nsys/dino_reach_24885283/native.sqlite
9009dde7be33f4a951664e2346a5217a024583ef7994b0064f3a207d418d014c  figures/overlap_nsys/td_cheetah_i6/capture.sqlite
68659205db32758cf21ca4a6368ee39310756870ed25e255023a22cab53990c0  figures/overlap_nsys/td_reach_i6/capture.sqlite
```
