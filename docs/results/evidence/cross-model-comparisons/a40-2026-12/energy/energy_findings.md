# Energy and power data: what we have, what it says, what's missing

Read-only review, 2026-12-04. All numbers are GPU-only (NVML / nvidia-smi `power.draw`, 50–100 ms sampling). Nothing is on `main`; every energy file lives on team branches of `lifrankfan/hwwm-characterization`. `mjbove2` already has a consolidated table, `docs/results/energy.csv` (61 rows) plus `docs/results/coverage.csv`.

## 1. Inventory

| Branch | Model / task | GPU | Configs with energy | Key files |
|---|---|---|---|---|
| tdmpc2-profiling-mjbove2 | TD-MPC2 / Reach-v2 | A40, A100 | N512 I6 H3 only; FP32, TF32, BF16; 7-stage isolated energy (A40) | `results/tdmpc2/reachv2/{a40,a100}/2026-10-18/power/`, `results/tdmpc2/reachv2/completion/{a40,a100}/precision/*/power/`, `experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/` |
| tdmpc2-profiling-cyz4 | TD-MPC2 / cheetah-run | A40, A100 | N512 I6 H3 only; 7-stage isolated energy (A40) | `results/tdmpc2/cheetah/2026-11-18-cheetah-run/{baseline,completion,stage-energy}/` |
| tyler | DINO-WM / Reach-v3 | A40, A100 | A100: N150/300/450 at I10 H5 (Oct), N300 x3 processes (Nov 16). A40: N300 I10 H5 (1 process, Nov 17), N64 I3 H3 decision + 5 component fixtures (Dec 1) | `reach_results/raw/2299*/power.csv`, `reach_results/tables/energy-blocks.csv`, `reach_new_results/run-24035479/`, `reach_a40/run-24054897/`, `characterization_final_results/captures/dino_wm/reach_v3/a40/run-24795404/energy/` |
| vpal2 | DINO-WM / PushT | A100 | 8 of 9 cells of N{100,300,600} x I{5,10,30}, H5 (N600 I30 missing) | `results/raw/dino_wm/pusht/a100/2026-10-17/sweep_22953166/*/gpu_power.csv`, `reports/dino_wm/pusht/a100/2026-10-17/results_table.json` |
| architecture-lifan3 | both | A40, H200 | **none** (no integrated energy) | — |

Also note: `tyler:characterization_final_results/04_energy/{decision,stage}_energy.json` are empty (`"status": "pending"`), even though the raw Dec 1 capture exists.

## 2. Energy per decision

| Model / task | GPU | Config | Latency / decision | Energy / decision | Above idle | Mean in-call power | Source |
|---|---|---|---|---|---|---|---|
| TD-MPC2 Reach-v2 | A40 | N512 I6 H3, FP32 | 25.3 ms | **3.74 J** (blocks 3.65–3.79) | 1.51 J | 148 W | mjbove2 `completion/a40/precision/strict_fp32/power/energy_blocks.csv` |
| TD-MPC2 Reach-v2 | A100 | N512 I6 H3, FP32 | 24.8 ms | **3.73 J** | 1.63 J | 150 W | mjbove2 `completion/a100/precision/strict_fp32/power/` |
| TD-MPC2 cheetah-run | A40 | N512 I6 H3, FP32 | 25.5 ms | **3.58 J** | 1.38 J | 141 W | cyz4 `completion/a40/precision/strict_fp32/power/` |
| TD-MPC2 cheetah-run | A100 | N512 I6 H3, FP32 | 25.0 ms | **3.65 J** | 0.90 J | 146 W | cyz4 `completion/a100/precision/strict_fp32/power/` |
| DINO-WM Reach-v3 | A40 | N64 I3 H3 | 3.07 s | **894 J** (888–900) | n/a (no idle) | 291 W | tyler `characterization_final_results/.../run-24795404/energy/` |
| DINO-WM Reach-v3 | A40 | N300 I10 H5 | 75.9 s | **21.75 kJ** (1 process) | n/a | 287 W | tyler `reach_a40/run-24054897/native-0/power.csv` |
| DINO-WM Reach-v3 | A100 | N300 I10 H5 | 51.9 s | **16.78–16.92 kJ** (3 processes) | n/a | 324 W | tyler `reach_new_results/run-24035479/native-*/` |
| DINO-WM Reach-v3 | A100 | N150 / N300 / N450, I10 H5 | — | 9.66 / 16.98 / 28.73 kJ | 6.6 / 12.6 / 19.6 kJ | 328–372 W | tyler `reach_results/tables/energy-blocks.csv` |
| DINO-WM PushT | A100 | N100: I5 / I10 / I30 | — | 1.11 / 2.22 / 6.49 kJ | 0.93 / 1.86 / 5.39 kJ | 370–379 W | vpal2 `results_table.json` |
| DINO-WM PushT | A100 | N300: I5 / I10 / I30 | — | 3.17 / 6.30 / 18.94 kJ | 2.66 / 5.24 / 15.70 kJ | 367–369 W | same |
| DINO-WM PushT | A100 | N600: I5 / I10 | — | 6.26 / 11.93 kJ | 5.19 / 9.95 kJ | 343–355 W (in-window) | same |

## 3. Interesting findings

1. **A DINO-WM decision uses 240x to 8,000x more GPU energy than a TD-MPC2 decision.** The cheapest DINO-WM decision measured (Reach, N64 I3 H3, A40) costs 894 J. TD-MPC2 costs about 3.7 J, and that's at a heavier planner setting (N512 I6). Per candidate-iteration, TD-MPC2 costs 1.2 mJ (3.7 J / 3,072) and DINO-WM PushT costs about 2.1 J, roughly 1,700x more.
2. **DINO-WM energy is linear in N x I.** PushT A100 works out to 2.23 J per candidate-iteration at N100 I5, 2.10 at N300 I30, and 1.99 at N600 I10. The small drop at N600 comes with lower average power (343–355 W against about 368 W). Tyler's Reach N150→N450 sweep is also close to linear (9.7 → 17.0 → 28.7 kJ).
3. **TD-MPC2 energy is mostly the GPU sitting powered on.** In-block power is 125–150 W at 38–45% `utilization.gpu`, only about 50–75 W above an idle of 71–110 W. 60% of each decision's joules (2.2 of 3.74 J on A40 Reach) are idle baseline. Isolated stages split cleanly in two. Rollout+score and terminal value run at about 140 W and 43% util, and hold 98% of the above-idle stage energy (1.25 of 1.27 J). The other five stages sit within 2–8 W of idle (76–84 W) (cyz4 and mjbove2 `stage_energy_summary.csv`).
4. **DINO-WM is power-capped on the A40.** It runs at 99–100% util and 287–291 W against a 300 W limit (peaks 306–317 W, up to 81 °C). Its SM clock drops to 1,461–1,489 MHz, while TD-MPC2 holds the A40's full 1,740 MHz. So part of the A40's slowness for DINO-WM is power throttling. On the A100 it draws 321–379 W mean with peaks up to 489 W.
5. **Switching GPUs only saves energy for DINO-WM.** TD-MPC2 costs the same on A40 and A100 (3.58–3.74 J at about 25 ms on both), because it's launch-bound. DINO-WM Reach N300 I10 costs 22.6% less on the A100 (16.8 kJ against 21.75 kJ). The A100 draws 13% more power but finishes 32% sooner.
6. **TF32 cut TD-MPC2's A100 energy by 40% with no latency cost, but that number is confounded.** On A100 Reach the per-decision energy goes 3.73 → 2.25 J (above idle 1.63 → 0.28 J) at 24.8 → 25.6 ms. But the TF32 and BF16 runs sat at 1,095 MHz SM clock, while strict FP32 ran at 1,407 MHz, so much of the saving is probably clock state, not precision. That would still be a finding in itself: a launch-bound planner loses no latency at a 22% lower clock. On A40 (fixed 1,740 MHz) TF32 saves 13% (3.24 J). BF16 is 22% *slower* on both GPUs (30–31 ms), and it still uses less energy than FP32 (A40 3.39 J). None of the precision energy is in `docs/results/energy.csv` or on the poster.

## 4. Gaps

**Coverage**
- **H200: no energy at all**, for either model. `coverage.csv` lists H200 as `not_found_in_snapshot` or `pending_no_measurements` for every branch, and `architecture-lifan3`, the source of the H200 latency and optimization charts, has no integrated energy.
- **The poster's baseline configs have no energy.** That covers DINO-WM PushT A40/H200 (N64 I3 H5: vpal2's A40 data is component-only, with no power) and TD-MPC2 cheetah N64 I3 H5 on any GPU. The only N64 energy point is DINO-WM *Reach* N64 I3 **H3** on A40.
- **No energy sweeps on the A40** for either model. TD-MPC2 has a single config, N512 I6 H3. The 64-config sweep is marked pending in `mjbove2:docs/A40_TDMPC2_MEASUREMENT_SUMMARY.md`. All DINO-WM sweeps are on the A100 only.
- **No horizon sweep energy** anywhere. PushT N600 I30 is missing.
- **No energy for the optimizations.** The CUDA graph and history-reuse runs measured latency only, and `RESULTS_DATA.md` says explicitly that no energy savings are inferred. CUDA graphs are the obvious test, since 60% of TD-MPC2's energy is idle baseline.
- **No matched-config model comparison.** TD-MPC2 is only at N512 I6 H3 and DINO-WM only at N64–600 with I3–30, on different tasks.
- **Tyler's final energy tables are empty** (`04_energy/*.json` = pending). The DINO-WM Reach A40 N300 number comes from one process.

**Methodology**
- **GPU-only energy.** CPU and DRAM are excluded, which understates TD-MPC2 most, since its time is CPU dispatch.
- **Idle baselines are unsettled or missing.** Tyler's Nov/Dec runs have no settled idle, so they have no above-idle number. Where idle was measured it ranges 71–122 W across jobs on the same GPU model. A100 cheetah idle was 71 W in one job and 110 W in another, which moves above-idle from 1.36 to 0.90 J/decision. Treat above-idle numbers as fragile.
- **Job-to-job power variance on the A100.** The same DINO-WM Reach N300 I10 config averaged 322–328 W in some jobs and 367 W in another (job 22996465), roughly 12% apart in energy (16.9 kJ against 19.0 kJ). Node and clock state are not controlled or recorded per run.
- **Clocks were not pinned.** That confounds the precision comparison on the A100 (1,095 vs 1,407 MHz) and mixes throttled and unthrottled DINO-WM runs.
- **Sampling.** nvidia-smi `power.draw` at 100 ms is fine for TD-MPC2's 10 s blocks of 430+ decisions. It is coarse for Tyler's 5–6 s windows holding 2 decisions or 18 component calls. On Ampere, `power.draw` is also a smoothed or averaged reading, so short windows are approximate.
- **Stage energy is isolated replay.** It can't be summed into decision energy (the source docs say so too), so there is no in-decision stage energy breakdown for either model.
- **Precision is inconsistent across studies.** vpal2 PushT is "released FP32/default path" with TF32 not ruled out, while the other studies use strict FP32.

## 5. What could go back on the poster today

A one-row-per-model energy table or bar chart is defensible with existing data. It would show TD-MPC2 at 3.7 J/decision and 148 W (A40, N512 I6 H3) against DINO-WM at 894 J and 291 W (A40 Reach, N64 I3 H3), with the caveat that tasks and configs differ. The DINO-WM PushT A100 N x I sweep (linear, about 2.1 J per candidate-iteration) would also work as an RQ3 scaling plot, if labeled A100-only.

## 6. Follow-up: would stage-level energy be more interesting?

### Stage-level data we have

| Model | GPU | Task / config | What exists | Source |
|---|---|---|---|---|
| TD-MPC2 | A40 | Reach-v2 and cheetah-run, N512 I6 H3 | All 7 stages, isolated replay bundles, 3 x 10 s blocks each, settled idle | mjbove2 `experiments/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5/`, cyz4 `results/.../stage-energy/a40/*/energy_blocks.csv` |
| DINO-WM | A40 | Reach-v3, N64 I3 H3 | 5 component fixtures (history encoder, predictor early/late, attention, one GEMM), single invocations, overlapping, no idle | tyler `characterization_final_results/captures/dino_wm/reach_v3/a40/run-24795404/energy/energy-windows.jsonl` |
| either | A100, H200 | — | nothing | — |
| DINO-WM | any | PushT | nothing | — |

### TD-MPC2 cheetah-run, A40 (isolated bundles)

| Stage | Time / decision | Time share | Energy share | Above-idle share | Power |
|---|---|---|---|---|---|
| Roll out and score | 11.27 ms | 45.3% | 49.1% | 55.1% | 141 W |
| Estimate tail (Q ensemble) | 9.03 ms | 36.3% | 39.3% | 42.7% | 141 W |
| Prepare proposals | 2.30 ms | 9.2% | 5.8% | 1.2% | 81 W |
| Update distribution | 1.63 ms | 6.6% | 4.2% | 0.8% | 83 W |
| Sample candidates | 0.38 ms | 1.5% | 0.9% | 0.2% | 80 W |
| Encode / select action | 0.29 ms | 1.2% | 0.7% | 0.1% | 77–80 W |
| **Sum** | 24.9 ms | | 3.24 J | 1.27 J | idle 74–81 W |

Reach-v2 is within 2% on every row. The isolated sum, 3.24 J, is 90% of the native 3.58 J. The other 10% is transfers and dispatch gaps between stages.

### DINO-WM Reach-v3, A40 (component fixtures)

| Component | Time / invocation | Energy / invocation | Power |
|---|---|---|---|
| History encoder | 161 ms | 48.3 J | 299 W |
| Predictor (early / late window) | 286 ms | 83.0 / 82.7 J | 289–290 W |
| Attention (inside predictor) | 38 ms | 11.1 J | 288–290 W |
| One predictor GEMM | 3.8 ms | 1.13 J | 297–299 W |

The native stage times are 468 ms for history encode (15.5%) and 2,535 ms for the predictor (83.9%). At 299 W and 289 W that comes to about 140 J (16%) and 733 J (82%) of the 894 J decision. **For DINO-WM, energy share is the same as time share**, because every component sits at the 300 W cap.

### Takeaways
- **DINO-WM:** a per-stage energy breakdown would only repeat the latency chart. The real finding is that the model is power-capped, so energy ≈ time x about 290 W. Every latency saving, such as history reuse at -10.5% time, should cut energy by about the same fraction. That is cheap to confirm.
- **TD-MPC2:** stage energy shows something latency doesn't. Rollout and the Q ensemble take 82% of the time but 98% of the above-idle energy. The planner bookkeeping stages take 18% of the time and are almost pure idle power. Combined with the 60% idle share at decision level, most of TD-MPC2's energy is static power paid while the GPU waits on the CPU.
- **The stronger story is useful vs idle energy across the two models.** DINO-WM is about 70–80% above idle and pinned at the cap. TD-MPC2 is about 40% above idle at half the power limit. That framing maps straight onto the poster's "opposite bottlenecks" claim, and the stage data is the evidence for the TD-MPC2 half.

### What to collect
1. **TD-MPC2 energy, eager vs CUDA graph** (N64 I3 H5, A40 and H200). This is the most informative run: latency drops 71–80%, so idle energy should collapse. It can reuse mjbove2's `power` mode with 3 x 10 s blocks and settled idle.
2. **TD-MPC2 stage bundles at N64 and N1024.** These show whether rollout and Q power climb toward the cap as N grows, or stay launch-bound at about 140 W.
3. **DINO-WM PushT A40 decision energy, with and without history reuse,** plus encoder and predictor fixtures with a settled idle window. This tests the energy ≈ time prediction.
4. **H200 runs of 1–3** to cover the third GPU.
5. **Method:** read NVML's cumulative energy counter (`nvmlDeviceGetTotalEnergyConsumption`) at block edges instead of integrating 100 ms `power.draw` samples. Record SM clock per block, take a 30 s settled idle before each group, and keep blocks at 10 s or more.

## 7. New measurements (Dec 3, A40, interactive job 24921314 on gpub016)

These come from `energy_jobs/energy_study.py`. Energy is read from the NVML counter. Native and optimized blocks alternate in one process (ABBA order), with idle windows before and after. Every run passed the exactness check (identical actions, scores and RNG state). Raw files are in `energy_jobs/results/decision/` in the repo folder on the laptop. The table shows the first_step case; warm_start differs by 0.3 percentage points or less.

| Model / config | Native J/dec (above idle) | Optimized J/dec (above idle) | Native → opt power | Energy cut | Latency cut |
|---|---|---|---|---|---|
| TD-MPC2 N64 I3 H5 E8, CUDA graph | 1.664 (0.267) | 0.488 (0.210) | 91 → 135 W | -70.7% | -80.6% (18.1 → 3.5 ms) |
| TD-MPC2 N512 I6 H3 E64, CUDA graph | 3.347 (1.475) | 2.135 (1.444) | 140 → 242 W | -36.2% | -63.4% (23.8 → 8.7 ms) |
| DINO-WM PushT N64 I3 H5 E8, history reuse | 882.2 (614.6) | 785.7 (546.2) | 290 → 288 W | -10.9% | -10.5% (3,046 → 2,725 ms) |

- **TD-MPC2:** CUDA graphs save only idle energy. Energy above idle barely moves (0.27 → 0.21 J at N64, 1.48 → 1.44 J at N512). The share of energy that is idle drops from 84% to 57% at N64. The saving shrinks as N grows, because a larger share of the decision is real compute.
- **DINO-WM:** the energy cut matches the latency cut. Power sits at the 300 W cap and the SM clock throttles to about 1,530 MHz in both arms, which confirms energy ≈ time x cap. The idle baseline drifted from 81–84 W before the run to 95 W after (thermal), so the above-idle numbers are approximate.
- **First DINO-WM PushT energy point:** 882 J/decision at the poster baseline. The Reach N64 I3 H3 figure was 894 J.

## 8. TD-MPC2 stage energy vs N (A40, cheetah-run, isolated bundles)

N64 and N1024 come from job 24925492 on gpub016. N512 is Claire's earlier run. Every exactness check passed. Raw files are in `energy_jobs/results/stage/a40/`.

| Stage | N64 I3 H5: W / ms | N512 I6 H3: W / ms | N1024 I6 H3: W / ms |
|---|---|---|---|
| Roll out and score | 92 W / 9.15 ms | 141 W / 11.27 ms | 210 W / 11.05 ms |
| Estimate tail (Q) | 95 W / 4.45 ms | 141 W / 9.03 ms | 219 W / 9.02 ms |
| Prepare proposals | 85 W / 3.87 ms | 81 W / 2.30 ms | 86 W / 2.33 ms |
| Update distribution | 85 W / 0.84 ms | 83 W / 1.63 ms | 88 W / 1.63 ms |
| Encode / sample / select | 80–83 W | 77–80 W | 82–85 W |
| Idle | ~77–89 W | 74–81 W | ~77–89 W |

Share held by rollout + tail:

| | Time share | Energy share | Above-idle share |
|---|---|---|---|
| N64 | 72% | 74% | 84% |
| N512 | 82% | 88% | 98% |
| N1024 | 81% | 91% | 99% |

- **Rollout and Q power climb steadily with N:** 92 → 141 → 210 W.
- **Time per bundle hardly changes from N512 to N1024** (11.3 → 11.0 ms). Over the same step, energy above idle roughly doubles (rollout 0.70 → 1.38 J). So these stages are launch-bound at N512 and below, and the extra candidates are almost free in time but not in energy.
- **At N64 nothing gets far above idle.** Even rollout draws only 92 W, against about 80 W idle. Proposal preparation, a fixed cost, takes 21% of the stage time.
- **The bookkeeping stages stay at 80–88 W at every N.**
