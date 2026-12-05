# A40 TD-MPC2 Cheetah Run: isolated stage energy and native shapes

Baseline: N=512, I=6, H=3, 24 proposals, 64 elites, strict FP32, eager execution. Native stage shapes were freshly captured from a real replay observation using ATen dispatch, including input/output shapes, strides, dtypes and invocation contexts. See `stage_shapes_summary.csv` for selected matrix/sampling/selection/reduction shapes and invocation counts; `stage_shapes.csv` / `stage_shapes.json` contain the full census.

**Energy is an isolated-stage experiment, not a decomposition of native decision energy.** One bundle replays every occurrence of a group from one fixed real-input decision. These repetitions change cache reuse and dependencies, include Python execution/dispatch overhead, and keep captured fixtures resident. Do not sum stage rows or compare their sum to native J/decision. Native in-call stage energy remains unresolved.

Three consecutive sustained power blocks per group share one process. The range is observed block variation, not a confidence interval or independent-process uncertainty. GPU energy excludes CPU/system power. Above-idle energy subtracts model-and-fixture-resident idle telemetry before/after the blocks. Poll interval is 100 ms; no finer sensor resolution is asserted.

| Stage | Occurrences/bundle | GPU J/bundle | Block range (J) | Above-idle J/bundle | GPU J/invocation |
|---|---:|---:|---:|---:|---:|
| encode_observation | 1 | 0.012024 | 0.011934–0.012118 | 0.000483 | 0.012024 |
| prepare_proposals | 1 | 0.326722 | 0.324300–0.328431 | 0.028942 | 0.326722 |
| sample_candidates | 3 | 0.015127 | 0.015085–0.015172 | 0.000979 | 0.005042 |
| rollout_and_score | 3 | 0.842730 | 0.832001–0.849677 | 0.125151 | 0.280910 |
| estimate_tail | 3 | 0.422573 | 0.417393–0.427851 | 0.070398 | 0.140858 |
| update_distribution | 3 | 0.070891 | 0.070761–0.071091 | 0.005295 | 0.023630 |
| select_action | 1 | 0.010953 | 0.010934–0.010989 | 0.000679 | 0.010953 |

A rollout/scoring invocation includes all three horizon steps; preparation includes initialization, three proposal actors and two proposal dynamics calls; tail includes actor and full five-network Q; updates include elite selection and distribution refitting.

Validation checks native/staged agreement, then exact isolated outputs and RNG/planner state at all 27 group occurrences. Uninitialized candidate slots in proposal preparation are excluded from output comparison; they are filled by sampling before use.

Raw telemetry, integration windows, and block accounting: `/projects/bikd/vpal/energy/cyz4/results/tdmpc2/cheetah/2026-11-18-cheetah-run/stage-energy-sweep/a40/n64-i3-h5-24925492`. Source hashes and extracted operations are retained with these tables.
