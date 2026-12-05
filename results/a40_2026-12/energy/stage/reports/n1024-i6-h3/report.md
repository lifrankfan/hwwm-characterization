# A40 TD-MPC2 Cheetah Run: isolated stage energy and native shapes

Baseline: N=512, I=6, H=3, 24 proposals, 64 elites, strict FP32, eager execution. Native stage shapes were freshly captured from a real replay observation using ATen dispatch, including input/output shapes, strides, dtypes and invocation contexts. See `stage_shapes_summary.csv` for selected matrix/sampling/selection/reduction shapes and invocation counts; `stage_shapes.csv` / `stage_shapes.json` contain the full census.

**Energy is an isolated-stage experiment, not a decomposition of native decision energy.** One bundle replays every occurrence of a group from one fixed real-input decision. These repetitions change cache reuse and dependencies, include Python execution/dispatch overhead, and keep captured fixtures resident. Do not sum stage rows or compare their sum to native J/decision. Native in-call stage energy remains unresolved.

Three consecutive sustained power blocks per group share one process. The range is observed block variation, not a confidence interval or independent-process uncertainty. GPU energy excludes CPU/system power. Above-idle energy subtracts model-and-fixture-resident idle telemetry before/after the blocks. Poll interval is 100 ms; no finer sensor resolution is asserted.

| Stage | Occurrences/bundle | GPU J/bundle | Block range (J) | Above-idle J/bundle | GPU J/invocation |
|---|---:|---:|---:|---:|---:|
| encode_observation | 1 | 0.012604 | 0.012519–0.012656 | 0.000606 | 0.012604 |
| prepare_proposals | 1 | 0.201437 | 0.199665–0.202970 | 0.018562 | 0.201437 |
| sample_candidates | 6 | 0.032660 | 0.032154–0.032946 | 0.002549 | 0.005443 |
| rollout_and_score | 6 | 2.324295 | 2.242442–2.394942 | 1.379300 | 0.387383 |
| estimate_tail | 6 | 1.973086 | 1.904774–2.015284 | 1.173067 | 0.328848 |
| update_distribution | 6 | 0.144054 | 0.143278–0.145112 | 0.010470 | 0.024009 |
| select_action | 1 | 0.011390 | 0.011335–0.011442 | 0.000678 | 0.011390 |

A rollout/scoring invocation includes all three horizon steps; preparation includes initialization, three proposal actors and two proposal dynamics calls; tail includes actor and full five-network Q; updates include elite selection and distribution refitting.

Validation checks native/staged agreement, then exact isolated outputs and RNG/planner state at all 27 group occurrences. Uninitialized candidate slots in proposal preparation are excluded from output comparison; they are filled by sampling before use.

Raw telemetry, integration windows, and block accounting: `/projects/bikd/vpal/energy/cyz4/results/tdmpc2/cheetah/2026-11-18-cheetah-run/stage-energy-sweep/a40/n1024-i6-h3-24925492`. Source hashes and extracted operations are retained with these tables.
