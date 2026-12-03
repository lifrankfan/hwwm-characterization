# A40 TD-MPC2 Cheetah Run: isolated stage energy and native shapes

Baseline: N=512, I=6, H=3, 24 proposals, 64 elites, strict FP32, eager execution. Native stage shapes were freshly captured from a real replay observation using ATen dispatch, including input/output shapes, strides, dtypes and invocation contexts. See `stage_shapes_summary.csv` for selected matrix/sampling/selection/reduction shapes and invocation counts; `stage_shapes.csv` / `stage_shapes.json` contain the full census.

**Energy is an isolated-stage experiment, not a decomposition of native decision energy.** One bundle replays every occurrence of a group from one fixed real-input decision. These repetitions change cache reuse and dependencies, include Python execution/dispatch overhead, and keep captured fixtures resident. Do not sum stage rows or compare their sum to native J/decision. Native in-call stage energy remains unresolved.

Three consecutive sustained power blocks per group share one process. The range is observed block variation, not a confidence interval or independent-process uncertainty. GPU energy excludes CPU/system power. Above-idle energy subtracts model-and-fixture-resident idle telemetry before/after the blocks. Poll interval is 100 ms; no finer sensor resolution is asserted.

| Stage | Occurrences/bundle | GPU J/bundle | Block range (J) | Above-idle J/bundle | GPU J/invocation |
|---|---:|---:|---:|---:|---:|
| encode_observation | 1 | 0.011724 | 0.011669–0.011791 | 0.000443 | 0.011724 |
| prepare_proposals | 1 | 0.186793 | 0.185687–0.187519 | 0.014986 | 0.186793 |
| sample_candidates | 6 | 0.030209 | 0.030100–0.030269 | 0.001967 | 0.005035 |
| rollout_and_score | 6 | 1.589747 | 1.544673–1.616447 | 0.702759 | 0.264958 |
| estimate_tail | 6 | 1.271118 | 1.235564–1.294271 | 0.543591 | 0.211853 |
| update_distribution | 6 | 0.134897 | 0.134229–0.135549 | 0.010013 | 0.022483 |
| select_action | 1 | 0.011061 | 0.011030–0.011104 | 0.000662 | 0.011061 |

A rollout/scoring invocation includes all three horizon steps; preparation includes initialization, three proposal actors and two proposal dynamics calls; tail includes actor and full five-network Q; updates include elite selection and distribution refitting.

Validation checks native/staged agreement, then exact isolated outputs and RNG/planner state at all 27 group occurrences. Uninitialized candidate slots in proposal preparation are excluded from output comparison; they are filled by sampling before use.

Raw telemetry, integration windows, and block accounting: `/u/czhu3/hwwm-characterization/results/tdmpc2/cheetah/2026-11-18-cheetah-run/stage-energy/a40`. Source hashes and extracted operations are retained with these tables.
