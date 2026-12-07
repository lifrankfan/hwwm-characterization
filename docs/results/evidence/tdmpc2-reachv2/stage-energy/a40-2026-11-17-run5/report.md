# A40 TD-MPC2 Reach-v2: isolated stage energy and native shapes

Baseline: N=512, I=6, H=3, 24 proposals, 64 elites, strict FP32, eager execution. Native stage shapes were freshly captured from a real replay observation using ATen dispatch, including input/output shapes, strides, dtypes and invocation contexts. See `stage_shapes_summary.csv` for selected matrix/sampling/selection/reduction shapes and invocation counts; `stage_shapes.csv` / `stage_shapes.json` contain the full census.

**Energy is an isolated-stage experiment, not a decomposition of native decision energy.** One bundle replays every occurrence of a group from one fixed real-input decision. These repetitions change cache reuse and dependencies, include Python execution/dispatch overhead, and keep captured fixtures resident. Do not sum stage rows or compare their sum to native J/decision. Native in-call stage energy remains unresolved.

Three consecutive sustained power blocks per group share one process. The range is observed block variation, not a confidence interval or independent-process uncertainty. GPU energy excludes CPU/system power. Above-idle energy subtracts model-and-fixture-resident idle telemetry before/after the blocks. Poll interval is 100 ms; no finer sensor resolution is asserted.

| Stage | Occurrences/bundle | GPU J/bundle | Block range (J) | Above-idle J/bundle | GPU J/invocation |
|---|---:|---:|---:|---:|---:|
| encode_observation | 1 | 0.011606 | 0.011515–0.011673 | 0.000528 | 0.011606 |
| prepare_proposals | 1 | 0.189149 | 0.187201–0.190904 | 0.017837 | 0.189149 |
| sample_candidates | 6 | 0.030824 | 0.030806–0.030843 | 0.001877 | 0.005137 |
| rollout_and_score | 6 | 1.564848 | 1.518123–1.595986 | 0.682318 | 0.260808 |
| estimate_tail | 6 | 1.264926 | 1.222925–1.294501 | 0.534676 | 0.210821 |
| update_distribution | 6 | 0.138669 | 0.138386–0.139223 | 0.010326 | 0.023111 |
| select_action | 1 | 0.011163 | 0.011097–0.011211 | 0.000620 | 0.011163 |

A rollout/scoring invocation includes all three horizon steps; preparation includes initialization, three proposal actors and two proposal dynamics calls; tail includes actor and full five-network Q; updates include elite selection and distribution refitting.

Validation checks native/staged agreement, then exact isolated outputs and RNG/planner state at all 27 group occurrences. Uninitialized candidate slots in proposal preparation are excluded from output comparison; they are filled by sampling before use.

Raw telemetry, integration windows, and block accounting: `/u/mbove/CS598_HSA/hwwm-characterization/results/tdmpc2/reachv2/stage-energy/a40-2026-11-17-run5`. Source hashes and extracted operations are retained with these tables.


Job `24083156` completed in 7 minutes 16 seconds. All 21 power blocks independently reintegrated successfully (10.057–10.741 seconds each); see `integration_validation.json`. CPU checks: 12 tests passed, including TensorDict output handling and deliberate stage-corruption rejection. Total allocation time including unsuccessful starts was 9 minutes 41 seconds (0.1614 physical GPU-hours; 0.0807 allocation hours at the recorded billing weight, before any site rounding). See `budget.csv` and `sacct.psv`.
