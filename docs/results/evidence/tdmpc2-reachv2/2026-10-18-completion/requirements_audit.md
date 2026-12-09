# Reach-v2 requirement audit

Scope: **TD-MPC2 Reach-v2 main performance metrics**. The user explicitly deferred precision sensitivity and task quality during this pass; Figure 9 is therefore deferred. Cheetah Run and DINO-WM PushT/Reach-v3 were not requested. This audit reconciles the supplied template with that updated scope; it does not claim every original template item was completed.

| Requirement | Evidence | Status |
|---|---|---|
| Discover source, checkpoint, real inputs, resources and billing before allocation | Three study manifests; asset hashes; account snapshots; pinned upstream revision | Complete |
| Exact workload/config, environment and source capture metadata | Per-pass metadata/source hashes; `environment_contract.json`; archived capture sources | Complete |
| Native GPU / CPU-action / NumPy delivery boundaries | Three processes × two branches × three endpoints; `boundaries.csv`; exact 156 B H2D / 16 B D2H counts | Complete; closed-loop evaluation deferred |
| Seven exclusive TD groups and transfer groups; full five-network Q | Existing equivalence/count tests; repeated I=3/6/12 stage passes | Complete |
| Restore RNG; compare action, intermediates, elite indices and distributions | Original/candidate validation; supplemental N/I per-iteration comparisons for four branch/evaluation combinations each | Complete |
| Startup, warmup convergence, repeated clean timing | `startup.csv`; 200-call warmup traces per branch; 3×100 clean calls and 3×30 stage calls per I/device | Complete; old N sweep retains its recorded 20-call warmup |
| Timeline launches/waits, kernels/copies/gaps and unmapped work | Nsight SQL correlation mapping; timeline/events/gaps CSVs for N and I | Complete |
| GEMM/reduction/gather shapes, strides, dtypes and dispatch | Detailed ATen census per N; shape traces and actual strict-FP32 kernel symbols | Complete |
| Resident/live/temporary/reserved/device memory | Unique-storage inventory and per-leaf allocator peaks; `capacity.csv` | Complete with opaque cuBLAS workspace labels unavailable |
| Hardware/software, clocks/power cap, CPU threads/affinity | Hardware snapshots and per-pass metadata | Complete; observed clocks, not locked clocks |
| Empirical compute/DRAM roofs and representative small matrices | Three-block strict-FP32 large/small GEMM calibration; 256 MiB streaming copy | Complete for selected FP32 workload; other precision comparisons deferred |
| Probe actual counter availability before bounded replay | Fresh neural-kernel probes | A40 available; A100 driver resource unavailable, no retries |
| Executed FLOPs, actual DRAM R/W, L1/L2, occupancy/register/stall evidence | Scalar FADD+FMUL+2×FFMA and explicit metric conversion recipe; raw A40 reports | Collected where supported; see counter coverage |
| >=95% major-stage kernel-time target; publish achieved/missing | `counter_coverage.csv`, `stage_launch_mapping.csv`; 15-minute counter cap | A40 N=256/512: 100% in all seven kernel groups; N=1024 partial at budget limit; A100 unavailable |
| Correct replay/native timing separation and occurrence weighting | Exact mangled symbols, invocation ordinal and launch dimensions; representative aggregation | Complete; cold replay traffic uses replay duration |
| Repeated energy and model-resident idle baseline | Three strict-FP32 power blocks per device; telemetry/raw energy | Complete for baseline; variant energy comparisons excluded |
| Physical/account budget and phase reconciliation | `budget.csv`, `phase_budget.csv`, `sacct.psv`, account snapshots | Complete; includes stopped and deferred work already incurred |
| Precision latent/action/rank sensitivity and paired task quality | `scope_change.json` | Deferred by explicit user instruction; retained raw captures excluded from conclusions |
| One-variable N sweep and one follow-up dimension | N=256/512/1024 at I=6; I=3/6/12 at N=512; `scaling.csv` | Complete; no Cartesian grid |
| Software experiment before hardware recommendation | Existing `inference_mode` 3×100 timing and exact 64-step action/state/RNG checks | Performance/equivalence complete; task quality deferred |
| Applicable figures, source tables/scripts, PDF/PNG and notes | Figures 1–8 and 10; plotting script; `presentation_notes.md` | Complete; Figure 9 deferred |
| Shape/evidence/confidence/transfer-aware recommendation | Main report and `recommendations.csv` | Complete; fusion/custom hardware remain unmeasured hypotheses |
| Manifest, calls/stages/operators, counters, memory/power and common stage table | Raw captures; `manifest.json`; five N/I configurations in `stage_summary.csv` | Complete within documented scope/limits |
| Final equivalence/count/mapping/unit/budget checks | `validation.json`, 38-test CPU log, prior 110 candidate checks | Complete; scope exclusions are not counted as passed experiments |

The main jobs were stopped while BF16 quality was pending. The queued supplement was narrowed before execution to performance-validation and counter work only. No new precision/quality experiment is needed to reproduce the current main report. Initial legacy quality distances used the hand body instead of the native gripper TCP; these retained files are explicitly excluded from conclusions.

The eight-hour aggregate physical cap and site account budget apply to all allocations, including setup, idle, canceled work and the earlier studies. Final usage is reported by the generated manifest and report, with per-phase reconciliation in `phase_budget.csv`. No additional allocation is made for plotting or report generation.
