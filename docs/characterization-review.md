# Characterization review before release

Reviewed November 13, 2026. This is a review of the stated fixed-workload findings
and release reproducibility, not approval of a publication novelty claim.

## Evidence and interpretation

The four headline paired results were recomputed from the three independent raw
process blocks using the validated paired loader:

| Model / platform | Eager ms | Intervention ms | Reduction |
| --- | ---: | ---: | ---: |
| TD-MPC2 / A40 | 17.62 | 3.51 | 80.09% |
| TD-MPC2 / H200 | 10.61 | 3.10 | 70.81% |
| DINO-WM / A40 | 3091.21 | 2765.42 | 10.54% |
| DINO-WM / H200 | 847.56 | 739.27 | 12.78% |

The retained audit validates exact intervention checks, stage call counts,
checkpoint/source identity, selected counter calibration and unit conversions.
All 21 final diagnostic reports were checked for 300 finite positive samples,
finite actions, exact replay, unchanged sources, and matching checkpoint hashes.
One block fails convergence; that configuration remains excluded rather than
pooled with passing siblings. The full collection requirement remains unmet.

Reviewed the paired and cross-platform figure previews and their captions;
regenerated paired exports with the existing plotting script. Labels identify
platform, units, fixed horizon/precision, and descriptive process ranges. The
final diagnostic curve omits its invalid one-iteration configuration. No graph
converts kernel timing into a clean elapsed-time decomposition.

The report's scope is appropriate for the evidence: paired execution changes on
fixed observations, separate kernel/shape evidence, and platform comparisons with
host confounds. No energy, task-quality, universal GPU mismatch, attention-rewrite
speedup, or pure GPU-only cross-platform causal result is claimed.

## Primary-source cross-check

| Source checked | Consequence for this report |
| --- | --- |
| [DINO-WM, ICML 2025](https://proceedings.mlr.press/v267/zhou25t.html) | Pretrained patch-feature planning is the original model's contribution, not this study's novelty. |
| [TD-MPC2 project and original paper](https://www.tdmpc2.com/) | Native learned-model planning is prior work; profiling one checkpoint does not reproduce the original task evaluation. |
| [NVIDIA CUDA Graphs introduction](https://developer.nvidia.com/blog/cuda-graphs/) | Reducing submission overhead through graph replay is established. |
| [Planners Exploit Deterministic Error, Section VI](https://arxiv.org/html/2611.11780v1) | Already describes eager launch limitation and CUDA-graph TD-MPC2 timing on A40. Do not claim the first application of graphs or the first observation of this mechanism. |
| [FlashAttention](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html) | Attention IO reduction is established; applicability motivates a future experiment, not a measured speedup here. |
| [Roofline technical report](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf) | Kernel arithmetic/traffic references do not classify host gaps or make a whole-planner roofline. |
| [CUDA MPC](https://arxiv.org/abs/2608.03051), [TurboMPC](https://arxiv.org/abs/2606.24039) | Device-resident planning/optimization is established in other formulations; those results are not task-matched speed comparisons. |

The nearest directly overlapping TD-MPC2 source was checked in full-text Section
VI; CUDA MPC and TurboMPC comparisons remain limited to their primary abstracts.
The broad world-model survey is background context, not evidence of novelty.
This targeted review supports presenting a reproducible characterization, not a
new optimizer or an exhaustive absence-of-prior-work claim. A publication proposal
would require a separately scoped broader literature review and contribution.

## Release and outstanding items

- CPU tests, Python/shell syntax, local documentation links, SVG XML, and exact
  DINO compatibility-patch match have passed.
- The release packager verifies every archived file against an embedded inventory.
  A fresh temporary directory restored the archive and reproduced the final grid
  and H200 paired analysis without GPU access, preserving the failed configuration.
  Weights, datasets, caches, bytecode, watcher state, and local logs are excluded.
- All original and host-policy scheduler records are terminal and known. The host-control job completed in 10 minutes 49 seconds with exit `0:0`.
- The stable full TD-MPC2 grid remains **25/26**, not complete. The protocol ends
  this diagnostic with the failure retained; no additional rerun is authorized by
  a desire to obtain a passing gate.
- GitHub publication remains pending authenticated access. The release guide
  distinguishes the prepared archive from a published download.

See [release instructions](release-data.md) and the [handoff](run-data.md). No
commit should imply all research-plan requirements passed.


## Reopened scientific stability check

The original warmup-only audit does not establish stationarity during clean timing.
The retrospective diagnostic and paired-order sensitivity are now reported in
[gpu-study-results.md](gpu-study-results.md#15-scientific-follow-up-stability-beyond-warmup).
The separately frozen [host-control experiment](host-stability-protocol.md) completed
all 42 processes with validated source, protocol, affinity, workload, action, replay,
and trace checks. Original policy: 8/21 processes passed both gates, 0/7 stable
configurations. Pinned single-thread policy: 10/21 passed both, 1/7 stable
configurations (six iterations only). The policy did not yield a complete stable
grid; 19/21 pinned process medians were slower. See the final report for descriptive
envelopes and all failed outcomes. Earlier artifact, parity and numerical checks remain valid; the original
25/26 count must not be interpreted as a comprehensive stationarity certification.
The bounded scientific investigation and interpretation are finished with a
negative host-control result. The original full-success criteria remain unmet,
and the exact variability cause remains unresolved. No further batches or relaxed
gates are planned. Publishing is out of scope for the current work.
