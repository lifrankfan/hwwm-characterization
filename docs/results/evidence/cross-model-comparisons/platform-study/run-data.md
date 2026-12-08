# Engineer handoff and characterization data

## Current status

All characterization and host-control jobs are terminal. The scientific host-control follow-up (job 23899297) completed on November 13, 2026 at 14:43:47 CST, exit `0:0`; all 42 processes passed integrity checks, but neither policy produced a complete stable grid. See [its frozen protocol](host-stability-protocol.md) and [final interpretation](gpu-study-results.md#16-final-scientific-disposition). Job 23817223
completed on November 12 at 14:10:06 CST, exit `0:0`, after 6 minutes 34 seconds.
Its final H200 TD-MPC2 diagnostic passed 20 of 21 process blocks. The one-iteration
configuration remains invalid because block one failed the 2% median convergence
gate (2.685% observed; p95 span 4.206% passed the 5% gate). Do not rerun until a
pass, relax thresholds, or discard the failed block. The collection audit remains
25/26; a complete stable TD-MPC2 scaling curve is an unmet requirement.

Read the [results and limitations](gpu-study-results.md),
[research plan](gpu-research-plan.md), and [execution protocol](gpu-study-protocol.md)
before reusing measurements. The [release review](characterization-review.md) records the evidence, figure, and targeted citation checks. A publication-level novelty assessment is outside this characterization.
Collected evidence includes clean decision latency, separate stage/kernel profiling,
memory, and selected hardware counters. There is no integrated energy or
workload-average power measurement; recorded power limits are configuration only.

For the planned GitHub download and restoration workflow, see the
[data release guide](release-data.md). Publication is pending authentication.

## Where the data live

The retained workspace on NCSA Delta is `/u/lfan2/hwwm-characterization`.
Its [results tree](README.md) contains approximately 418 MiB of measurements and
analysis at handoff; [logs](slurm-logs) contains Slurm stdout. These are ignored local
artifacts, not uploaded Git assets or a public archive. Relative data links in this
documentation work only when that tree is present beside the checkout. Access
requires Delta login and filesystem permission; the current directories are owner
only, so another engineer needs an owner-provided copy or an explicitly shared
location. No sharing permissions have been changed.

Start with these indexes:

| Index | Contents |
| --- | --- |
| [Research registry](run-index/research-progress.json) | Run directories, job IDs, interventions, validations, diagnostic history, next work |
| [Job status](run-index/research-job-status.json) | Last observed scheduler states, unknown jobs, occupied GPU-hours |
| [Accounting](run-index/research-slurm-accounting.psv) | Retained Slurm records, partitions, exit codes, allocated resources |
| [Artifact manifest](run-index/research-summary/artifacts.json) | Checkpoint, encoder, configuration, and dataset paths and hashes |
| [Completion audit](run-index/research-summary/completion-audit.json) | Passed requirements and explicit remaining failure |
| [Research summary](run-index/research-summary) | Paired comparisons, source CSV, plots, and reset-fixture reconstruction |

The main native baseline directories are:

| Model | A40 | H200 |
| --- | --- | --- |
| DINO-WM | [study-dino-xGYFkRqf](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-xGYFkRqf) | [study-dino-RWfRJjq8](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-RWfRJjq8) |
| TD-MPC2 | [study-tdmpc2-aPWzYZgY](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-aPWzYZgY) | [study-tdmpc2-MJl1bzxg](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-MJl1bzxg) |

Other evidence:

| Collection | Location |
| --- | --- |
| DINO H200 scaling | [study-dino-kU4hlLxt](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt) |
| TD-MPC2 original H200 grid | [study-tdmpc2-0EsB7MhJ](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-0EsB7MhJ) |
| TD-MPC2 100-call extension, two failed blocks | [study-tdmpc2-zG2rlnxp](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zG2rlnxp) |
| Prospective host-control experiment, 42 processes | [host-stability-bCryy8jo](../../tdmpc2-cheetah/captures/platform-study-2026-11/host-stability-bCryy8jo) |
| TD-MPC2 final 300-call diagnostic, one failed block | [study-tdmpc2-zqPp5mIo](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo) |
| A40 paired DINO feature reuse | [study-dino-IjzeClBG](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-IjzeClBG) |
| H200 paired DINO feature reuse | [study-dino-NqZVxLRx](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-NqZVxLRx) |
| A40 paired TD-MPC2 graph replay | [study-tdmpc2-zzyVxRfM](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zzyVxRfM) |
| H200 paired TD-MPC2 graph replay | [study-tdmpc2-wBKsqqeP](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-wBKsqqeP) |
| TD-MPC2 A40 dynamics counters, 64 candidates | [counter-tdmpc2-next-VHVl81wH](../../tdmpc2-cheetah/captures/platform-study-2026-11/counter-tdmpc2-next-VHVl81wH) |
| TD-MPC2 A40 dynamics counters, 1,024 candidates | [counter-tdmpc2-next-3oiapLdi](../../tdmpc2-cheetah/captures/platform-study-2026-11/counter-tdmpc2-next-3oiapLdi) |
| DINO A40 predictor counters | [counter-dino-predict-ZWqjBHFu](../../dino-wm-pusht/captures/platform-study-2026-11/counter-dino-predict-ZWqjBHFu) |

The registry also identifies five-seed score-validation runs, paired scaling
anchors, pilots, and historical failed jobs. Preserve these distinctions.

For transfer, ask the workspace owner to place `results/` and `logs/` in an agreed
shared location. Then copy both into the root of the recipient's checkout:

```bash
rsync -a <delta-user>@<delta-login>:/path/to/shared/characterization/results/ results/
rsync -a <delta-user>@<delta-login>:/path/to/shared/characterization/logs/ logs/
```

Copy complete run directories, including `source/`, manifests, raw samples,
traces, fixtures, `.ncu-rep` files, calibration, and analysis outputs. Some retained
JSON contains absolute original paths; do not rewrite raw capture metadata. The audit
can recover snapshotted driver paths locally, but other analysis may require path
adaptation after relocation. Input data and weights are separate downloads in
[SETUP.md](../../shared-methodology/environment/SETUP.md); verify their hashes against the artifact manifest.

## Reproduce and inspect

Initialize the pinned submodules and create the two environments using
[SETUP.md](../../shared-methodology/environment/SETUP.md). The DINO working tree has the exact changes stored in
`setup/dino-pusht.patch`; apply it once on a fresh checkout. A dirty DINO submodule
is expected after applying that patch. Do not commit its local modifications as
a new upstream pointer. Keep Python stacks separate: DINO uses PyTorch 2.3.0/CUDA
12.1, TD-MPC2 uses PyTorch 2.7.1/CUDA 12.6. Plotting dependencies are available in
the DINO environment.

From the repository root after obtaining the data:

```bash
.envs/tdmpc2/bin/python -m unittest discover -s benchmarks -p 'test_*.py' -v
python benchmarks/audit_study.py
.envs/dino_wm/bin/python benchmarks/analyze_grid.py \
  results/study-tdmpc2-zqPp5mIo --allow-partial
```

The audit should currently exit nonzero with 25/26 original checks passed, naming
the final diagnostic's failed block. Its separate measured-stability section records
that only four of 21 blocks pass both warmup and retrospective clean-window gates;
the completed host-policy experiment validates all 42 processes but achieves a stable
full grid under neither policy. Partial grid export retains `valid=false` for the
one-iteration configuration and omits it from the plotted accepted curve. Strict
analysis without `--allow-partial` must reject the grid. Existing report tables
remain tied to the earlier named collection; do not selectively substitute blocks.

`python benchmarks/status_study.py` refreshes accounting only when Slurm is
available. Submissions require a GPU allocation account supplied via the environment
and the `bash` launchers. No new GPU run is required to reproduce these analyses.

## Interpretation and handoff checklist

- Models use different tasks and software stacks; their latencies are not a model
  ranking. Host differences confound GPU-only attribution of cross-platform ratios.
- Clean latency, instrumented stream spans, kernel sums, and busy-time unions are
  different quantities. Overlapping stages must not be summed.
- Exact fixture checks do not establish closed-loop control quality. Fixed FP32
  checkpoints and observations limit generalization.
- Keep generated results, logs, weights, datasets, environments, caches, crash
  dumps, and allocation identifiers out of Git. Commit code, environment definitions,
  the compatibility patch, and documentation.
- Consult the release review before extending scientific claims. The remaining
  convergence failure must stay visible; publication-level novelty is not established.

The presentation template is retained under [docs/templates](../../shared-methodology/presentation-notes/slides/decks); it is
reference material, not measurement evidence. The optional Codex watcher is
documented in the [benchmark script index](../../shared-methodology/measurement-harness/README.md).
