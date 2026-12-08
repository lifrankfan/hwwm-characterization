# Benchmark and analysis scripts

Run commands from the repository root. Start with [SETUP.md](../environment/SETUP.md), the
[study protocol](../../cross-model-comparisons/platform-study/gpu-study-protocol.md), and the
[data handoff](../../cross-model-comparisons/platform-study/run-data.md). Upstream model integration stays here rather
than in the pinned submodules.

| Scripts | Purpose |
| --- | --- |
| `profile_inference.py`, `profile.sbatch` | Compact installation smoke checks and overlapping direct-stage measurements |
| `study.py`, `study.sbatch` | Native fixed-replay decisions, independent blocks, scaling grids, paired interventions, and exact validation |
| `analyze_study.py`, `analyze_grid.py` | Timing/trace attribution, validity summaries, scaling CSV and figures |
| `plot_paired.py`, `compare_gpus.py` | Within-allocation intervention figures and qualified cross-platform summaries |
| `export_stage_maps.py` | Native dependency, shape, layout, and call-count maps |
| `gpu_probe.py`, `counters.sbatch`, `analyze_counters.py` | Separate Nsight Compute fixtures, calibration, counters, and unit validation |
| `artifact_capture_metadata.py` | Retained input/checkpoint hashes and optional CPU reset-fixture reconstruction |
| `host_stability.py`, `host_stability.sbatch`, `analyze_host_policy.py`, `plot_host_policy.py` | Fixed-budget prospective host-policy contrast and validation |
| `analyze_robustness.py` | Retrospective clean-window drift and paired-order sensitivity |
| `package_results.py` | Build and verify a checksummed data archive for GitHub Releases |
| `status_study.py` | Snapshot registered Slurm jobs and occupied GPU-hours |
| `audit_study.py` | Validate retained collection requirements; does not replace scientific review |
| `test_study*.py` | CPU checks for statistical gates, nested attribution, trace correlation, and counter parsing |
| `wake_on_slurm.py` | Optional historical Codex continuation watcher; requires a compatible `codex queue` CLI and explicit thread ID; unnecessary for measurement or analysis |

## Local checks

```bash
.envs/tdmpc2/bin/python -m unittest discover -s benchmarks -p 'test_*.py' -v
bash -n benchmarks/profile.sbatch
bash -n benchmarks/study.sbatch
bash -n benchmarks/counters.sbatch
```

Use the model's environment for GPU execution and the DINO environment for plots.
Use `bash benchmarks/<launcher>.sbatch`, not direct `sbatch`, to preserve submission
guards. Check both scheduler exit status and measurement gates. The retained
collection audit intentionally fails while the final TD-MPC2 scaling gate is unmet.
