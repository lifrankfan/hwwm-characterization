# Running the measurement harnesses from main

The evidence folders keep each branch's harness **byte-identical** to the code that produced the retained data. Those copies sit in archive locations such as `tdmpc2-cheetah/methods/` and `shared-methodology/measurement-harness/`. Their launchers expect the original branch layout, with `benchmarks/`, `profiling/`, `experiments/`, and `scripts/` at the repository root. `materialize.py` recreates that layout from the evidence copies:

```bash
git submodule update --init --recursive
python3 docs/results/evidence/shared-methodology/environment/materialize.py         # write runtime layout
python3 docs/results/evidence/shared-methodology/environment/materialize.py --check # verify, write nothing
```

| Runtime path | Original branch | Harness |
| --- | --- | --- |
| `benchmarks/*.py`, `benchmarks/*.sbatch`, `setup/`, `SETUP.md` | architecture-lifan3 | Platform study (`study.py`), Nsight Compute single-invocation counters, host stability |
| `benchmarks/tdmpc2/`, `profiling/tdmpc2/cheetah/reachv2/`, `results/tdmpc2/cheetah/2026-11-18-cheetah-run/inputs/` | tdmpc2-profiling-cyz4 | TD-MPC2 cheetah-run completion study, full-decision counters, isolated stage energy, and the 64-observation input bank |
| `profiling/tdmpc2/reachv2/` | tdmpc2-profiling-mjbove2 | TD-MPC2 Reach-v2 harness |
| `experiments/`, `scripts/`, `environments/`, `patches/` | tyler | DINO-WM Reach-v3 comparison, final characterization, and sweep |
| `profiling/common/`, `profiling/dino_wm/`, `profiling/tdmpc2/cheetah/*.py`, `results/a40_2026-12/{ncu,energy}/scripts/` | vpal2 | Component profiles, full-decision DINO counters, NVML decision energy |

- **Verification.** Every copy is checked against its git blob hash in `runtime_layout.json` before it is written. Recorded source hashes therefore match the retained runs.
- **Path patch.** `launcher-paths.patch` is applied after copying. It replaces personal absolute paths (`/u/<user>/...` interpreters, checkpoints, input banks, datasets) with repository-relative defaults, which stay overridable through the same environment variables. It touches 24 launchers and path resolution in 8 Python files; no timing, metric, counter, threshold or analysis code changes. Because the patched files differ from the originals, a new run's recorded source hashes differ from the retained run's for those files only.
- **Git.** The runtime paths are listed in `.gitignore`; edit the evidence copy or the patch, never the runtime copy.
- **Rebuilding the layout.** `build_runtime_layout.py` regenerates `runtime_layout.json` from the measurement commits named in [REFERENCES.md](../../../../../REFERENCES.md).

Environments, checkpoints, and datasets follow [SETUP.md](SETUP.md) (`.envs/`, `checkpoints/`, `data/`). Harness-specific requirements and any assets that are not publicly downloadable are listed in [RUNTIME_STATUS.md](RUNTIME_STATUS.md).
