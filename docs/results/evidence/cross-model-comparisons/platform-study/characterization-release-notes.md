Characterization data for fixed-checkpoint DINO-WM and TD-MPC2 inference on NCSA
Delta A40 and H200 GPUs. Includes original decision samples, separate profiling
traces, source snapshots, paired intervention runs, scaling sweeps, selected
Nsight Compute counters, calibration, plots, and capture metadata/audit indexes.

Download the archive and `SHA256SUMS`, verify with `sha256sum -c SHA256SUMS`, and
extract into the repository root with `tar -xzf characterization-2026-11-13.tar.gz`.
See `docs/release-data.md` and `docs/run-data.md` for setup and interpretation.

Important limits:

- Final H200 TD-MPC2 diagnostic: 20/21 blocks converged. The one-iteration point
  remains invalid; the full stable scaling requirement is unmet (audit 25/26).
- Includes latency, memory, traces, and selected counters; no measured energy or
  workload-average power.
- Cross-platform ratios include host/clock differences. The two models use
  different tasks; their absolute latencies are not a model ranking.
- No weights, datasets, environments, caches, Slurm stdout, or Codex watcher state
  are included. Historical failures and unmodified per-run capture metadata are retained.
