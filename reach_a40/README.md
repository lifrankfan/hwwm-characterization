# Reach-v3 A40 study outputs

The separate 2.5-hour A40 profile writes its artifacts here:

- `prepared-v1/`: frozen setup, source snapshots and asset hashes.
- `run-JOB_ID/`: measurements, phase logs, validation and budget records.
- `slurm-JOB_ID.log`: scheduler job output.
- `run-JOB_ID/analysis/`: report and figures after running the CPU reporter.

From the repository root, after updating the suite on the server:

```bash
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python experiments/reach_comparison/study.py prepare --profile a40-short
sbatch experiments/reach_comparison/run-a40-short.sbatch
```

After completion:

```bash
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python experiments/reach_comparison/report.py reach_a40/run-JOB_ID
```

Existing preparations and run directories are not overwritten. Updated code
requires a fresh preparation. This directory is separate from `reach_new_results`;
existing A100 results are not moved or modified. See the suite's
[protocol and budget](../experiments/reach_comparison/README.md).
