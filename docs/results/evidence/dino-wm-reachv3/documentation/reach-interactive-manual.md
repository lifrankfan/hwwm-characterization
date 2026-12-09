# Manual Reach-v3 / DINO-WM interactive runs

No command in the helpers requests an allocation. The user starts each interactive shell manually. Use one fresh allocation per part, sequentially, and keep all three job IDs. Run the commands promptly after allocation: part B requires at least 57 min 10 sec remaining. The helper refuses to start without enough time.

From the login node for each part:

```bash
srun --account=bikd-delta-gpu --partition=gpuA100x4-interactive \
  --nodes=1 --gpus-per-node=1 --ntasks=1 --cpus-per-task=4 \
  --mem=32G --time=01:00:00 --pty bash
```

Inside the first allocation:

```bash
cd /u/tandreas/hwwm-characterization
echo "A job ID: $SLURM_JOB_ID"
exec bash scripts/reach-interactive.sh A
```

Part A: three independent baseline processes and hardware calibration. Approximately 35–40 min. Outer limit 51 min 40 sec.

After A releases its allocation, request a fresh shell with the same srun command. Inside it:

```bash
cd /u/tandreas/hwwm-characterization
echo "B job ID: $SLURM_JOB_ID"
exec bash scripts/reach-interactive.sh B
```

Part B: candidate scaling (150/450 samples) and repeated stage timing/equivalence. Approximately 45–55 min. Outer limit 56 min 40 sec; slow phases may truncate and are explicitly recorded.

After B releases its allocation, request a fresh shell. Inside it:

```bash
cd /u/tandreas/hwwm-characterization
echo "C job ID: $SLURM_JOB_ID"
exec bash scripts/reach-interactive.sh C
```

Part C: CPU shape census, separate full-baseline Nsight timeline and one-launch counter probe. Approximately 6–25 min. Outer limit 26 min 40 sec. No repeated counter-permission retries.

`exec` replaces the interactive shell; script completion, timeout or error ends that shell and releases the allocation. If you deliberately interrupt and find yourself still at a GPU-node prompt, type `exit`. There is no persistent shell after a normal `exec` run.

Each part saves original data in `outputs/dino-wm/reach-v3/a100/JOB_ID/`: manifest, chunk identity, phase logs and calls, power trace, budget, hardware records, and relevant stages/traces/counters. No existing directory is overwritten. Same frozen checkpoint/config/input/source hashes are enforced. Different allocations may use different nodes; retain their hardware records and qualify scaling accordingly.

On the login node, after all allocations exit, replace JOB_A/JOB_B/JOB_C below with the actual numeric IDs:

```bash
cd /u/tandreas/hwwm-characterization
CUDA_VISIBLE_DEVICES='' .venv/reach/bin/python scripts/merge-reach-interactive.py JOB_A JOB_B JOB_C
```

Report: `outputs/dino-wm/reach-v3/a100/interactive-JOB_A-JOB_B-JOB_C-report/RESULTS.md`.

The merger links original phase artifacts, combines chronological power samples, preserves individual job identities, retrieves each job's accounting and sums actual charges. It refuses mismatched manifests and mixed GPU/billing rates. Reporting is CPU-only and produces CSV/JSON, PNG/PDF, profiler exports, source snapshots and presentation notes. Frozen raw evidence remains intact.

Scope limitations from the plan remain explicit: one GPU target; quality/precision sensitivity not measured; one kernel counter probe does not establish complete stage coverage or a measured DRAM roofline. Missing/failed phases are marked rather than silently filled. This arrangement preserves the planned initial characterization, not a promise that every desired hardware counter will be available.

Interactive GPU billing is twice the regular partition's rate for this request. Expected 1.5–2 GPU-hours costs about 3–4 site allocation hours, plus GPU-shell idle time. These helpers cap active workload across all parts at 2 h 15 min; each Slurm shell still has its one-hour hard limit. Queue time does not consume allocated GPU hours.
