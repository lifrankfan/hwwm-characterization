# TD-MPC2 Reach-v2 characterization

The [candidate-count follow-up](../2026-10-18-candidates/report.md) adds three independent clean and stage blocks, shapes, memory, and timelines at N=256,512,1024 on both GPUs. The results below remain the original captures.

Branch: `tdmpc2-profiling-mjbove2` (captured before renaming from `profile/tdmpc2-reachv2`). Eager strict FP32, N=512, I=6, H=3, 24 proposals, 64 elites. One environment; state 39 → action 4.

## Clean deployment-adjacent latency

| GPU | Independent blocks | Mean block p50 (ms) | Block p50 range (ms) | Mean block p95 (ms) |
|---|---:|---:|---:|---:|
| A100 | 3 × 100 | 25.057 | 24.918–25.241 | 25.356 |
| A40 | 3 × 100 | 25.753 | 25.565–26.013 | 26.031 |

Clean timing includes H2D and D2H, excludes simulator and NumPy delivery. First-step measurements are warm first-step calls, not process startup. Per-process startup records are in `cold_start.json`.

## Stage evidence

A100: rollout and score is the largest stage (13.385 ms, 47.0% of exclusive event intervals). Instrumented calls average 30.592 ms versus 24.890 ms for their clean reference (overhead 5.702 ms). These intervals include launch gaps and do not establish bandwidth or compute saturation.

A40: rollout and score is the largest stage (13.908 ms, 47.3% of exclusive event intervals). Instrumented calls average 31.633 ms versus 25.833 ms for their clean reference (overhead 5.800 ms). These intervals include launch gaps and do not establish bandwidth or compute saturation.

## Interpretation and limits

Prioritize profiling the largest stage and its candidate-batch matrix operations before selecting specialized hardware. Encoder batch is 1, proposal batch is 24, and candidate batch is 512. All five Q networks execute even though two outputs are aggregated. GPU equivalence checks cover first-step/warm-start and evaluation/exploration branches, including no-proposal and alternate-horizon cases.

Hardware-counter and timeline status are in `capture_status.csv`; missing traffic is null, never zero. `calibrate/roofs.json` provides empirical strict-FP32 GEMM and streaming-copy ceilings, but a planner roofline needs compatible measured DRAM bytes. No precision-quality tradeoff or matched-quality device recommendation is established.

Historical quality: 10 previous episodes reported 100% final success, but absent checkpoint-hash/precision capture metadata prevents treating these as matched quality for this study. Current captures replay observations, so their action agreement is not a task-success measurement.

Highest-value follow-up: 0.5 GPU-hours for paired-seed closed-loop quality and targeted counters for the dominant stage, subject to counter permission and remaining allocation.

## Files

`manifest.json` contains resolved inputs, source/artifact hashes, device/software metadata, exact command locations, and limitations. `latency_blocks.csv`, `stage_summary.csv`, `memory.csv`, `scaling.csv`, and `calls.jsonl` are figure sources. PNG/PDF figures and `presentation_notes.md` accompany this report. Raw traces remain under `results/tdmpc2/reachv2/`.

## Timeline and counter evidence

A100: 1364 kernels, all mapped by CUDA launch correlation to exclusive NVTX stages; kernel union 10.261 ms over a 42.140 ms first-to-last kernel span (24.3% busy). This is an intrusive capture, substantially slower than clean calls; the gaps motivate a runtime/dispatch experiment but do not prove a CPU-compute bottleneck.

A40: 1364 kernels, all mapped by CUDA launch correlation to exclusive NVTX stages; kernel union 8.818 ms over a 42.868 ms first-to-last kernel span (20.6% busy). This is an intrusive capture, substantially slower than clean calls; the gaps motivate a runtime/dispatch experiment but do not prove a CPU-compute bottleneck.

A40 Nsight capture and SQLite export succeeded; the original optional stats export failed a timestamp check and was recovered by reading SQLite directly. A100 NCU failed because a driver profiling resource was unavailable. A40 NCU captured one rollout-dynamics concatenation kernel (18 replay passes); this is diagnostic coverage only, far below the ≥95% major-stage target. No neural-kernel or stage roofline is claimed.

The shape census in `gemm_shapes.csv` resolves the encoder as (M,N,K)=(1,256,39), then (1,512,256); rollout input matrices use (512,512,516). The initial 516-wide latent/action concatenation is the copy captured by the A40 counter probe.

## Energy and allocation cost

A100: 3.489 GPU J/decision, 1.568 J above model-resident idle, from 3 independently integrated power blocks. Sensor resolution and GPU-only scope limit interpretation.

A40: 3.605 GPU J/decision, 1.401 J above model-resident idle, from 3 independently integrated power blocks. Sensor resolution and GPU-only scope limit interpretation.

Allocated usage: 0.1297 physical GPU-hours; 0.0976 account hours from Slurm AllocTRES billing. See `budget.csv` for actual job states and elapsed times.

A40/A100 median-latency ratio is 1.028; A40 has half the billing rate for this allocation shape. At these replay timings its projected billed cost per decision is 0.514× A100, excluding startup/idle allocation overhead. This makes A40 a cost candidate, conditional on paired closed-loop quality; it is not a validated deployment recommendation.
