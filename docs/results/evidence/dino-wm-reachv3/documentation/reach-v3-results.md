# ReachV3 / DINO-WM: initial learned reach and characterization

The task adapter, dataset, frozen-feature training, and live GPU CEM/MPC now run
together. The trained model produced **one successful learned reach among two
completed development trials**. Recorded controls were independently replayed
in the CPU simulator: the successful trial reached a benchmark distance of
0.049797 m, below the environment's 0.05 m threshold. Replay reproduced recorded
proprioception within 1.7e-8. This replay verifies the recorded trajectory; it is
not an additional neural-policy trial.

Three trials were requested. The evaluation process hit its 180-second timeout
before writing a final report. Two complete episode records were recovered
unchanged from flushed log lines; the missing third trial is excluded.

| Controller | Successes on the same two completed seeds |
|---|---:|
| DINO-WM + CEM/MPC | 1/2 |
| Expert | 2/2 |
| Uniform random | 0/2 |

Seed 10000 completed 100 actions without success; seed 10001 reached after 93.
This is a small, censored development sample, not a reliable success-rate
estimate or the official MT1 evaluation protocol. Do not count the unobserved
third trial as either a success or failure.

## Learning

The original pilot is preserved. Its copied checkpoint resumed from update
1,634 and completed 3,895 additional updates, reaching **5,529 total**. It used
the existing 12 training / 6 validation episodes and reused cached frozen
DINOv2 features. Action/proprioception embeddings remained trainable. The
native six-layer predictor, three-frame history, and native prediction loss
were retained.

| Forecast horizon | Before continuation MSE | After MSE | Persistence MSE |
|---|---:|---:|---:|
| 1 | 0.257002 | 0.066778 | 0.055636 |
| 3 | 0.320478 | 0.146879 | 0.131155 |
| 5 | 0.379207 | 0.216311 | 0.220916 |

These are fixed DINO visual-feature errors on 12 development segments. The
model remains slightly worse than persistence at horizons 1 and 3, and only
slightly better at horizon 5. A successful reach does not make prediction
quality uniformly good. Teacher-forced versus autoregressive diagnostics,
motion-ranked patch errors, and action sensitivity are in the result directory.
Action sensitivity alone does not establish correct counterfactual dynamics.

The checkpoint is
`outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth`.

## End-to-end and stage measurements

For the two completed trials, the controller executed 193 actions. Each search
used 16 candidates, two CEM iterations, five future controls, and one executed
action. The history grew from one frame to its three-frame limit. There were
1,930 predictor calls: 193 searches × 2 iterations × 5 future steps.

Mean search time was about **0.582 seconds/action**. Mean complete control-cycle
time was **0.633 seconds/action**, including preprocessing, environment steps,
software rendering, and history updates. Goal generation/encoding, environment
setup, and model loading are outside that repeated-cycle boundary.

| Work inside repeated control cycles | Self seconds | Share of cycle time |
|---|---:|---:|
| Dynamics predictor | 96.965 | 79.4% |
| Visual observation encoding, excluding separately timed proprioception | 13.892 | 11.4% |
| CPU software rendering | 9.453 | 7.7% |
| Other control work | 1.861 | 1.5% |

The control-cycle total is 122.171 seconds. Inclusive parent/child times overlap;
this table uses self times to avoid counting work twice. CUDA boundaries
synchronize, so instrumentation overhead is included. These measurements cover
the completed trials, not the unrecorded portion of the timed-out third trial.

Hardware was an NVIDIA A100-SXM4-40GB. Live control used Torch 2.7, FP32, and
disabled CUDA matmul TF32. The workload is dominated by dynamics prediction;
encoding is a smaller measured optimization opportunity.

## Kernel-level classification

A separate warmed predictor forward call was captured with Torch 2.3. Its input
was `[1, 3, 196, 404]`: batch 1, three history frames, 196 patches per frame, and
384 visual + 10 proprioception + 10 action features. The transformer sees 588
tokens, six layers, 16 heads of width 64, and MLP width 2,048.

| Stage / operation | Computational classification | Observed structure |
|---|---|---|
| Frozen DINO visual encoder | Patch projection and dense matrix multiplication; normalization/attention | RGB 224 is resized to 196 for ViT-S/14; 196 output patch features |
| Action / proprioception embeddings | Tiny linear maps implemented as 1×1 Conv1d | 4 physical channels to 10 embedding channels |
| Predictor QKV projection | Dense GEMM | `[588,404] × [404,3072]` |
| Attention scores | Dense batched matrix multiplication | `[16,588,64] × [16,64,588]` |
| Attention normalization | Scaling, causal masking, softmax | Dense score storage; the causal mask does not invoke sparse matrix kernels |
| Attention/value product | Dense batched matrix multiplication | `[16,588,588] × [16,588,64]` |
| Predictor MLP | Dense GEMM and activation | `404 → 2048 → 404` per token |
| Goal scoring | Elementwise differences and reductions | Visual/proprioceptive feature distances |
| CEM elite selection | Top-k reduction, indexed gather, small statistical updates | Some indexed access; a small share of measured cycle time |
| Environment / rendering | CPU physics and software graphics | Separate from neural kernels |

The largest sampled kernels were Ampere SGEMMs. Across that single forward call,
the five leading SGEMM kernel groups totaled about 3.07 ms; six softmax kernels
totaled 0.173 ms. The raw trace and all operator shapes are retained. These are
batch-1 kernel measurements, distinct from the batch-16 live CEM workload.

Batch 1 does **not** make this predictor a matrix-vector workload: it processes
588 token rows. No sparse matrix kernels were observed in the sampled predictor.
The attention mask expresses causality while dense products still do the work.

A measured **roofline is still outstanding**. Torch's operator FLOP estimates
and kernel times do not supply hardware DRAM traffic or arithmetic intensity.
Compute/bandwidth limits and memory-traffic counters would be needed before
claiming that a kernel is compute- or memory-bound.

## Budget and goal-margin recheck

Job `22952138` used **467 seconds (7:47), or 0.12972 allocated GPU-hours**.
The user authorized at most 600 additional GPU seconds for this continuation.

A CPU-only fixture check found that the original goal frame was captured at the
first expert success, almost at the 5 cm threshold. A separate recheck captures
a goal after 20 consecutive successful expert steps. This is an explicit
development-protocol variation; its result must not be pooled with the original
two-trial comparison.

Recheck job `22952199` requested one GPU with a two-minute hard cap, a 110-second
process cap, and a 90-second soft planning deadline. Its launcher checked the
first job's terminal accounting before submission: **467 + 120 = 587 seconds**,
at most 9:47 across both jobs under the same 10-minute authorization. It refuses
a repeat or submission without enough confirmed remaining time.

The recheck completed successfully as a process but **did not reach**: seed
10000 ran all 100 actions, ending 0.064437 m from the benchmark target. This
means changing the goal fixture alone did not resolve that failed case. The
separate first-protocol success on seed 10001 remains independently verified.

Final accounting: the recheck used **91 seconds**, so the combined additional
allocation was **467 + 91 = 558 seconds (9:18), exactly 0.155 GPU-hours**.
This leaves 42 seconds of the authorized ten minutes unspent. Both GPU jobs
finished and no further GPU jobs were submitted.

The live `outputs/reach-v3-continuation-v1/summary.md` and `completion.json`
include the recheck's current/final state and combined accounting. The earlier
four-minute pilot is separate from this additional authorization; none of these
records claims to know the complete remaining semester balance.

## Artifacts and reproduction

A CPU-rendered demonstration is available at
`outputs/reach-v3-continuation-v1/demo/reach-v3-dino-wm-seed10001.mp4`.
It shows start, replayed DINO-WM motion, and the expert-generated goal reference,
with benchmark distance and success overlays. Simulator panels are vertically
flipped for upright display without changing the original model observations
or controls. The 93-action trajectory is played
at 10 actions/s, with start/end holds, for a 13.3-second video. It is explicitly
labeled as accelerated CPU replay; the original controller averaged 0.630
s/action. `demo/reach-v3-success.png` is the final poster and
`demo/replay-report.json` preserves validation/capture metadata. Rendering uses Mesa
llvmpipe and CPU libx264; it submits no GPU jobs and runs no neural inference.

Recreate the demonstration in a new directory, using CPU only:

```bash
./scripts/render-reach-demo.sh --seed 10001 --output outputs/reach-v3-demo-copy
```

The result directory `outputs/reach-v3-continuation-v1` contains:

- `model/training-report.json` and native-compatible best/latest checkpoints.
- `diagnostics-before.json`, `diagnostics-after.json`, and `goal-fixture-analysis.json`.
- `closed-loop-eval.log` and `closed-loop-eval-recovered.json` (two exact completed records).
- `action-replay-validation.json` (independent CPU replay).
- `expert-baseline.json`, `random-baseline.json`, and `workflow.json`.
- `kernel-profile/predictor-kernels.json` and the Chrome trace.
- `characterization.svg` / `.png` (prediction, stage, and kernel plots).
- `goalcheck/` (separate goal-margin protocol and accounting).

The original candidate generator was initialized with seed 10000 and shared
across episodes. Reproducing its successful second trial requires the same
preceding first trial, versions, and workload; a fresh one-episode seed-10001
invocation has a different candidate-generator state. Inside an existing GPU
allocation, the corresponding two-episode command is:

```bash
./scripts/reach-gpu.sh plan --device cuda \
  --checkpoint outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth \
  --seed 10000 --episodes 2 --max-steps 100 \
  --samples 16 --topk 4 --iterations 2 --horizon 5 \
  --goal-settle-steps 1 --profile-stages \
  --output outputs/reach-v3-reproduction.json
```

This direct command submits no job; it uses an already allocated GPU. No further
run is started by this document. Future evaluations save atomic per-episode
progress reports before starting another trial, so a later timeout preserves
completed trial data.

## Remaining work

Initial task competence is observed. Reliability across a substantially larger,
separate seed set remains unproven. Broader data collection and additional
training should follow analysis of failures and rollout drift rather than a
large unbounded training run. Preserve test seeds for final assessment after
development choices settle. Further GPU work requires a separately chosen
budget; no additional requests are automatic.
