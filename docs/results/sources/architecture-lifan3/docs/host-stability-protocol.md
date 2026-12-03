# Prospective host-control experiment

Declared November 13, 2026, before submission. This is a new controlled experiment,
not a continuation of the stopped larger-window diagnostic. Preserve all earlier
failures and all outcomes of this experiment. No adaptive reruns or threshold changes.

## Motivation and hypotheses

Retrospective examination of the final 300-call H200 grid shows that passing the
warmup test does not guarantee stability during subsequent clean measurement.
Sixteen of its 21 blocks exceed 2% median span across consecutive 100-call measured
windows. The original audit checked warmup, not post-warmup drift. These retrospective
diagnostics cannot be used to relabel those original gate outcomes.

Test whether a constrained host-execution policy reduces measured-window variation
in the small eager planner. Original policy: eight allocated CPUs, eight intra-op
threads. Host-control policy: all process threads inherit affinity to the first
allocated logical CPU, with one intra-op/MKL/OpenBLAS thread. This is a composite
host-policy intervention, not an isolation of migration versus thread count. It
does not lock GPU clocks, isolate the node, or prove the origin of every fluctuation.

## Fixed design

- One H200 allocation, one GPU, eight allocated CPUs, at most one hour.
- Same TD-MPC2 checkpoint, cheetah-run reset, strict FP32, first-step boundary,
  seed one, 64 baseline candidates, eight elites, horizon five, three iterations.
- Seven configurations: baseline, candidates 256/1,024, horizons 3/7, iterations 1/6.
- Three independent process pairs per configuration, 42 processes total. Shuffle
  all 21 configuration/block pairs using Python `random.Random(20261113)`; alternate
  original/control and control/original ordering across adjacent pairs. No concurrent
  measurement processes. Each process starts fresh and restores the same replay.
- All processes use 100-call warmup windows, 1,500-call maximum warmup, and exactly
  300 subsequent clean calls. The unchanged warmup limits are 2% median/5% p95 span
  over three windows. Do not discard measured samples or search windows for a pass.
- Apply the same 2% median/5% p95 span limits to all three consecutive 100-call clean
  windows. A stable configuration requires all three processes to pass both tests.
- Block zero per policy/configuration captures shapes and attribution separately
  after clean timing. Keep these passes outside latency samples.
- Hash and snapshot this protocol and the executed sources before any measurements.
  Record full schedule, actual affinity, thread policy, hardware, and process exits.

## Analysis and stopping

Report every process's warmup and clean-window outcomes, medians, p95s, and raw
distributions. Compare original/control ratios per configuration/block; show their
range rather than treating individual calls as independent experimental replicates.
Check matched parameters, workloads, checkpoints, software, and exact reported
actions across policies. Retain original source and replay checks.

If all three controlled processes pass both gates at a configuration, describe its
timing under that host policy. Call a complete stable controlled grid only if all
seven configurations pass; do not replace failing original blocks with controlled
ones. A reduction in variability supports host-policy sensitivity but cannot
identify the exact scheduler/threading cause. No effect or continued instability
is a valid negative finding and must be reported.

Stop after this single fixed-budget experiment or its recorded infrastructure
failure. Do not expand to new GPUs, tasks, model sizes, precision, energy collection,
or repeated batches to obtain significance. The report must state whether the
remaining uncertainty is resolved, bounded, or still unresolved.
