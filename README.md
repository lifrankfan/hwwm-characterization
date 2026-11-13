# hwwm-characterization

GPU characterization of pretrained DINO-WM and TD-MPC2 inference and planning on NCSA Delta.

- [Engineer handoff and run-data locations](docs/run-data.md)
- [Data archive and restoration (unpublished)](docs/release-data.md)
- [Research plan](docs/gpu-research-plan.md)
- [Scientific evidence review](docs/characterization-review.md)
- [Study results and limitations](docs/gpu-study-results.md)
- [Installation and smoke checks](SETUP.md)
- [Study execution and analysis protocol](docs/gpu-study-protocol.md)
- [World-model architecture overview](docs/world-models.md)

Repository-owned profiling and analysis code lives in `benchmarks/`; environment definitions and compatibility patches live in `setup/`. The upstream models remain Git submodules. Downloaded weights, datasets, environments, and raw measurements are ignored by Git.

The current collection includes A40/H200 latency, memory, traces, and selected
hardware counters. It does not include measured energy or workload-average power.
The final TD-MPC2 diagnostic passed 20/21 process blocks; the full stable scaling
gate remains unmet. A retrospective check also found drift after passing warmup;
the completed host-control experiment did not resolve the instability. See the
results report before interpreting or reusing timings.

Start a fresh checkout with `git submodule update --init --recursive`, then follow
`SETUP.md`, including the DINO compatibility patch. For script roles and local
checks, see [benchmarks/README.md](benchmarks/README.md). Raw data links require a
separate copy of the ignored `results/` tree; a Git clone alone does not contain it.
