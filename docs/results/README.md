# Consolidated results

Our [results report](RESULTS_DATA.md) presents consolidated inference measurements for TD-MPC2 and DINO-WM. Our primary analysis covers **A40/H200**; [A100_REFERENCE.md](A100_REFERENCE.md) provides supplementary measurements.

```text
docs/results/
├── RESULTS_DATA.md       primary report, including December measurements
├── A100_REFERENCE.md     supplementary A100 results
├── tables/               flat CSVs and their data dictionary
├── evidence/             original measurements organized by model/workload
└── scripts/              CPU-only rebuild and validation
third_party/              full upstream licenses and notices
REFERENCES.md             original repositories and citations
references.bib            bibliography for papers/slides
```

| Analysis | File |
| --- | --- |
| Four-workload stage split by compute/memory roofline side | [kernel_time_split.csv](tables/kernel_time_split.csv) |
| Stage latency / share of compatible instrumented total | [graph_stages.csv](tables/graph_stages.csv) |
| Profiled wall window: compute-side, memory-side, copies, idle | [profiled_wall_accounting.csv](tables/profiled_wall_accounting.csv) |
| Planner configurations and latency | [datasets.csv](tables/datasets.csv), [overview.csv](tables/overview.csv) |
| Hardware counters | [hardware_counters.csv](tables/hardware_counters.csv), [DINO stage rooflines](tables/dino_stage_roofline.csv) |
| Tyler sweep reliability and partial captures | [acceptance](tables/tyler_sweep_acceptance.csv), [counter coverage](tables/tyler_counter_coverage.csv) |
| Energy and optimizations | [energy.csv](tables/energy.csv), [decision blocks](tables/decision_energy_blocks.csv), [interventions.csv](tables/interventions.csv) |
| All remaining tables and column rules | [tables/README.md](tables/README.md) |
| Attribution and licensing | [REFERENCES.md](../../REFERENCES.md), [third_party/README.md](../../third_party/README.md) |
| Coverage gaps and Delta rerun queue | [RERUN_PLAN.md](RERUN_PLAN.md) |

Our reports and CSVs are regenerated with `python3 -B docs/results/scripts/build_data_report.py` and validated with `python3 -B docs/results/scripts/validate_bundle.py`, from the repository root. Reproduction requires Python 3.9+ and its standard library; analysis runs locally without GPU execution or network access.

Blank CSV values / `NA` in Markdown mean missing or inapplicable. We preserve workload, GPU, precision, fixture/checkpoint, configuration, timing domain, and acceptance flags. `graph_eligible=true` means a compatible stage-share denominator exists; it does not certify stable clean latency or a compute/memory bottleneck.

Large binary captures remain in the original measurement branches linked in [References](../../REFERENCES.md). All inputs consumed by the report builder are retained locally. The report rebuild checks numerical consistency without generating auxiliary tracking documents.
