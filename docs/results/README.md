# Consolidated results

Primary analysis: **A40 and H200**. A100 is retained separately.

| File | Use |
| --- | --- |
| [RESULTS_DATA.md](RESULTS_DATA.md) | Start here: coverage, all primary configurations, stages, counters, energy, interventions, and sources. |
| [graph_stages.csv](graph_stages.csv) | Flat primary stage table. Use `share_pct` with its recorded `total_ms`; filter `graph_eligible=true` for complete stage-share rows. |
| [coverage.csv](coverage.csv) | Explicit present/missing evidence by branch, workload, and GPU. |
| [overview.csv](overview.csv) | Planner latencies for all GPUs; filter `analysis_scope=primary`. |
| [A100_REFERENCE.md](A100_REFERENCE.md) | Supplementary A100 data. |
| [datasets.csv](datasets.csv) | Configuration identity, precision, endpoint, and source. |
| [stages.csv](stages.csv) / [hardware_counters.csv](hardware_counters.csv) | Full stage and counter tables, including A100. |
| [energy.csv](energy.csv) / [memory.csv](memory.csv) / [interventions.csv](interventions.csv) | Detailed metric tables. |
| [microbenchmarks.csv](microbenchmarks.csv) | Component-only and historical duplicate measurements. |
| [source_manifest.json](source_manifest.json) / [validation.json](validation.json) | Provenance, hashes, and checks. |

Blank cells mean unavailable/inapplicable. Different workloads, endpoints, or instrumented/clean timing domains must not be pooled.

Regenerate with `python3 docs/results/build_data_report.py`. All report inputs are included under `sources/`, so rebuilding works on either branch. Imported sources are immutable inputs.
