# World-model inference characterization

We characterize inference in **TD-MPC2** and **DINO-WM** on NVIDIA A40, H200, and A100 GPUs. Our primary analysis covers A40 and H200; A100 measurements provide supplementary reference data.

Our [results report](docs/results/RESULTS_DATA.md) presents stage latency shares, hardware-counter evidence, GPU energy, memory use, and measured interventions. We retain configuration identities, timing boundaries, and evidence gaps across the five project branches.

| Location | Contents |
| --- | --- |
| [docs/results/](docs/results/README.md) | Report and data navigation, interpretation rules, and rebuild command. |
| [docs/results/tables/](docs/results/tables/README.md) | Flat CSVs for graphing and further analysis. |
| [docs/results/evidence/](docs/results/evidence/README.md) | Retained measurements organized by model, workload, and study. |
| [REFERENCES.md](REFERENCES.md) / [references.bib](references.bib) | Original repositories, model/method citations, and attribution scope. |
| [third_party/](third_party/README.md) | Unmodified upstream licenses, notices, and their retrieval commits. |

Our analysis is reproducible from the retained evidence using Python's standard library. Measurement harnesses are attributed to their source commits, and [.gitmodules](.gitmodules) records the original model repositories.
