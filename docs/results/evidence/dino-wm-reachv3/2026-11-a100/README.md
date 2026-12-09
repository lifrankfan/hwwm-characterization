# New Reach-v3 results

The separate suite in `../experiments/reach_comparison/` writes here.
`prepared-v1/` freezes sources/assets before allocation. Each launch creates a
new `run-JOB_ID/`; existing directories cannot be overwritten. Raw traces,
calls, phase logs, manifests and the budget ledger stay with that run.

Run `report.py` after the GPU job exits to create `analysis/` with CSV/JSON,
figures, and a six-question evidence report. This folder contains no newly
measured results until you execute the suite on the GPU server.
