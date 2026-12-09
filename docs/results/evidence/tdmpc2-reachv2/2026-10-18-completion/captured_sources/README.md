# Captured source versions

`run_completion.py`, `completion.py`, `profile_planner.py`, and `common.py` preserve the source used by the original main allocations, before the user narrowed scope. Their hashes can be compared with the main allocations' `source_hashes.json`. The active runner now performs core metrics only.

`quality_native.py` is the prepared, CPU-checked correction for native Reach TCP distance; it was not run as a GPU quality study. The old `completion.py` quality implementation measures hand-body distance instead. Retained legacy quality results are excluded from current conclusions. Precision/quality work was deferred by user instruction, recorded in `../scope_change.json`.

These files are capture metadata snapshots, not standalone launch locations. Original per-phase commands are in the raw `phases.json` files; restore the matching files into the harness directory only when reproducing a historical capture.
