# Architecture platform-study raw captures

Raw A40/H200 captures from the `architecture-lifan3` study (jobs 23726xxx–23899297, November 2026). Before this consolidation they existed only in an owner-only workspace, so the consolidated report used values copied from [gpu-study-results.md](gpu-study-results.md). The report builder now reads these files directly. It asserts that every raw mean matches the archived report within rounding.

The snapshot documents in this folder originally linked `results/<run>`. Those links now point to the locations below.

| Original path | Retained location |
| --- | --- |
| `results/study-tdmpc2-*`, `counter-tdmpc2-*`, `host-stability-*`, `tdmpc2-<job>.json` | [tdmpc2-cheetah/captures/platform-study-2026-11](../../tdmpc2-cheetah/captures/platform-study-2026-11/) |
| `results/study-dino-*`, `counter-dino-*`, `dino-<job>.json` | [dino-wm-pusht/captures/platform-study-2026-11](../../dino-wm-pusht/captures/platform-study-2026-11/) |
| `results/research-*.json`, `research-slurm-accounting.psv`, `research-summary/` | [run-index](run-index/) |
| `logs/` | [slurm-logs](slurm-logs/) |
| `benchmarks/` | [measurement-harness](../../shared-methodology/measurement-harness/) |
| `SETUP.md`, `setup/` | [environment](../../shared-methodology/environment/) |

**Not committed:** raw PyTorch profiler traces (`*.trace.json`, about 400 MiB) and Nsight Compute reports (`*.ncu-rep`). Every trace has a committed `*.trace-summary.json` with kernel totals. Counter CSVs and `summary.json` are retained next to each `.ncu-rep`. The binaries remain in the owner's Delta workspace.

**No energy or power** was measured in this study. Recorded power limits are configuration metadata only.

Each block JSON records parameters, warmup convergence, clean samples, memory, hardware/driver state, and source hashes. Block 0 also carries the instrumented stage attribution.

| Run | Workload | Role | Files |
| --- | --- | --- | --- |
| [counter-tdmpc2-next-3oiapLdi](../../tdmpc2-cheetah/captures/platform-study-2026-11/counter-tdmpc2-next-3oiapLdi/) | TD-MPC2 / cheetah-run | A40 tdmpc2 dynamics counters, N1024 | 10 |
| [counter-tdmpc2-next-VHVl81wH](../../tdmpc2-cheetah/captures/platform-study-2026-11/counter-tdmpc2-next-VHVl81wH/) | TD-MPC2 / cheetah-run | A40 tdmpc2 dynamics counters, N64 | 10 |
| [host-stability-bCryy8jo](../../tdmpc2-cheetah/captures/platform-study-2026-11/host-stability-bCryy8jo/) | TD-MPC2 / cheetah-run | H200 tdmpc2 host-policy experiment (original vs pinned single thread, 42 processes) | 54 |
| [study-tdmpc2-0EsB7MhJ](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-0EsB7MhJ/) | TD-MPC2 / cheetah-run | H200 tdmpc2 grid | 67 |
| [study-tdmpc2-61smAS0i](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-61smAS0i/) | TD-MPC2 / cheetah-run | A40 tdmpc2 graph iteration | 10 |
| [study-tdmpc2-MJl1bzxg](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-MJl1bzxg/) | TD-MPC2 / cheetah-run | H200 tdmpc2 baseline | 14 |
| [study-tdmpc2-NUibojjm](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-NUibojjm/) | TD-MPC2 / cheetah-run | A40 tdmpc2 graph full | 14 |
| [study-tdmpc2-NWLd6gAX](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-NWLd6gAX/) | TD-MPC2 / cheetah-run | A40 tdmpc2 graph pilot | 10 |
| [study-tdmpc2-PVFKWsiV](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-PVFKWsiV/) | TD-MPC2 / cheetah-run | unregistered attempt; source snapshot only, no measurements | 3 |
| [study-tdmpc2-TfQC8aXt](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-TfQC8aXt/) | TD-MPC2 / cheetah-run | A40 tdmpc2 protocol pilot (one block) | 10 |
| [study-tdmpc2-aPWzYZgY](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-aPWzYZgY/) | TD-MPC2 / cheetah-run | A40 tdmpc2 baseline | 14 |
| [study-tdmpc2-eFE77ooh](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-eFE77ooh/) | TD-MPC2 / cheetah-run | A40 tdmpc2 iteration anchor | 10 |
| [study-tdmpc2-jbPZ7fVL](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-jbPZ7fVL/) | TD-MPC2 / cheetah-run | A40 tdmpc2 score validation | 6 |
| [study-tdmpc2-kGWg4mlE](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-kGWg4mlE/) | TD-MPC2 / cheetah-run | A40 tdmpc2 graph candidate | 10 |
| [study-tdmpc2-mGceRQnl](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-mGceRQnl/) | TD-MPC2 / cheetah-run | H200 tdmpc2 score validation | 6 |
| [study-tdmpc2-mWw8oczH](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-mWw8oczH/) | TD-MPC2 / cheetah-run | A40 tdmpc2 candidate anchor | 10 |
| [study-tdmpc2-v8LPnf33](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-v8LPnf33/) | TD-MPC2 / cheetah-run | H200 tdmpc2 graph pilot | 6 |
| [study-tdmpc2-wBKsqqeP](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-wBKsqqeP/) | TD-MPC2 / cheetah-run | H200 tdmpc2 paired full | 14 |
| [study-tdmpc2-zG2rlnxp](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zG2rlnxp/) | TD-MPC2 / cheetah-run | H200 tdmpc2 extended grid | 71 |
| [study-tdmpc2-zqPp5mIo](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zqPp5mIo/) | TD-MPC2 / cheetah-run | H200 tdmpc2 diagnostic grid | 60 |
| [study-tdmpc2-zzyVxRfM](../../tdmpc2-cheetah/captures/platform-study-2026-11/study-tdmpc2-zzyVxRfM/) | TD-MPC2 / cheetah-run | A40 tdmpc2 paired | 10 |
| [counter-dino-predict-ZWqjBHFu](../../dino-wm-pusht/captures/platform-study-2026-11/counter-dino-predict-ZWqjBHFu/) | DINO-WM / PushT | A40 dino predictor counters, N64 | 10 |
| [study-dino-IjzeClBG](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-IjzeClBG/) | DINO-WM / PushT | A40 dino paired | 10 |
| [study-dino-NqZVxLRx](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-NqZVxLRx/) | DINO-WM / PushT | H200 dino paired full | 14 |
| [study-dino-OUBlM4BI](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-OUBlM4BI/) | DINO-WM / PushT | A40 dino score validation | 6 |
| [study-dino-RWfRJjq8](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-RWfRJjq8/) | DINO-WM / PushT | H200 dino baseline | 14 |
| [study-dino-dgmEeE6N](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-dgmEeE6N/) | DINO-WM / PushT | H200 dino cached pilot | 6 |
| [study-dino-faV5e9Wg](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-faV5e9Wg/) | DINO-WM / PushT | A40 dino candidate anchor | 10 |
| [study-dino-kU4hlLxt](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-kU4hlLxt/) | DINO-WM / PushT | H200 dino grid | 73 |
| [study-dino-lonYsaxF](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-lonYsaxF/) | DINO-WM / PushT | A40 dino protocol pilot (one block) | 10 |
| [study-dino-oyvJjHBm](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-oyvJjHBm/) | DINO-WM / PushT | A40 dino cached full | 14 |
| [study-dino-pp79VVT3](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-pp79VVT3/) | DINO-WM / PushT | A40 dino cached pilot | 10 |
| [study-dino-r9pK7Hnx](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-r9pK7Hnx/) | DINO-WM / PushT | A40 dino iteration anchor | 10 |
| [study-dino-wINqgZVY](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-wINqgZVY/) | DINO-WM / PushT | H200 dino score validation | 6 |
| [study-dino-xGYFkRqf](../../dino-wm-pusht/captures/platform-study-2026-11/study-dino-xGYFkRqf/) | DINO-WM / PushT | A40 dino baseline | 14 |

The [run registry](run-index/research-progress.json) records job IDs, gates, and the reason for every rerun. Keep failed and descriptive blocks distinct.
