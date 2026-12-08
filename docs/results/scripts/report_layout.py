"""Render primary A40/H200 and separate A100 data reports from normalized tables."""
from collections import defaultdict
from statistics import mean

TD = "evidence/tdmpc2-reachv2"
CYZ = "evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run"
ARCH = "evidence/cross-model-comparisons/platform-study/gpu-study-results.md"


def link(path, label="source"):
    return f"[{label}]({path})"


def build_reports(out, tables, table, cell):
    dmap = {r["dataset_id"]: r for r in tables["datasets"]}
    grouped_stages = defaultdict(list)
    for row in tables["stages"]:
        grouped_stages[row["dataset_id"]].append(row)
    for reference in [False, True]:
        allowed = {"A100"} if reference else {"A40", "H200"}
        selected = lambda name: [r for r in tables[name] if r["gpu"] in allowed]
        data = {name: selected(name) for name in tables if name != "kernel_evidence"}
        title = "A100 reference data" if reference else "A40 and H200 consolidated results"
        lines = [f"# {title}", "",
                 "Our collection covers measurements from October through December 2026.", ""]
        if reference:
            lines += ["Retained for reference; excluded from the primary A40/H200 graph data. " +
                      link("RESULTS_DATA.md", "Primary report") + ".", ""]
        else:
            lines += ["We consolidate measurements from five project branches. **A40/H200 coverage varies by workload and source.** Missing measurements remain NA. Our H200 results come from the architecture branch's raw platform-study captures, retained under the model/workload evidence folders and checked against its archived report.", "",
                      "| Analysis file | Contents |", "| --- | --- |",
                      "| [tables/graph_stages.csv](tables/graph_stages.csv) | Flat A40/H200 stage data: model, task, GPU, configuration, stage ms, compatible total ms, share, bound evidence, and source. No join required. |",
                      "| [tables/overview.csv](tables/overview.csv) | All retained planner latency configurations, with GPU/scope fields. |",
                      "| [tables/coverage.csv](tables/coverage.csv) | Branch × workload × GPU availability, including missing cells. |",
                      "| [A100_REFERENCE.md](A100_REFERENCE.md) | A100 tables, kept separate from the primary analysis. |",
                      "| [tables/datasets.csv](tables/datasets.csv) | Full identities, precision, horizon semantics, measurement boundaries, and sources. |", ""]
        sections = ["Coverage", "Whole-decision overview", "Configuration register", "Stage latency and shares",
                    "Hardware counters", "GPU energy", "Measured interventions", "Memory",
                    "Component-only measurements", "Source inventory and gaps"]
        lines += ["## Contents", ""] + [f"- [{x}](#{x.lower().replace(' ', '-')})" for x in sections] + ["",
                 "## Coverage", ""]
        labels = {
            "planner_measurements": "Planner measurements",
            "report_derived_raw_unavailable": "Report values; raw unavailable",
            "component_only": "Component only",
            "pending_no_measurements": "Pending; no measurements",
            "not_found_in_snapshot": "Not found",
            "counter_or_energy_measurements": "Counter / energy evidence",
        }
        wide = {}
        for r in tables["coverage"]:
            key = (r["source_branch"], r["model"], r["task"])
            wide.setdefault(key, dict(branch=key[0], workload=f"{key[1]} / {key[2]}"))[r["gpu"]] = labels[r["status"]]
        lines += [table(list(wide.values()), [("branch", "Branch"), ("workload", "Workload"),
                                              ("A40", "A40"), ("H200", "H200"), ("A100", "A100 reference")]), "",
                  "| Measurement rule | Convention |", "| --- | --- |",
                  "| Stage share | `100 × stage_ms / total_ms`, using the matching instrumented total. It is not a decomposition of separately measured clean latency. |",
                  "| Bound class | `mixed`, `unknown`, or `not_applicable` for whole stages where a single compute/memory limit is not established. Selected-kernel evidence is tabulated separately. |",
                  "| Roofline side | Position relative to calibrated arithmetic-intensity ridge; not proof of saturation. |",
                  "| NA | Missing or inapplicable, never measured zero. CSV uses blank cells. |",
                  "| Units | Latency in ms; energy in GPU joules; memory tables in MiB (2²⁰ bytes), CSV in bytes. |",
                  "| Repeats | Independent processes differ from repeated calls/windows in one process. |",
                  "| Horizon | TD: latent transitions. Tyler Reach: additional future controls. Architecture PushT: total supplied action chunks with 3 history frames. |",
                  "| Cross-study pooling | Keep branch/checkpoint/input/precision/endpoint identities separate, even when N/I/H match. |", "",
                  "## Whole-decision overview", "",
                  "Latency is the mean of process-block medians unless specified otherwise. Rows marked descriptive failed stability gates; paired energy-study rows use repeated native blocks within one process. Energy is shown only when measured for that exact dataset. An isolated component is not a planner decision.", ""]
        for gpu in sorted(allowed, key=lambda x: {"A40": 0, "H200": 1, "A100": 2}[x]):
            values = [dict(r, dataset=link("#" + r["dataset_id"], r["dataset_id"]) if r["dataset_id"] in grouped_stages else r["dataset_id"])
                      for r in data["overview"] if r["gpu"] == gpu]
            lines += [f"### {gpu} overview", "",
                      table(values, [("dataset", "Dataset"), ("task", "Task"), ("candidates", "N"), ("iterations", "I"),
                                     ("horizon", "H"), ("latency_ms", "Clean ms"), ("p95_ms", "p95 ms"),
                                     ("native_energy_J", "GPU J/decision"), ("processes", "Processes"), ("calls", "Calls"), ("status", "Acceptance / timing status")]), ""]
            if gpu == "H200":
                lines += ["H200 rows come from raw architecture captures. Three TD eager grids are kept separate (`orig30`, 100-call `grid`, and 300-call `diag300`); they have documented measured-window stationarity failures and are not a fully validated stable scaling curve. Stage shares come from one instrumented process per configuration. No H200 decision or stage energy was measured.", ""]
        lines += ["## Configuration register", "",
                  table(data["datasets"], [("dataset_id", "Dataset"), ("source_branch", "Branch"), ("model", "Model"),
                                           ("task", "Task"), ("gpu", "GPU"), ("candidates", "N"), ("iterations", "I"),
                                           ("horizon", "H"), ("elites", "Elites"), ("status", "Status")]), "",
                  "| Collection | Precision / endpoint / fixture |", "| --- | --- |",
                  "| mjbove2 Reach-v2 / cyz4 cheetah-run | Strict FP32; no TF32; 64 saved real observations; CPU state → CPU action; 24 proposals and all five Q networks. |",
                  "| Architecture | Strict FP32; no TF32; reset cheetah state or PushT validation episode 0; first physical CPU action. |",
                  "| Tyler November/December | FP32; no TF32; real Reach fixture and restored RNG; first physical CPU action. |",
                  "| Tyler October | FP32; no TF32; real Reach fixture; normalized CPU [5,4] sequence. |",
                  "| vpal2 historical A40 | Batch-1 encoding/rollout component profiles; no CEM planner; TF32 policy not in profile JSON. |",
                  "| vpal2 A100 planner | Released FP32/default path; simulator-shaped deterministic PushT arrays; selected five-action chunk. |", "",
                  "## Stage latency and shares", ""]
        keys = [key for key in grouped_stages if dmap[key]["gpu"] in allowed]
        preferred = ["cyz4-cheetah-a40-n512-i6-h3", "td-reach-a40-n512-i6-h3", "tyler-a40-dec01-comparison",
                     "tyler-a40-nov17-native", "tyler-a40-nov17-comparison", "arch-dino-a40-baseline"]
        keys = [key for key in preferred if key in keys] + [key for key in keys if key not in preferred]
        lines += [table([dict(dataset=link("#"+key,key), task=dmap[key]["task"], gpu=dmap[key]["gpu"],
                                  total=grouped_stages[key][0]["total_ms"]) for key in keys],
                        [("dataset", "Stage table"), ("task", "Task"), ("gpu", "GPU"), ("total", "Denominator ms")]), ""]
        for key in keys:
            d, rows = dmap[key], grouped_stages[key]
            lines += [f"### {key}", "",
                      f"{d['model']} / {d['task']} / {d['gpu']} — N={d['candidates']}, I={d['iterations']}, H={d['horizon']}, E={d.get('elites','NA')}.", "",
                      f"**Total: {cell(rows[0]['total_ms'])} ms.** {rows[0]['denominator_kind']}. "
                      f"Sample: {cell(rows[0]['stage_processes'])} process(es), {cell(rows[0]['stage_calls'])} call(s). " + link(rows[0]["source"]), "",
                      table(rows, [("stage", "Stage"), ("stage_ms", "Stage ms"), ("share_pct", "Share %"), ("bound_class", "Bound class")]), ""]
        lines += ["### Missing stage decompositions", "",
                  "| Workload / source | Missing evidence |", "| --- | --- |",
                  "| H200, all workloads | Architecture PushT and cheetah-run have instrumented-pass stage shares (one process). No H200 counters, energy, or Reach-v2/Reach-v3 captures. |",
                  "| Architecture cheetah-run | Stage maps use exclusive CUDA-stream ranges plus an uninstrumented remainder; their timing domain differs from cyz4's CUDA-event groups. |",
                  "| Architecture PushT | Instrumented-pass denominators include profiling overhead; they are not clean latency. |",
                  "| vpal2 A40 historical | Original batch-1 profiles lack planner shares; newer DINO captures above provide complete native GPU kernel shares, excluding host gaps and copies. |",
                  "| vpal2 A100 | Clean planner calls and separate microbenchmarks; no measured planner-stage breakdown. |", "",
                  "## Hardware counters", "",
                  "TD Reach/cyz4 counter rows use I=6/H=3 and occurrence-weighted cold replay. Coverage is native kernel-time coverage, not FLOP/byte coverage. Architecture coverage describes one selected invocation; its copy reference is not a universal measured DRAM ceiling.", "",
                  table(data["counters"], [("dataset_id", "Dataset"), ("stage", "Stage"), ("AI_flop_per_byte", "FLOP/B"),
                                           ("replay_TFLOPs", "TFLOP/s"), ("DRAM_GBps", "DRAM GB/s"),
                                           ("kernel_time_coverage_pct", "Coverage %"), ("roofline_side", "Roofline side"),
                                           ("applicable_roof_pct", "Applicable roof %"), ("bound_class", "Class")]), ""]
        if not reference:
            lines += ["### Selected kernel evidence", "",
                      "These extrema identify individual measured kernels, not a stage time split. Classification denotes supporting evidence near an empirical reference, not a universal saturation threshold. Exact symbols and references are in [tables/kernel_evidence.csv](tables/kernel_evidence.csv).", "",
                      table(tables["kernel_evidence"], [("dataset_id", "Dataset"), ("metric", "Selected metric"), ("value", "Rate"),
                                                       ("unit", "Unit"), ("calibration", "Reference"), ("reference_pct", "Reference %"),
                                                       ("classification", "Interpretation")]), "",
                      "Architecture PushT A40: one reported predictor GEMM reached **22.49 TFLOP/s** against **22.59 TFLOP/s** (compute-bound evidence). Reported softmax DRAM rate ~649 GB/s exceeds the logical-copy reference ~560.86 GB/s; this does not establish a calibrated whole-stage bandwidth limit. " + link(ARCH+"#10-bounded-counter-evidence"), ""]
        lines += ["## GPU energy", "",
                  "GPU only. Tyler raw telemetry is integrated with clipped linear trapezoids; gaps >0.5 s are excluded. Coverage remains explicit. No settled idle subtraction is available for Tyler November/December. An energy observation is tied to its own power pass, not a timed-call measurement.", ""]
        native = [r for r in data["energy"] if r["target"] == "decision"]
        isolated = [r for r in data["energy"] if r["target"] != "decision"]
        energy_columns = [("dataset_id", "Dataset"), ("target", "Target"), ("block", "Block"), ("arm", "Arm"), ("case", "Case"), ("joules_per_unit", "J/unit"),
                          ("unit", "Unit"), ("above_idle_joules", "Above-idle J/unit"), ("duration_s", "Window s"),
                          ("coverage_fraction", "Coverage")]
        lines += ["### Whole decisions", "", table(native, energy_columns), "", "### Isolated stages and components", "",
                  "Bundles replay all occurrences of one stage from a captured decision. Tyler fixtures replay one selected invocation. Nested predictor/attention/GEMM fixtures overlap. **Isolated energy rows do not form an additive decomposition of native decision energy.**", "",
                  table(isolated, energy_columns) if isolated else "No isolated-stage energy in this GPU scope.", "",
                  "## Measured interventions", "",
                  "Paired-pass baselines differ from clean baselines above. No energy savings are inferred from latency reductions.", "",
                  table(data["interventions"], [("dataset_id", "Dataset"), ("intervention", "Intervention"), ("baseline_ms", "Baseline ms"),
                                                ("optimized_ms", "Optimized ms"), ("reduction_pct", "Reduction %"), ("processes", "Processes"),
                                                ("pairs", "Pairs"), ("baseline_J", "Baseline J"), ("optimized_J", "Optimized J")]), "", "## Memory", "",
                  "Separate-pass allocated peaks; capacity is not DRAM traffic. Raw bytes and additional memory fields are in [tables/memory.csv](tables/memory.csv).", "",
                  table([dict(r, peak_MiB=r["peak_allocated_bytes"]/2**20 if r.get("peak_allocated_bytes") is not None else None)
                         for r in data["memory"]], [("dataset_id", "Dataset"), ("block", "Block"), ("cached", "Cached"), ("peak_MiB", "Peak allocated MiB")]), "",
                  "## Component-only measurements", "",
                  "No full-planner denominator; no stage share or compute/memory bound is assigned. Historical duplicate summaries remain in CSV and original snapshots, with `duplicate_summary=true`.", ""]
        by_source = defaultdict(list)
        for r in data["micro"]:
            if not r.get("duplicate_summary"):
                by_source[r["source"]].append(r)
        for source, rows in by_source.items():
            lines += ["### " + source.removeprefix("evidence/").replace("/", " · "), "",
                      f"{rows[0]['model']} / {rows[0]['gpu']}; allow_tf32={cell(rows[0].get('allow_tf32'))}. " + link(source), "",
                      table(rows, [("measurement", "Component / parameter sweep"), ("batch_size", "Batch"), ("precision", "Precision"),
                                   ("mean_ms", "Mean ms"), ("median_ms", "Median ms"), ("p95_ms", "p95 ms"), ("repeats", "Repeats")]), ""]
        lines += ["## Source inventory and gaps", ""]
        lines += ["Our retained evidence is organized by " + link("evidence/README.md", "model and workload") +
                  ". Original repositories and measurement branches are credited in " + link("../../REFERENCES.md", "References") + ".", "",
                  "| Source | Detailed tables / limits |", "| --- | --- |",
                  "| mjbove2 Reach | " + link(TD+"/2026-10-18-completion/report.md", "report") + "; A40 N1024 tail/update/action counters absent; new H200 sweep has no captures. |",
                  "| cyz4 cheetah | " + link(CYZ+"/completion/report.md", "report") + "; A40 all seven counter groups covered at N256/512/1024; A100 counters unavailable; no H200 captures. |",
                  "| cyz4 isolated energy / shapes | " + link(CYZ+"/stage-energy/stage_energy_summary.csv", "energy") + "; " + link(CYZ+"/stage-energy/stage_shapes_summary.csv", "shapes") + ". |",
                  "| Architecture | " + link(ARCH, "report") + "; " + link("evidence/cross-model-comparisons/platform-study/README.md", "raw capture index") + ". Profiler traces and `.ncu-rep` binaries are not committed. No energy or power measured. H200 TD native grid has documented instability. |",
                  "| Tyler | A40 November: one native clean process / one diagnostic stage call. December: three diagnostic calls; original December-1 counter probe rejected `--units`. New December sweep counters are retained separately above. No committed H200 capture. |",
                  "| vpal2 | " + link("evidence/cross-model-comparisons/original-index.md", "index") + "; historical A40 components plus new full DINO counter captures, paired decision energy, and isolated TD energy; A100 eight planner sweep cells, N600/I30 absent. No H200 captures. |", "",
                  "Reproducibility command: `python3 docs/results/scripts/build_data_report.py`. The analysis checks timing totals, input consistency, and recorded acceptance gates. Missing and failed measurements remain explicit.", ""]
        (out / ("A100_REFERENCE.md" if reference else "RESULTS_DATA.md")).write_text("\n".join(lines))

    (out / "README.md").write_text('# Consolidated results\n\nOur [results report](RESULTS_DATA.md) presents consolidated inference measurements for TD-MPC2 and DINO-WM. Our primary analysis covers **A40/H200**; [A100_REFERENCE.md](A100_REFERENCE.md) provides supplementary measurements.\n\n```text\ndocs/results/\n├── RESULTS_DATA.md       primary report, including December measurements\n├── A100_REFERENCE.md     supplementary A100 results\n├── tables/               flat CSVs and their data dictionary\n├── evidence/             original measurements organized by model/workload\n└── scripts/              CPU-only rebuild and validation\nthird_party/              full upstream licenses and notices\nREFERENCES.md             original repositories and citations\nreferences.bib            bibliography for papers/slides\n```\n\n| Analysis | File |\n| --- | --- |\n| Four-workload stage split by compute/memory roofline side | [kernel_time_split.csv](tables/kernel_time_split.csv) |\n| Stage latency / share of compatible instrumented total | [graph_stages.csv](tables/graph_stages.csv) |\n| Profiled wall window: compute-side, memory-side, copies, idle | [profiled_wall_accounting.csv](tables/profiled_wall_accounting.csv) |\n| Planner configurations and latency | [datasets.csv](tables/datasets.csv), [overview.csv](tables/overview.csv) |\n| Hardware counters | [hardware_counters.csv](tables/hardware_counters.csv), [DINO stage rooflines](tables/dino_stage_roofline.csv) |\n| Tyler sweep reliability and partial captures | [acceptance](tables/tyler_sweep_acceptance.csv), [counter coverage](tables/tyler_counter_coverage.csv) |\n| Energy and optimizations | [energy.csv](tables/energy.csv), [decision blocks](tables/decision_energy_blocks.csv), [interventions.csv](tables/interventions.csv) |\n| All remaining tables and column rules | [tables/README.md](tables/README.md) |\n| Attribution and licensing | [REFERENCES.md](../../REFERENCES.md), [third_party/README.md](../../third_party/README.md) |\n| Coverage gaps and Delta rerun queue | [RERUN_PLAN.md](RERUN_PLAN.md) |\n\nOur reports and CSVs are regenerated with `python3 -B docs/results/scripts/build_data_report.py` and validated with `python3 -B docs/results/scripts/validate_bundle.py`, from the repository root. Reproduction requires Python 3.9+ and its standard library; analysis runs locally without GPU execution or network access.\n\nBlank CSV values / `NA` in Markdown mean missing or inapplicable. We preserve workload, GPU, precision, fixture/checkpoint, configuration, timing domain, and acceptance flags. `graph_eligible=true` means a compatible stage-share denominator exists; it does not certify stable clean latency or a compute/memory bottleneck.\n\nLarge binary captures remain in the original measurement branches linked in [References](../../REFERENCES.md). All inputs consumed by the report builder are retained locally. The report rebuild checks numerical consistency without generating auxiliary tracking documents.\n')
