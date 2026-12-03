"""Render primary A40/H200 and separate A100 data reports from normalized tables."""
from collections import defaultdict
from statistics import mean

TD = "sources/tdmpc2-profiling-mjbove2/experiments/tdmpc2/reachv2"
CYZ = "sources/tdmpc2-profiling-cyz4/experiments/tdmpc2/cheetah/2026-11-18-cheetah-run"
ARCH = "sources/architecture-lifan3/docs/gpu-study-results.md"


def link(path, label="source"):
    return f"[{label}]({path})"


def build_reports(out, tables, manifest, table, cell):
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
                 f"Branch snapshot: {manifest['snapshot_utc']}. Target branch: `{manifest['target_branch']}`.", ""]
        if reference:
            lines += ["Retained for reference; excluded from the primary A40/H200 graph data. " +
                      link("RESULTS_DATA.md", "Primary report") + ".", ""]
        else:
            lines += ["All five requested branches were inspected. **A40/H200 coverage is not complete across branches.** Missing measurements remain NA. H200 numbers currently come from architecture's committed reports; its raw artifacts are inaccessible.", "",
                      "| Analysis file | Contents |", "| --- | --- |",
                      "| [graph_stages.csv](graph_stages.csv) | Flat A40/H200 stage data: model, task, GPU, configuration, stage ms, compatible total ms, share, bound evidence, and source. No join required. |",
                      "| [overview.csv](overview.csv) | All retained planner latency configurations, with GPU/scope fields. |",
                      "| [coverage.csv](coverage.csv) | Branch × workload × GPU availability, including missing cells. |",
                      "| [A100_REFERENCE.md](A100_REFERENCE.md) | A100 tables, kept separate from the primary analysis. |",
                      "| [datasets.csv](datasets.csv) | Full identities, precision, horizon semantics, measurement boundaries, and sources. |", ""]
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
                  "Clean latency is the mean of process-block medians unless the source specifies one process. Energy is shown only when measured for that exact dataset. An isolated component is not a planner decision.", ""]
        for gpu in sorted(allowed, key=lambda x: {"A40": 0, "H200": 1, "A100": 2}[x]):
            values = [dict(r, dataset=link("#" + r["dataset_id"], r["dataset_id"]) if r["dataset_id"] in grouped_stages else r["dataset_id"])
                      for r in data["overview"] if r["gpu"] == gpu]
            lines += [f"### {gpu} overview", "",
                      table(values, [("dataset", "Dataset"), ("task", "Task"), ("candidates", "N"), ("iterations", "I"),
                                     ("horizon", "H"), ("latency_ms", "Clean ms"), ("p95_ms", "p95 ms"),
                                     ("native_energy_J", "GPU J/decision"), ("processes", "Processes"), ("calls", "Calls")]), ""]
            if gpu == "H200":
                lines += ["H200 rows are report-derived. The architecture TD eager grid has documented stationarity failures; those rows remain descriptive and are not a fully validated stable scaling curve. No H200 decision/stage energy or complete stage-share table was found.", ""]
        lines += ["## Configuration register", "",
                  table(data["datasets"], [("dataset_id", "Dataset"), ("source_branch", "Branch"), ("model", "Model"),
                                           ("task", "Task"), ("gpu", "GPU"), ("candidates", "N"), ("iterations", "I"),
                                           ("horizon", "H"), ("elites", "Elites"), ("status", "Status")]), "",
                  "| Collection | Precision / endpoint / fixture |", "| --- | --- |",
                  "| mjbove2 Reach-v2 / cyz4 cheetah-run | Strict FP32; no TF32; 64 saved real observations; CPU state → CPU action; 24 proposals and all five Q networks. |",
                  "| Architecture | Strict FP32; no TF32; reset cheetah state or PushT validation episode 0; first physical CPU action. |",
                  "| Tyler November/December | FP32; no TF32; real Reach fixture and restored RNG; first physical CPU action. |",
                  "| Tyler October | FP32; no TF32; real Reach fixture; normalized CPU [5,4] sequence. |",
                  "| vpal2 A40 | Batch-1 encoding/rollout component profiles; no CEM planner; TF32 policy not in profile JSON. |",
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
                  "| H200, all workloads | No accessible complete stage-share denominator. Architecture has reported clean latency and interventions only. |",
                  "| Architecture cheetah-run | Complete stage maps remain in inaccessible raw artifacts. cyz4 is a separate cheetah study/configuration. |",
                  "| Architecture PushT A40 | Two reported kernel sums retained; no compatible complete total. Do not divide them by clean latency. |",
                  "| vpal2 A40 | Component-only profiles; no full-planner stage shares. |",
                  "| vpal2 A100 | Clean planner calls and separate microbenchmarks; no measured planner-stage breakdown. |", "",
                  "## Hardware counters", "",
                  "TD Reach/cyz4 counter rows use I=6/H=3 and occurrence-weighted cold replay. Coverage is native kernel-time coverage, not FLOP/byte coverage. Architecture coverage describes one selected invocation; its copy reference is not a universal measured DRAM ceiling.", "",
                  table(data["counters"], [("dataset_id", "Dataset"), ("stage", "Stage"), ("AI_flop_per_byte", "FLOP/B"),
                                           ("replay_TFLOPs", "TFLOP/s"), ("DRAM_GBps", "DRAM GB/s"),
                                           ("kernel_time_coverage_pct", "Coverage %"), ("roofline_side", "Roofline side"),
                                           ("applicable_roof_pct", "Applicable roof %"), ("bound_class", "Class")]), ""]
        if not reference:
            lines += ["### Selected kernel evidence", "",
                      "These extrema identify individual measured kernels, not a stage time split. Classification denotes supporting evidence near an empirical reference, not a universal saturation threshold. Exact symbols and references are in [kernel_evidence.csv](kernel_evidence.csv).", "",
                      table(tables["kernel_evidence"], [("dataset_id", "Dataset"), ("metric", "Selected metric"), ("value", "Rate"),
                                                       ("unit", "Unit"), ("calibration", "Reference"), ("reference_pct", "Reference %"),
                                                       ("classification", "Interpretation")]), "",
                      "Architecture PushT A40: one reported predictor GEMM reached **22.49 TFLOP/s** against **22.59 TFLOP/s** (compute-bound evidence). Reported softmax DRAM rate ~649 GB/s exceeds the logical-copy reference ~560.86 GB/s; this does not establish a calibrated whole-stage bandwidth limit. " + link(ARCH+"#10-bounded-counter-evidence"), ""]
        lines += ["## GPU energy", "",
                  "GPU only. Tyler raw telemetry is integrated with clipped linear trapezoids; gaps >0.5 s are excluded. Coverage remains explicit. No settled idle subtraction is available for Tyler November/December. An energy observation is tied to its own power pass, not a timed-call measurement.", ""]
        native = [r for r in data["energy"] if r["target"] == "decision"]
        isolated = [r for r in data["energy"] if r["target"] != "decision"]
        energy_columns = [("dataset_id", "Dataset"), ("target", "Target"), ("block", "Block"), ("joules_per_unit", "J/unit"),
                          ("unit", "Unit"), ("above_idle_joules", "Above-idle J/unit"), ("duration_s", "Window s"),
                          ("coverage_fraction", "Coverage")]
        lines += ["### Whole decisions", "", table(native, energy_columns), "", "### Isolated stages and components", "",
                  "Bundles replay all occurrences of one stage from a captured decision. Tyler fixtures replay one selected invocation. Nested predictor/attention/GEMM fixtures overlap. **Do not sum isolated energy rows into native decision energy.**", "",
                  table(isolated, energy_columns) if isolated else "No isolated-stage energy in this GPU scope.", "",
                  "## Measured interventions", "",
                  "Paired-pass baselines differ from clean baselines above. No energy savings are inferred from latency reductions.", "",
                  table(data["interventions"], [("dataset_id", "Dataset"), ("intervention", "Intervention"), ("baseline_ms", "Baseline ms"),
                                                ("optimized_ms", "Optimized ms"), ("reduction_pct", "Reduction %"), ("processes", "Processes"),
                                                ("pairs", "Pairs")]), "", "## Memory", "",
                  "Separate-pass allocated peaks; capacity is not DRAM traffic. Raw bytes and additional memory fields are in [memory.csv](memory.csv).", "",
                  table([dict(r, peak_MiB=r["peak_allocated_bytes"]/2**20 if r.get("peak_allocated_bytes") is not None else None)
                         for r in data["memory"]], [("dataset_id", "Dataset"), ("block", "Block"), ("cached", "Cached"), ("peak_MiB", "Peak allocated MiB")]), "",
                  "## Component-only measurements", "",
                  "No full-planner denominator; no stage share or compute/memory bound is assigned. Historical duplicate summaries remain in CSV and original snapshots, with `duplicate_summary=true`.", ""]
        by_source = defaultdict(list)
        for r in data["micro"]:
            if not r.get("duplicate_summary"):
                by_source[r["source"]].append(r)
        for source, rows in by_source.items():
            lines += ["### " + source.removeprefix("sources/vpal2/results/raw/").replace("/", " · "), "",
                      f"{rows[0]['model']} / {rows[0]['gpu']}; allow_tf32={cell(rows[0].get('allow_tf32'))}. " + link(source), "",
                      table(rows, [("measurement", "Component / parameter sweep"), ("batch_size", "Batch"), ("precision", "Precision"),
                                   ("mean_ms", "Mean ms"), ("median_ms", "Median ms"), ("p95_ms", "p95 ms"), ("repeats", "Repeats")]), ""]
        lines += ["## Source inventory and gaps", ""]
        inventory = [dict(branch=r["branch"],commit=r["commit"],files=r["files"],MB=r["bytes"]/1e6,
                          location=link(f"sources/{r['branch']}/", "snapshot")) for r in manifest["sources"]]
        lines += [table(inventory, [("branch", "Branch"), ("commit", "Commit"), ("files", "Files"), ("MB", "MB"), ("location", "Copy")]), "",
                  "All report inputs are included in this folder, including " + link(TD, "mjbove2's committed Reach-v2 results") + ". Imported files retain original bytes and paths. [source_manifest.json](source_manifest.json) records Git blob IDs, SHA-256, branch tips, and unavailable sources.", "",
                  "| Source | Detailed tables / limits |", "| --- | --- |",
                  "| mjbove2 Reach | " + link(TD+"/2026-10-18-completion/report.md", "report") + "; A40 N1024 tail/update/action counters absent; new H200 sweep has no captures. |",
                  "| cyz4 cheetah | " + link(CYZ+"/completion/report.md", "report") + "; A40 all seven counter groups covered at N256/512/1024; A100 counters unavailable; no H200 captures. |",
                  "| cyz4 isolated energy / shapes | " + link(CYZ+"/stage-energy/stage_energy_summary.csv", "energy") + "; " + link(CYZ+"/stage-energy/stage_shapes_summary.csv", "shapes") + ". |",
                  "| Architecture | " + link(ARCH, "report") + "; raw directory `/u/lfan2/hwwm-characterization/results` denied access. No integrated energy. H200 TD native grid has documented instability. |",
                  "| Tyler | A40 November: one native clean process / one diagnostic stage call. December: three diagnostic calls; counter probe rejected `--units`, run remains partial. No committed H200 capture. |",
                  "| vpal2 | " + link("sources/vpal2/results/README.md", "index") + "; A40 component-only; A100 eight planner sweep cells, N600/I30 absent. No H200 captures. |", "",
                  "Rebuild: `python3 docs/results/build_data_report.py`. [validation.json](validation.json) contains numerical checks and consumed-input hashes. Source records with failed or missing evidence remain explicit.", ""]
        (out / ("A100_REFERENCE.md" if reference else "RESULTS_DATA.md")).write_text("\n".join(lines))

    (out / "README.md").write_text("\n".join([
        "# Consolidated results", "", "Primary analysis: **A40 and H200**. A100 is retained separately.", "",
        "| File | Use |", "| --- | --- |",
        "| [RESULTS_DATA.md](RESULTS_DATA.md) | Start here: coverage, all primary configurations, stages, counters, energy, interventions, and sources. |",
        "| [graph_stages.csv](graph_stages.csv) | Flat primary stage table. Use `share_pct` with its recorded `total_ms`; filter `graph_eligible=true` for complete stage-share rows. |",
        "| [coverage.csv](coverage.csv) | Explicit present/missing evidence by branch, workload, and GPU. |",
        "| [overview.csv](overview.csv) | Planner latencies for all GPUs; filter `analysis_scope=primary`. |",
        "| [A100_REFERENCE.md](A100_REFERENCE.md) | Supplementary A100 data. |",
        "| [datasets.csv](datasets.csv) | Configuration identity, precision, endpoint, and source. |",
        "| [stages.csv](stages.csv) / [hardware_counters.csv](hardware_counters.csv) | Full stage and counter tables, including A100. |",
        "| [energy.csv](energy.csv) / [memory.csv](memory.csv) / [interventions.csv](interventions.csv) | Detailed metric tables. |",
        "| [microbenchmarks.csv](microbenchmarks.csv) | Component-only and historical duplicate measurements. |",
        "| [source_manifest.json](source_manifest.json) / [validation.json](validation.json) | Provenance, hashes, and checks. |", "",
        "Blank cells mean unavailable/inapplicable. Different workloads, endpoints, or instrumented/clean timing domains must not be pooled.", "",
        "Regenerate with `python3 docs/results/build_data_report.py`. All report inputs are included under `sources/`, so rebuilding works on either branch. Imported sources are immutable inputs.", "",
    ]))
