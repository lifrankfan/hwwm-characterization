"""December updates: preserve timing domains, acceptance failures, and source scope."""
from collections import defaultdict
import csv
import gzip
import io
import math
from statistics import mean, median


def metric_rows(api, path):
    """Read both Nsight CSV schemas, following Tyler's retained assemble.py units."""
    if not path.exists():
        return []
    api.inputs.add(path)
    lines = path.read_text(errors="replace").splitlines()
    start = next((i for i, line in enumerate(lines) if '"Kernel Name"' in line and
                  ('"Metric Name"' in line or '"gpu__time_duration.sum"' in line)), None)
    if start is None:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines[start:])))
    long = "Metric Name" in reader.fieldnames
    units, groups = {}, defaultdict(dict)
    for row in reader:
        if not long and not row.get("ID"):
            if row.get("gpu__time_duration.sum"):
                units = row
            continue
        if not row.get("Kernel Name"):
            continue
        values = [(row.get("Metric Name"), row.get("Metric Value"), row.get("Metric Unit"))] if long else [
            (key, row.get(key), units.get(key)) for key in reader.fieldnames if "__" in key]
        for key, raw, unit in values:
            try:
                value = float(raw.replace(",", ""))
            except (ValueError, TypeError, AttributeError):
                continue
            if math.isfinite(value):
                groups[(row.get("ID"), row["Kernel Name"])][key] = (value, unit)
    records = []
    for (identity, kernel), metrics in groups.items():
        def val(key, allowed):
            item = metrics.get(key)
            return item[0] if item and item[1] in allowed else None
        t = metrics.get("gpu__time_duration.sum")
        scales = {"nsecond": 1e-9, "ns": 1e-9, "usecond": 1e-6, "us": 1e-6,
                  "msecond": 1e-3, "ms": 1e-3, "second": 1, "s": 1}
        seconds = t[0] * scales[t[1]] if t and t[1] in scales else None
        read = val("dram__bytes_read.sum", {"byte", "B"})
        write = val("dram__bytes_write.sum", {"byte", "B"})
        inst = [val("smsp__sass_thread_inst_executed_op_" + name + "_pred_on.sum",
                    {"inst", "instruction", "instructions"}) for name in ["fadd", "fmul", "ffma"]]
        flop = inst[0] + inst[1] + 2 * inst[2] if all(x is not None for x in inst) else None
        traffic = read + write if read is not None and write is not None else None
        records.append(dict(launch_id=identity, kernel_name=kernel, replay_seconds=seconds,
                            scalar_fp32_flops=flop, dram_bytes=traffic,
                            AI_flop_per_byte=flop / traffic if flop is not None and traffic else None))
    return records


def counter_analysis(api, capture):
    workload = "dino-wm-pusht" if "pusht" in capture else "dino-wm-reachv3"
    return api.OUT / "evidence" / workload / "counters/a40-n64-i3-h3/analysis"


def decision_energy_files(api):
    return sorted(path for workload in ["dino-wm-pusht", "tdmpc2-cheetah"]
                  for path in (api.OUT / "evidence" / workload / "energy/decision").glob("*/energy.json"))


def collect(api):
    extra = {name: [] for name in ["kernel_time_split", "profiled_wall_accounting", "dino_stage_roofline",
                                  "tyler_sweep_acceptance", "tyler_counter_coverage", "tyler_counter_kernels",
                                  "decision_energy_blocks"]}
    v = api.OUT / "evidence/cross-model-comparisons/a40-2026-12"
    t = api.OUT / "evidence/dino-wm-reachv3/2026-12-sweep/captures"
    measurements = t / "measurements-run-24885164"
    counter_run = t / "counters-run-24901571"
    # Five independent configurations, never relabel unconverged blocks as stable baselines.
    for name in ["n64-i3", "n16-i3", "n64-i1", "n256-i3", "n64-i6"]:
        n, i = map(int, name.replace("n", "").split("-i"))
        run = measurements / name
        identity = "tyler-a40-dec04-" + name
        d = api.dataset(identity, "tyler", "DINO-WM", "Reach-v3", "A40", n, i, 3,
                        measurements / "prepared/manifest.json", elites=8,
                        horizon_semantics="additional future controls; history 3",
                        input_source="fixed real Reach fixture; restored RNG",
                        status="budgeted sweep; inspect stability and per-target completion")
        medians, counts, accepted = [], [], []
        for block in range(3):
            folder = run / f"clean-{block}"
            calls = [r for r in api.jsonl(folder / "calls.jsonl") if r["kind"] == "measured"]
            warm = api.jsonl(folder / "warmup.jsonl")
            drift = api.jsonl(folder / "drift.jsonl")
            valid = bool(len(calls) == 6 and warm and warm[-1]["converged"] and drift
                         and drift[-1]["passed"] and drift[-1]["replay_plan_identical"]
                         and (folder / "complete.json").exists())
            accepted.append(valid)
            extra["tyler_sweep_acceptance"].append(dict(dataset_id=identity, config=name, block=block,
                measured_calls=len(calls), warmup_converged=bool(warm and warm[-1]["converged"]),
                drift_passed=bool(drift and drift[-1]["passed"]), accepted_stable_block=valid,
                source=api.relative(folder / "calls.jsonl")))
            if calls:
                medians.append(median(r["seconds"] for r in calls) * 1000)
                counts.append(len(calls))
            for r in api.jsonl(folder / "memory.jsonl"):
                api.memory.append(dict(r, dataset_id=identity, source=api.relative(folder / "memory.jsonl")))
        if medians:
            api.add_latency(d, medians, processes=len(medians), calls=sum(counts), source=run,
                status=f"{sum(accepted)}/3 stable blocks; descriptive only" if not all(accepted) else "3/3 stable blocks",
                statistic="mean of observed process-block medians; acceptance in tyler_sweep_acceptance.csv")
        parity = api.jsonl(run / "diagnostics/equivalence.jsonl")
        assert parity and all(r["status"] == "passed" for r in parity)
        groups, totals = defaultdict(lambda: defaultdict(float)), {}
        for r in api.jsonl(run / "diagnostics/stages.jsonl"):
            groups[r["decision"]][r["group_id"]] += r["exclusive_seconds"] * 1000
            if r["leaf_stage_id"] == "end_to_end":
                totals[r["decision"]] = r["inclusive_seconds"] * 1000
        complete = {k: vals for k, vals in groups.items() if k in totals and
                    math.isclose(sum(vals.values()), totals[k], abs_tol=1e-4)}
        if complete:
            names = set.union(*(set(vals) for vals in complete.values()))
            values = {key: mean(vals.get(key, 0) for vals in complete.values()) for key in sorted(names)}
            api.add_stages(d, values, run / "diagnostics/stages.jsonl",
                           "exclusive synchronized wall; not clean total", 1, len(complete),
                           total=mean(totals[k] for k in complete))
        api.checks.append(dict(check="new_tyler_stage_parity_and_exclusive_totals", dataset_id=identity,
                               passed=bool(complete) and len(complete) == len(groups)))
        for phase in ["energy", "isolated-energy"]:
            for row in api.jsonl(run / phase / "energy-windows.jsonl"):
                value = api.integrate_power(run / phase / "power.csv", row["start_unix_ns"], row["end_unix_ns"])
                valid = value["coverage_fraction"] >= .99
                total = value.pop("total_joules")
                api.energy.append(dict(dataset_id=identity, target=row["target"], block=row["block"],
                    measurement_kind="whole_decision" if row["target"] == "decision" else "isolated_component",
                    unit="decision" if row["target"] == "decision" else "selected isolated invocation",
                    joules_per_unit=total / row["invocations"] if valid and total is not None else None,
                    invocations=row["invocations"], **value,
                    status=">=99% coverage; no settled idle baseline; isolated targets overlap" if valid else "partial; insufficient telemetry coverage",
                    source=api.relative(run / phase / "energy-windows.jsonl")))
        for target in ["history_encoder", "predictor_early", "predictor_late", "predictor_attention", "predictor_gemm"]:
            path = counter_run / name / f"counter-{target}-metrics.csv"
            samples = metric_rows(api, path)
            finished = (counter_run / name / f"counter-{target}/complete.json").exists()
            extra["tyler_counter_coverage"].append(dict(dataset_id=identity, target=target,
                kernel_records=len(samples), worker_completed=finished,
                complete_scalar_metrics=bool(samples) and all(all(r[k] is not None for k in
                    ["scalar_fp32_flops", "dram_bytes", "replay_seconds"]) for r in samples),
                whole_stage_time_coverage=None, selected_invocation_time_coverage=None,
                status="selected invocation only; no exported native correlation; parent/child targets overlap",
                source=api.relative(path) if path.exists() else api.relative(counter_run / name)))
            for row in samples:
                extra["tyler_counter_kernels"].append(dict(dataset_id=identity, target=target, **row,
                    worker_completed=finished, bound_class="unknown", source=api.relative(path)))
    # Full DINO captures use native kernel duration weights with cold-replay counters.
    for task, folder in [("PushT", "dino_pusht_n64-i3-h3_job24884572"),
                         ("Reach-v3", "dino_reach_n64-i3-h3_job24885283")]:
        analysis = counter_analysis(api, folder)
        identity = "vpal-a40-dec-dino-" + ("pusht" if task == "PushT" else "reach")
        d = api.dataset(identity, "vpal2", "DINO-WM", task, "A40", 64, 3, 3,
                        analysis / "summary.json", elites=30 if task == "PushT" else 8,
                        boundary="profiled native GPU kernels within captured decision; excludes CPU gaps/copies",
                        input_source="retained counter and fixture metadata",
                        horizon_semantics="see retained capture settings",
                        status="full ordinal counter/native join; GPU kernel timing domain")
        summary = api.read_json(analysis / "summary.json")
        assert summary["join"]["aligned"] and summary["join"]["name_mismatches"] == 0
        rows = api.read_csv(analysis / "stage_roofline.csv")
        api.add_stages(d, {r["name"]: float(r["kernel_time_ms"]) for r in rows},
                       analysis / "stage_roofline.csv", "sum of captured native GPU kernel durations; excludes CPU gaps/copies", 1, 1)
        for row in rows:
            extra["dino_stage_roofline"].append(dict(dataset_id=identity, **row, source=api.relative(analysis / "stage_roofline.csv")))
            api.counters.append(dict(dataset_id=identity, stage=row["name"],
                scope="full native/replay ordinal join; native duration weights; cold-cache scalar FP32 counters",
                AI_flop_per_byte=api.number(row["aggregate_AI_flop_per_byte"]),
                replay_TFLOPs=api.number(row["replay_TFLOPs"]), DRAM_GBps=api.number(row["DRAM_GBps"]),
                kernel_time_coverage_pct=api.number(row["counter_time_coverage_pct"]),
                compute_reference_TFLOPs=summary["roofs"]["compute_flop_s"] / 1e12,
                bandwidth_reference_GBps=summary["roofs"]["bandwidth_byte_s"] / 1e9,
                roofline_side=row["aggregate_side"], applicable_roof_pct=api.number(row["applicable_roof_pct"]),
                bound_class="unknown", limitation="Ridge-side classification; no automatic whole-stage bottleneck assignment",
                source=api.relative(analysis / "stage_roofline.csv")))
        kernels = api.read_csv(analysis / "kernels.csv")
        assert len(kernels) == summary["join"]["ncu_kernels"]
        api.checks.append(dict(check="new_dino_native_counter_join", dataset_id=identity, passed=True,
                               kernels=len(kernels), name_mismatches=0))
    # Keep the corrected cross-model chart data. Its labels describe roofline sides.
    chart = v / "figures/gpu_time_breakdown/gpu_time_breakdown_data.csv"
    rows = api.read_csv(chart)
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    for model, records in by_model.items():
        total = sum(float(r["gpu_time_ms_per_decision"]) for r in records)
        assert abs(sum(float(r["pct_of_total"]) for r in records) - 100) < .06
        for r in records:
            extra["kernel_time_split"].append(dict(model_configuration=model, gpu="A40", stage=r["stage"],
                roofline_side=r["bound"] + "-side", kernel_ms=float(r["gpu_time_ms_per_decision"]),
                total_kernel_ms=total, share_kernel_pct=100 * float(r["gpu_time_ms_per_decision"]) / total,
                source_reported_share_pct=float(r["pct_of_total"]), bound_class="unknown",
                classification_rule="scalar FP32 FLOPs / cold-replay DRAM bytes relative to calibrated ridge; not proof of saturation",
                denominator_kind="native GPU kernel duration; excludes CPU gaps/copies",
                status="corrected ncu/nsys chart; rounded source values", source=api.relative(chart)))
        api.checks.append(dict(check="corrected_chart_shares_reconcile", dataset_id=model, passed=True))
    for row in api.read_csv(v / "figures/gpu_time_breakdown/wallclock_breakdown_data.csv"):
        value = {k: api.number(row[k]) for k in ["wall_ms", "compute_pct", "memory_pct_incl_copies", "copies_pct", "gpu_idle_pct", "nsys_kernel_ms", "chart_kernel_ms", "copies_ms", "idle_ms"]}
        assert math.isclose(value["compute_pct"] + value["memory_pct_incl_copies"] + value["gpu_idle_pct"], 100, abs_tol=1e-8)
        assert math.isclose(value["nsys_kernel_ms"] + value["copies_ms"] + value["idle_ms"], value["wall_ms"], abs_tol=.001)
        extra["profiled_wall_accounting"].append(dict(model_configuration=row["model"], gpu="A40", **value,
            decisions_in_trace=int(row["decisions_in_trace"]), nvtx_window=row["nvtx_window"],
            denominator_kind="profiled trace wall window; not clean latency",
            limitation="copy share is already included in memory_pct_incl_copies; GPU idle is not a measured CPU bottleneck; raw databases absent",
            source=api.relative(v / "figures/gpu_time_breakdown/wallclock_breakdown_data.csv")))
    for path in decision_energy_files(api):
        record = api.read_json(path)
        args = record["arguments"]
        model = "DINO-WM" if record["model"] == "dino" else "TD-MPC2"
        task = "PushT" if model == "DINO-WM" else "cheetah-run" # workload overrides unused default argument
        for case in record["cases"]:
            d = api.dataset("vpal-dec03-" + "energy-" + path.parent.name + "-" + case["case"], "vpal2", model, task, "A40",
                            args["samples"], args["iterations"], args["horizon"], path, elites=args["elites"],
                            status="paired native/optimized energy study; one process, repeated ABBA blocks",
                            boundary="energy-study decision; case=" + case["case"])
            validation = case["intervention"]["validation"]
            assert validation and all(r["exact_action_and_state"] and r["exact_iteration_scores"] for r in validation)
            blocks = case["blocks"]
            for r in blocks:
                assert math.isclose(r["energy_J"] / r["calls"], r["J_per_decision"], rel_tol=1e-10)
                extra["decision_energy_blocks"].append(dict(dataset_id=d["dataset_id"], **r, source=api.relative(path)))
                api.energy.append(dict(dataset_id=d["dataset_id"], target="decision", measurement_kind="whole_decision",
                    block=r["block"], arm=r["arm"], case=r["case"], unit="decision", joules_per_unit=r["J_per_decision"],
                    above_idle_joules=r["above_idle_J_per_decision"], mean_W=r["mean_power_W"],
                    status="NVML cumulative counter; repeated ABBA blocks in one process; sampler cross-check retained",
                    source=api.relative(path)))
            native = [r for r in blocks if r["arm"] == "native"]
            opt = [r for r in blocks if r["arm"] == "optimized"]
            baseline, optimized = mean(r["median_ms"] for r in native), mean(r["median_ms"] for r in opt)
            api.add_latency(d, [r["median_ms"] for r in native], processes=1,
                            calls=sum(r["calls"] for r in native), source=path,
                            statistic="mean native block medians within one ABBA process", status="paired energy-study timing")
            api.interventions.append(dict(dataset_id=d["dataset_id"], intervention="history reuse" if model == "DINO-WM" else "CUDA graph",
                case=case["case"], baseline_ms=baseline, optimized_ms=optimized,
                reduction_pct=100 * (1 - optimized / baseline), processes=1, pairs=len(native) // 2,
                scope="same-process paired ABBA energy study; exact action/state/scores checked; 6 blocks per arm",
                baseline_J=mean(r["J_per_decision"] for r in native), optimized_J=mean(r["J_per_decision"] for r in opt),
                source=api.relative(path)))
        api.checks.append(dict(check="new_nvml_energy_arithmetic_and_intervention_exactness", dataset_id=d["dataset_id"], passed=True))
    for path in sorted((api.OUT / "evidence/tdmpc2-cheetah/energy/isolated-2026-12/reports").glob("*/stage_energy_summary.csv")):
        n, i, h = map(int, path.parent.name.replace("n", "").replace("i", "").replace("h", "").split("-"))
        d = api.dataset("vpal-dec03-cheetah-isolated-" + path.parent.name, "vpal2", "TD-MPC2", "cheetah-run", "A40",
                        n, i, h, path, status="isolated stage bundles; no native-stage energy attribution")
        for row in api.read_csv(path):
            api.energy.append(dict(dataset_id=d["dataset_id"], target=api.TD_NAMES[row["group_id"]],
                measurement_kind="isolated_component", unit="bundle of all stage occurrences per decision",
                joules_per_unit=float(row["mean_bundle_J"]), invocations=int(row["occurrences_per_bundle"]),
                above_idle_joules=api.number(row["above_idle_bundle_J"]), mean_W=api.number(row["mean_power_W"]),
                status="mean isolated replay energy; not additive native attribution", source=api.relative(path)))
    validate_kernel_splits(api, v, extra["kernel_time_split"])
    return extra


def append_report(api, tables):
    """Concise current evidence before the retained detailed historical tables."""
    lines = ["## A40 stage characterization", "",
             "Our A40 characterization combines the DINO-WM and TD-MPC2 kernel-time measurements with the Reach-v3 scaling study and paired energy experiments. "
             "H200 stage shares exist only for the architecture PushT/cheetah-run captures; H200 counters and energy remain unavailable. Original repositories and measurement branches are credited in [References](../../REFERENCES.md).", "",
             "### Compute-side and memory-side GPU time", "",
             "These are measured native kernel time splits by **roofline side**, using scalar-FP32 counters and cold-replay DRAM traffic. "
             "They do not establish that every kernel saturates compute or memory. Zero rows for DINO reward/value/policy heads mean those components are absent from this workload.", "",
             "| Model / configuration | Stage | Compute-side ms | Memory-side ms | Share of GPU kernel time % |", "| --- | --- | --- | --- | --- |"]
    groups = defaultdict(dict)
    for r in tables["kernel_time_split"]:
        groups[(r["model_configuration"], r["stage"])][r["roofline_side"]] = r
    for (model, stage), r in groups.items():
        c, m = r["compute-side"], r["memory-side"]
        lines.append(f"| {model} | {stage} | {c['kernel_ms']:.4f} | {m['kernel_ms']:.4f} | {c['share_kernel_pct'] + m['share_kernel_pct']:.3f} |")
    lines += ["", "[Flat graph data](tables/kernel_time_split.csv). Native GPU kernel time excludes host gaps and copies. "
              "DINO full captures: [stage rooflines](tables/dino_stage_roofline.csv). "
              "Earlier selected-invocation evidence remains separate; it does not limit the coverage of the full-decision captures.", "",
              "### Profiled wall-window accounting", "",
              "| Model / configuration | Trace wall ms | Compute-side % | Memory-side including copies % | Copies % (subset) | GPU idle % |", "| --- | --- | --- | --- | --- | --- |"]
    for r in tables["profiled_wall_accounting"]:
        lines.append(f"| {r['model_configuration']} | {r['wall_ms']:.3f} | {r['compute_pct']:.3f} | {r['memory_pct_incl_copies']:.3f} | {r['copies_pct']:.3f} | {r['gpu_idle_pct']:.3f} |")
    lines += ["", "These windows come from profiler traces and differ from clean and synchronized-stage timing. "
              "Copy percentages are already included in the memory-side column. GPU idle does not identify a CPU bottleneck. "
              "Raw profiler databases were not committed upstream; these values are source-reported with arithmetic checks. "
              "[Data and limitations](tables/profiled_wall_accounting.csv).", "",
              "### Reach-v3 five-configuration sweep", "",
              "| Dataset | Observed clean ms | Stable blocks / 3 | Complete stage calls | Completed counter workers / 5 |", "| --- | --- | --- | --- | --- |"]
    for d in api.datasets:
        identity = d["dataset_id"]
        if not identity.startswith("tyler-a40-dec04-"):
            continue
        lat = next(r for r in api.latency if r["dataset_id"] == identity)
        stable = sum(r["accepted_stable_block"] for r in tables["tyler_sweep_acceptance"] if r["dataset_id"] == identity)
        calls = next(r["stage_calls"] for r in api.stages if r["dataset_id"] == identity)
        completed = sum(r["worker_completed"] for r in tables["tyler_counter_coverage"] if r["dataset_id"] == identity)
        lines.append(f"| {identity} | {lat['latency_ms']:.3f} | {stable} | {calls} | {completed} |")
    lines += ["", "Unconverged blocks remain descriptive. Six measured calls per process do not establish reliable tail latency. "
              "Selected-invocation counters are retained even when workers time out; native time coverage is unknown without the binary trace export. "
              "[Acceptance](tables/tyler_sweep_acceptance.csv) · [Counter coverage](tables/tyler_counter_coverage.csv) · "
              "[Per-kernel metrics](tables/tyler_counter_kernels.csv).", "",
              "### Decision and isolated energy", "",
              "We measure paired native/optimized NVML decision energy for TD-MPC2 N64/I3/H5 and N512/I6/H3, and DINO-WM PushT N64/I3/H5. "
              "The DINO task is established by workload metadata; its unused `task=cheetah-run` argument is overridden. "
              "Repeated blocks share one process. [All block values](tables/decision_energy_blocks.csv), "
              "[energy](tables/energy.csv), and [interventions](tables/interventions.csv) retain both arms and idle-subtracted values separately. "
              "Isolated cheetah stage bundles at N64/I3/H5 and N1024/I6/H3 are included; they must not be summed into native decision energy.", "",
              "Our models and methods: [upstream repositories, citations, and licenses](../../REFERENCES.md).", ""]
    path = api.OUT / "RESULTS_DATA.md"
    report = path.read_text()
    report = report.replace("## Contents\n", "## Contents\n\n- [A40 stage characterization](#a40-stage-characterization)\n", 1)
    report = report.replace("## Coverage\n", "\n".join(lines) + "\n## Coverage\n", 1)
    path.write_text(report)


def validate_kernel_splits(api, source, chart):
    """Independently rebuild all four rounded chart bars from retained kernel records."""
    reconstructed = {}
    def dino_stage(stage):
        if stage in ['goal_encode', 'wm/initial_encode', 'encode_goal', 'encode_observation', 'encode_proprioception']:
            return 'Encoder'
        if stage.startswith(('wm/predict_', 'wm/action_replace_concat_', 'wm/final_concat')) or stage in ['predict_window', 'encode_actions', 'candidate_rollout']:
            return 'Dynamics / predictor'
        return 'Planner overhead'
    for task, folder in [('PushT', 'dino_pusht_n64-i3-h3_job24884572'), ('Reach-v3', 'dino_reach_n64-i3-h3_job24885283')]:
        model = f'DINO-WM · {task} (N64 · I3 · H3)'
        values = defaultdict(float)
        rows = api.read_csv(counter_analysis(api, folder) / 'kernels.csv')
        for r in rows:
            assert r['name_match'] == 'True' and r['side'] in ['compute', 'memory']
            values[(dino_stage(r['stage']), r['side'] + '-side')] += float(r['native_s']) * 1000
        reconstructed[model] = values
    stage_map = {'encode': 'Encoder', 'rollout_dynamics': 'Dynamics / predictor', 'prior_dynamics': 'Dynamics / predictor',
                 'rollout_reward': 'Reward + value heads', 'reward_decode': 'Reward + value heads', 'terminal_q': 'Reward + value heads',
                 'prior_policy': 'Policy prior', 'terminal_policy': 'Policy prior'}
    ridge = 22211182121682.77 / 561717096737.3928
    keys = ['leaf_stage_id', 'ordinal', 'kernel_mangled', 'grid', 'block']
    for task, folder in [('Reach-v2', 'td_reach_a40'), ('Cheetah-run', 'td_cheetah_a40')]:
        model = f'TD-MPC2 · {task} (N512 · I6 · H3)'
        root = source / 'figures/gpu_time_breakdown' / folder
        kernels = {tuple(r[k] for k in keys): r for r in api.read_csv(root / 'counter_kernels.csv')
                   if r['device'] == 'a40' and r['num_samples'] == '512'}
        path = root / 'stage_launch_mapping.csv.gz'; api.inputs.add(path)
        with gzip.open(path, 'rt') as stream:
            mapping = [r for r in csv.DictReader(stream) if r['device'] == 'a40' and r['num_samples'] == '512']
        calls = len({r['call_id'] for r in mapping}); assert calls == 3
        values = defaultdict(float)
        for row in mapping:
            match = kernels[tuple(row[k] for k in keys)]
            assert match['AI'], 'Missing arithmetic intensity cannot be classified as zero'
            side = 'compute-side' if float(match['AI']) >= ridge else 'memory-side'
            values[(stage_map.get(row['leaf_stage_id'], 'Planner overhead'), side)] += int(row['duration_ns']) / calls / 1e6
        reconstructed[model] = values
    for row in chart:
        expected = reconstructed[row['model_configuration']].get((row['stage'], row['roofline_side']), 0)
        assert abs(expected - row['kernel_ms']) <= .000051, (row, expected)
    for model in reconstructed:
        api.checks.append(dict(check='kernel_chart_reconstructed_from_counters_and_native_durations', dataset_id=model, passed=True))
