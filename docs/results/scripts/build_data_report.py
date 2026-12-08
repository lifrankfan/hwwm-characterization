#!/usr/bin/env python3
"""Build tabular Markdown and CSV from retained results; never run GPU workloads.

Run from any directory. Source snapshots are read-only inputs. Missing measurements
stay blank in CSV and NA in Markdown. Latency shares never mix timing domains.
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

OUT = Path(__file__).resolve().parent.parent
TABLES = OUT / "tables"
import recent_results
datasets, stages, latency, counters, energy, interventions, micro, memory = ([] for _ in range(8))
checks = []
inputs = set()
coverage, kernel_evidence = [], []

TD = (OUT / 'evidence/tdmpc2-reachv2')
CYZ = (OUT / 'evidence/tdmpc2-cheetah/studies/2026-11-18-cheetah-run')


def relative(path):
    import os
    return os.path.relpath(path, OUT)


def read_json(path):
    inputs.add(Path(path))
    return json.loads(Path(path).read_text())


def read_csv(path):
    inputs.add(Path(path))
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    inputs.add(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def number(value):
    return None if value in (None, "") else float(value)


def quantile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def dataset(identity, branch, model, task, gpu, n, i, h, source, **kwargs):
    assert identity not in {d["dataset_id"] for d in datasets}
    row = dict(dataset_id=identity, source_branch=branch, model=model, task=task,
               gpu=gpu, candidates=n, iterations=i, horizon=h,
               horizon_semantics="latent transitions" if model == "TD-MPC2" else "see source",
               precision="FP32; TF32 disabled", boundary="CPU observation to CPU action",
               input_source="see retained measurement metadata", status="measured", source=relative(source))
    row.update(kwargs)
    datasets.append(row)
    return row


def add_latency(d, values, p95s=None, processes=None, calls=None, source=None,
                statistic="mean of independent-process medians", status="measured"):
    row = dict(dataset_id=d["dataset_id"], latency_ms=mean(values),
               block_median_min_ms=min(values), block_median_max_ms=max(values),
               p95_ms=mean(p95s) if p95s else None, processes=processes, calls=calls,
               statistic=statistic, status=status, source=relative(source) if source else d["source"])
    latency.append(row)
    return row


def add_stages(d, values, source, timing, processes, calls, classes=None, total=None):
    """values are exclusive per-decision stage means, in milliseconds."""
    total = sum(values.values()) if total is None else total
    for stage, value in values.items():
        bound, evidence = (classes or {}).get(stage, ("unknown", "No supported whole-stage compute/memory classification"))
        stages.append(dict(dataset_id=d["dataset_id"], stage=stage, stage_ms=value,
                           total_ms=total, share_pct=100 * value / total,
                           denominator_kind=timing, stage_processes=processes, stage_calls=calls,
                           bound_class=bound, bound_evidence=evidence, source=relative(source)))
    error = abs(sum(values.values()) - total)
    assert error < max(1e-6, abs(total) * 1e-9), (d["dataset_id"], error)
    checks.append(dict(check="exclusive_stage_total", dataset_id=d["dataset_id"], passed=True))


TD_NAMES = {
    "observation_h2d": "Observation H2D", "encode_observation": "Encode observation",
    "prepare_proposals": "Prepare proposals", "sample_candidates": "Sample candidates",
    "rollout_and_score": "Roll out and score", "estimate_tail": "Estimate tail",
    "update_distribution": "Update distribution", "select_action": "Select action",
    "action_d2h": "Action D2H",
}
TD_ORDER = list(TD_NAMES.values())


def td_classes(gpu, n, i, complete_n1024=False):
    values = {name: ("unknown", "A100 counters unavailable" if gpu == "a100" else
                    "No counter capture at this iteration setting") for name in TD_ORDER}
    for name in ["Observation H2D", "Action D2H"]:
        values[name] = ("not_applicable", "Transfer boundary; compute-versus-DRAM kernel classification not assigned")
    if gpu == "a40" and i == 6:
        for name in TD_ORDER[1:-1]:
            values[name] = ("unknown", "Cold-cache replay below applicable roof; roofline side alone is not saturation evidence")
        if n == 512 or (n == 1024 and complete_n1024):
            values["Estimate tail"] = ("mixed", "Terminal-Q GEMMs approach compute roof; Q elementwise kernels approach streaming bandwidth; replay evidence")
        elif n == 1024 and not complete_n1024:
            for name in ["Estimate tail", "Update distribution", "Select action"]:
                values[name] = ("unknown", "N1024 counter capture did not reach this group")
    return values


def collect_td(study="reach"):
    if study == "reach":
        folder = TD / "2026-10-18-completion"
        candidate_folder = TD / "2026-10-18-candidates"
        energy_folder = TD / "stage-energy/a40-2026-11-17-run5"
        prefix, control_prefix, branch, task = "td-reach", "td-candidate-control", "mjbove2", "Reach-v2"
    else:
        folder = CYZ / "completion"
        candidate_folder = CYZ / "candidate-scaling"
        energy_folder = CYZ / "stage-energy"
        prefix, control_prefix, branch, task = "cyz4-cheetah", "cyz4-candidate-control", "tdmpc2-profiling-cyz4", "cheetah-run"
    validation = read_json(folder / "validation.json")
    assert len(validation) == 142 and all(r["passed"] for r in validation)
    checks.append(dict(check="retained_source_analysis_validation", dataset_id=prefix, passed=True, cases=len(validation)))
    summary = read_csv(folder / "stage_summary.csv")
    clean = read_csv(folder / "latency_blocks.csv")
    candidate_clean = read_csv(candidate_folder / "latency_blocks.csv")
    groups = defaultdict(list)
    for row in summary:
        groups[(row["gpu"], row["config"])].append(row)
    for (gpu, config), rows in sorted(groups.items()):
        n, i, h = map(int, re.match(r"N(\d+)-I(\d+)-H(\d+)", config).groups())
        d = dataset(f"{prefix}-{gpu}-n{n}-i{i}-h{h}", branch, "TD-MPC2", task, gpu.upper(),
                    n, i, h, folder / "stage_summary.csv", elites=64, policy_proposals=24,
                    input_source="64 saved real environment observations; fixed seed-1 checkpoint")
        if n == 512:
            matches = [r for r in clean if r["device"] == gpu and int(r["iterations"]) == i and r["variant"] == "strict_fp32"]
            clean_source = folder / "latency_blocks.csv"
        else:
            matches = [r for r in candidate_clean if r["device"] == gpu and int(r["num_samples"]) == n]
            clean_source = candidate_folder / "latency_blocks.csv"
        assert len(matches) == 3 and all(int(r["calls"]) == 100 for r in matches)
        add_latency(d, [float(r["p50_ms"]) for r in matches], [float(r["p95_ms"]) for r in matches],
                    3, 300, clean_source)
        by_name = {r["display_name"]: float(r["time_ms"]) for r in rows}
        block_source = folder / "stage_blocks.csv" if n == 512 else candidate_folder / "stage_blocks.csv"
        block_values = defaultdict(list)
        for r in read_csv(block_source):
            if r["device"] != gpu:
                continue
            if n == 512 and (int(r["iterations"]) != i or r["variant"] != "strict_fp32"):
                continue
            if n != 512 and int(r["num_samples"]) != n:
                continue
            block_values[TD_NAMES[r["group_id"]]].append(float(r["mean_ms"]))
        assert set(block_values) == set(by_name)
        assert all(len(v) == 3 and math.isclose(mean(v), by_name[k], rel_tol=1e-10, abs_tol=1e-9)
                   for k, v in block_values.items()), d["dataset_id"]
        checks.append(dict(check="stage_means_reaggregated_from_three_source_blocks", dataset_id=d["dataset_id"], passed=True))
        add_stages(d, {k: by_name[k] for k in TD_ORDER}, folder / "stage_summary.csv",
                   "sum of exclusive CUDA-event intervals including H2D/D2H; not clean total", 3, 90, td_classes(gpu, n, i, complete_n1024=(study == "cheetah")))
    # Keep the independently collected candidate-study baseline distinct.
    for gpu in ["a40", "a100"]:
        d = dataset(f"{control_prefix}-{gpu}-n512", branch, "TD-MPC2", task, gpu.upper(),
                    512, 6, 3, candidate_folder / "latency_blocks.csv", elites=64,
                    status="separate candidate-study control; recorded 20-call warmup")
        rows = [r for r in candidate_clean if r["device"] == gpu and int(r["num_samples"]) == 512]
        add_latency(d, [float(r["p50_ms"]) for r in rows], [float(r["p95_ms"]) for r in rows], 3, 300)
        block_rows = read_csv(candidate_folder / "stage_blocks.csv")
        vals = defaultdict(list)
        for r in block_rows:
            if r["device"] == gpu and int(r["num_samples"]) == 512:
                vals[TD_NAMES[r["group_id"]]].append(float(r["mean_ms"]))
        add_stages(d, {k: mean(vals[k]) for k in TD_ORDER}, candidate_folder / "stage_blocks.csv",
                   "sum of exclusive CUDA-event intervals including H2D/D2H; separate candidate study", 3, 90)
    roofs = {r["device"]: r for r in read_csv(folder / "roofs.csv")}
    for r in read_csv(folder / "counter_stage_aggregates.csv"):
        ai = number(r["AI"])
        roof = roofs[r["device"]]
        compute, bw = float(roof["compute_flop_s"]), float(roof["bandwidth_byte_s"])
        rate = number(r["replay_rate_flop_s"])
        applicable = min(compute, ai * bw) if ai is not None else None
        counters.append(dict(dataset_id=f"{prefix}-{r['device']}-n{r['num_samples']}-i6-h3",
                             stage=TD_NAMES[r["group_id"]], scope="occurrence-weighted representative cold-cache replay",
                             AI_flop_per_byte=ai, replay_TFLOPs=rate / 1e12 if rate is not None else None,
                             DRAM_GBps=number(r["dram_rate_byte_s"]) / 1e9 if r["dram_rate_byte_s"] else None,
                             kernel_time_coverage_pct=100 * float(r["kernel_time_coverage"]),
                             compute_reference_TFLOPs=compute / 1e12, bandwidth_reference_GBps=bw / 1e9,
                             roofline_side=("compute-side" if ai >= compute / bw else "memory-side") if ai is not None else None,
                             applicable_roof_pct=100 * rate / applicable if applicable else None,
                             bound_class=td_classes(r["device"], int(r["num_samples"]), 6, complete_n1024=(study == "cheetah"))[TD_NAMES[r["group_id"]]][0],
                             source=relative(folder / "counter_stage_aggregates.csv")))
    for r in read_csv(folder / "energy.csv"):
        energy.append(dict(dataset_id=f"{prefix}-{r['device']}-n512-i6-h3", target="decision",
                           measurement_kind="whole_decision", block=int(r["block_id"]),
                           joules_per_unit=float(r["energy_per_call_J"]), above_idle_joules=float(r["above_idle_per_call_J"]),
                           unit="decision", duration_s=float(r["duration_s"]), invocations=int(r["call_count"]),
                           status=r["quality_flag"], source=relative(folder / "energy.csv")))
    for r in read_csv(folder / "capacity.csv"):
        memory.append(dict(dataset_id=f"{prefix}-{r['device']}-n{r['num_samples']}-i6-h3",
                           peak_allocated_bytes=int(r["max_leaf_peak_bytes"]),
                           resident_allocated_bytes=int(r["resident_allocated_bytes"]),
                           unique_parameter_buffer_bytes=int(r["unique_parameter_buffer_bytes"]),
                           peak_reserved_bytes=int(r["reserved_bytes"]),
                           scope=r["limitation"], source=relative(folder / "capacity.csv")))
    f = energy_folder / "stage_energy_summary.csv"
    for r in read_csv(f):
        energy.append(dict(dataset_id=f"{prefix}-a40-n512-i6-h3", target=TD_NAMES[r["group_id"]],
                           measurement_kind="isolated_stage_bundle", block="mean of 3 consecutive blocks",
                           joules_per_unit=float(r["mean_bundle_J"]), above_idle_joules=float(r["above_idle_bundle_J"]),
                           unit="bundle", invocations=int(r["occurrences_per_bundle"]),
                           joules_per_invocation=float(r["mean_invocation_J"]),
                           mean_W=float(r["mean_power_W"]), status="three consecutive blocks per stage; source-reported; not additive native energy", source=relative(f)))
    for gpu in ["a40", "a100"]:
        base = next(r for r in latency if r["dataset_id"] == f"{prefix}-{gpu}-n512-i6-h3")
        opt = [r for r in clean if r["device"] == gpu and r["variant"] == "inference_mode"]
        value = mean(float(r["p50_ms"]) for r in opt)
        interventions.append(dict(dataset_id=base["dataset_id"], intervention="torch.inference_mode",
                                  baseline_ms=base["latency_ms"], optimized_ms=value,
                                  reduction_pct=100 * (1 - value / base["latency_ms"]), processes=3,
                                  scope="separate 100-call blocks; exact 64-step replay equivalence; task quality deferred",
                                  source=relative(folder / "latency_blocks.csv")))


TYLER_RUNS = [
    ("tyler-a100-nov16", "A100", (OUT / 'evidence/dino-wm-reachv3/2026-11-a100/run-24035479')),
    ("tyler-a40-nov17", "A40", (OUT / 'evidence/dino-wm-reachv3/2026-11-a40/run-24054897')),
    ("tyler-a40-dec01", "A40", (OUT / 'evidence/dino-wm-reachv3/2026-12-characterization/captures/dino_wm/reach_v3/a40/run-24795404')),
]


def integrate_power(path, start_ns, end_ns):
    """UTC timestamps as in source reporters; clipped linear trapezoids, <=0.5 s gaps."""
    inputs.add(path)
    samples = []
    for line in csv.reader(path.read_text().splitlines()):
        try:
            t = datetime.strptime(line[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
            samples.append((t, float(line[1])))
        except (ValueError, IndexError):
            continue
    assert all(a[0] < b[0] for a, b in zip(samples, samples[1:])), path
    left, right = start_ns / 1e9, end_ns / 1e9
    joules = covered = gap = 0.0
    for (t0, p0), (t1, p1) in zip(samples, samples[1:]):
        lo, hi = max(left, t0), min(right, t1)
        if hi <= lo:
            continue
        gap = max(gap, t1 - t0)
        if t1 - t0 > 0.5:
            continue
        plo = p0 + (p1 - p0) * (lo - t0) / (t1 - t0)
        phi = p0 + (p1 - p0) * (hi - t0) / (t1 - t0)
        joules += (hi - lo) * (plo + phi) / 2
        covered += hi - lo
    return dict(total_joules=joules if covered else None, coverage_fraction=covered / (right - left),
                duration_s=right - left, mean_W=joules / covered if covered else None, max_gap_s=gap)


def collect_tyler():
    old = (OUT / 'evidence/dino-wm-reachv3/2026-10/tables')
    rows = read_csv(old / "summary.csv")
    for n in [150, 300, 450]:
        matches = [r for r in rows if int(r["samples"]) == n and r["block"] in ["clean-0", "clean-1", "clean-2", "scaling"]]
        d = dataset(f"tyler-a100-oct-n{n}", "tyler", "DINO-WM", "Reach-v3", "A100", n, 10, 5,
                    old / "summary.csv", horizon_semantics="additional future controls; 50 predictor calls", elites=30,
                    boundary="CPU observations to normalized CPU [5,4] sequence", input_source="real Reach replay fixture")
        add_latency(d, [float(r["median_seconds"]) * 1000 for r in matches],
                    [float(r["p95_seconds"]) * 1000 for r in matches], len(matches), len(matches) * 10)
        for r in matches:
            energy.append(dict(dataset_id=d["dataset_id"], target="decision", measurement_kind="whole_decision",
                               block=r["block"], joules_per_unit=float(r["median_joules"]),
                               above_idle_joules=float(r["median_above_idle_joules"]), unit="decision",
                               status="source-reported median per-call energy", source=relative(old / "summary.csv")))
        if n == 300:
            vals = {r["group_id"]: float(r["mean_seconds"]) * 1000 for r in read_csv(old / "stage_summary.csv")}
            add_stages(d, vals, old / "stage_summary.csv", "exclusive synchronized wall total including unattributed host/instrumentation", 1, 10)
    for prefix, gpu, run in TYLER_RUNS:
        manifest = read_json(run / "prepared/manifest.json")
        complete = read_json(run / "completion.json")
        all_calls = []
        for path in sorted(run.glob("*/calls.jsonl")):
            all_calls.extend((path, r) for r in jsonl(path))
        grouped = defaultdict(list)
        for path, r in all_calls:
            if r["kind"] == "measured":
                grouped[r["config"]].append((path, r))
        local = {}
        for config, records in grouped.items():
            settings = records[0][1]["settings"]
            d = dataset(f"{prefix}-{config}", "tyler", "DINO-WM", "Reach-v3", gpu,
                        settings["samples"], settings["iterations"], settings["horizon"], run / "prepared/manifest.json",
                        horizon_semantics=manifest["horizon_semantics"], elites=settings["elites"],
                        boundary="CPU observations to first physical CPU action", input_source="fixed real Reach fixture; restored RNG")
            local[config] = d
            blocks = defaultdict(list)
            paths = {}
            for path, r in records:
                blocks[r["block"]].append(r)
                paths[r["block"]] = path
            valid = True
            for block, calls in blocks.items():
                drift = [r for r in jsonl(paths[block].parent / "drift.jsonl") if r["config"] == config]
                passed = (len(calls) == 10 and all(r.get("warmup_converged") for r in calls)
                          and bool(drift) and all(r["passed"] and r["replay_plan_identical"] for r in drift)
                          and complete.get("source_consistent", False))
                valid = valid and passed
                checks.append(dict(check="clean_block_acceptance", dataset_id=d["dataset_id"], block=block, passed=bool(passed)))
            add_latency(d, [median([r["seconds"] for r in rs]) * 1000 for rs in blocks.values()],
                        [quantile([r["seconds"] for r in rs], .95) * 1000 for rs in blocks.values()],
                        len(blocks), sum(map(len, blocks.values())),
                        source=run, status="warmup/drift/replay/source checks passed" if valid else "descriptive_only: failed acceptance checks")
        raw = jsonl(run / "diagnostics/stages.jsonl")
        groups = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        roots = {}
        for r in raw:
            name = r.get("config", "comparison")
            groups[name][r["decision"]][r["group_id"]] += r["exclusive_seconds"] * 1000
            if r["parent"] is None:
                roots[(name, r["decision"])] = r["inclusive_seconds"] * 1000
        parity = jsonl(run / "diagnostics/equivalence.jsonl")
        assert parity and all(r["status"] == "passed" for r in parity), run
        for name, decisions in groups.items():
            for decision, vals in decisions.items():
                assert abs(sum(vals.values()) - roots[(name, decision)]) < 1e-5
            stage_names = list(next(iter(decisions.values())))
            values = {k: mean(v[k] for v in decisions.values()) for k in stage_names}
            add_stages(local[name], values, run / "diagnostics/stages.jsonl",
                       "exclusive synchronized wall total including unattributed host/instrumentation", 1, len(decisions),
                       total=mean(roots[(name, decision)] for decision in decisions))
        pairs = defaultdict(dict)
        for path, r in all_calls:
            if r["kind"] == "paired":
                pairs[(r["block"], r["pair"])][r["cached"]] = r
        if pairs:
            bp = defaultdict(lambda: {False: [], True: []})
            for (block, pair), records in pairs.items():
                assert set(records) == {False, True}
                assert records[False]["plan_sha256"] == records[True]["plan_sha256"]
                for cached, r in records.items():
                    bp[block][cached].append(r["seconds"] * 1000)
            baseline = mean(median(v[False]) for v in bp.values())
            optimized = mean(median(v[True]) for v in bp.values())
            interventions.append(dict(dataset_id=local["comparison"]["dataset_id"], intervention="within-decision visual/proprio history reuse",
                                      baseline_ms=baseline, optimized_ms=optimized, reduction_pct=100 * (1 - optimized / baseline),
                                      processes=len(bp), pairs=len(pairs), scope="alternating paired calls; identical full-plan hashes; separate from clean baseline",
                                      source=relative(run)))
        for path in sorted(run.glob("*/memory.jsonl")):
            for r in jsonl(path):
                memory.append(dict(dataset_id=local[r["config"]]["dataset_id"], **r, source=relative(path)))
        for phase in sorted(run.glob("native-*")):
            if not (phase / "power.csv").exists():
                continue
            for r in jsonl(phase / "calls.jsonl"):
                if r["kind"] != "energy_pass":
                    continue
                val = integrate_power(phase / "power.csv", r["start_unix_ns"], r["end_unix_ns"])
                energy.append(dict(dataset_id=local["native"]["dataset_id"], target="decision", measurement_kind="whole_decision",
                                   block=r["block"], unit="decision", joules_per_unit=val.pop("total_joules"), **val,
                                   status="separate single-call power pass per process; no settled idle baseline",
                                   source=relative(phase / "power.csv")))
        for r in jsonl(run / "energy/energy-windows.jsonl"):
            val = integrate_power(run / "energy/power.csv", r["start_unix_ns"], r["end_unix_ns"])
            assert val["coverage_fraction"] >= .99, (run, r, val)
            energy.append(dict(dataset_id=local["comparison"]["dataset_id"], target=r["target"],
                               measurement_kind=r["measurement_kind"], block=r["block"],
                               unit="decision" if r["target"] == "decision" else "selected isolated invocation",
                               joules_per_unit=val.pop("total_joules") / r["invocations"], invocations=r["invocations"], **val,
                               status=">=99% telemetry coverage; 3 consecutive windows per target; no settled idle baseline; nested components overlap",
                               source=relative(run / "energy/energy-windows.jsonl")))


def component_measurement_files():
    roots = ["dino-wm-pusht/captures", "dino-wm-pusht/component-profiles",
             "tdmpc2-cheetah/component-profiles", "cross-model-comparisons/legacy"]
    # Platform-study captures are planner measurements read by collect_architecture().
    return sorted(path for name in roots for path in (OUT / "evidence" / name).rglob("*.json")
                  if "platform-study-2026-11" not in path.parts)


def collect_vpal():
    component_datasets = {}
    for model, task, key, folder, h in [
        ("DINO-WM", "PushT", "dino", 'evidence/dino-wm-pusht/component-profiles/model_profile/22681545/dino_wm_profile.json', 5),
        ("TD-MPC2", "cheetah-run", "td", 'evidence/tdmpc2-cheetah/component-profiles/model_profile/22681492/tdmpc2_wm_profile.json', 3),
    ]:
        profile = OUT / folder
        data = read_json(profile)
        assert data["gpu"] == "NVIDIA A40"
        d = dataset(f"vpal-a40-{key}-component", "vpal2", model, task, "A40", None, None, h, profile,
                    precision="FP32 storage; TF32 policy not recorded in profile JSON",
                    boundary="isolated batch-1 encoding plus latent rollout; no CEM planner",
                    measurement_kind="composite_component", batch_size=1,
                    horizon_semantics="component rollout steps; not planner horizon",
                    status="component-only; no full-decision denominator")
        component_datasets[model] = d["dataset_id"]
        memory.append(dict(dataset_id=d["dataset_id"], peak_allocated_bytes=data["peak_cuda_memory_bytes"],
                           scope="isolated component profile", source=relative(profile)))
    path = (OUT / 'evidence/dino-wm-pusht/reports/a100/2026-10-17/results_table.json')
    data = read_json(path)
    for r in data["configurations"]:
        if r.get("status") != "ok":
            continue
        d = dataset(f"vpal-pusht-a100-n{r['samples']}-i{r['iterations']}", "vpal2", "DINO-WM", "PushT", "A100",
                    r["samples"], r["iterations"], 5, path, elites=30,
                    horizon_semantics="planner horizon 5; input history 1, model history 3",
                    precision="released FP32/default model path; not asserted strict FP32",
                    boundary="simulator-shaped CPU current/goal observations to selected five-action chunk",
                    input_source="deterministic simulator-shaped arrays; no closed-loop simulation")
        add_latency(d, [r["median_s"] * 1000], [r["p95_s"] * 1000], 1, r["n"], statistic="median of 30 calls in one process")
        energy.append(dict(dataset_id=d["dataset_id"], target="decision", measurement_kind="whole_decision",
                           block="source summary", unit="decision", joules_per_unit=r["energy_j"],
                           above_idle_joules=r["dynamic_energy_j"], mean_W=r["mean_power_w"],
                           status="source-reported summary of integrated per-call GPU power", source=relative(path)))
        memory.append(dict(dataset_id=d["dataset_id"], peak_allocated_bytes=r["gpu_alloc_gib"] * 2**30,
                           peak_reserved_bytes=r["gpu_reserved_gib"] * 2**30, source=relative(path)))
    # Preserve all component and parameter sweeps, including historical duplicates.
    for path in component_measurement_files():
        if "/sweep_" in str(path) or path.name == "accounting.json":
            continue
        data = read_json(path)
        def walk(value, trail):
            if isinstance(value, dict):
                if "mean_ms" in value or "median_ms" in value:
                    model = data.get("model", "see source")
                    if model == "see source" and trail:
                        model = "DINO-WM PushT" if "dino" in trail[0] else "TD-MPC2 Cheetah Run 5M"
                    family = "DINO-WM" if "DINO" in model else "TD-MPC2"
                    micro.append(dict(source=relative(path), model=model,
                                      gpu=data.get("gpu", "see source"), measurement="/".join(trail),
                                      dataset_id=component_datasets[family] if data.get("gpu") == "NVIDIA A40" else None,
                                      allow_tf32=data.get("allow_tf32"),
                                      duplicate_summary=path.name == "initial_a40_profile.json" or "legacy/" in relative(path),
                                      **{k:v for k,v in value.items() if not isinstance(v,(dict,list))}))
                else:
                    for k, v in value.items(): walk(v, trail + [k])
            elif isinstance(value, list):
                for k, v in enumerate(value): walk(v, trail + [str(k)])
        walk(data, [])


ARCH_TD = OUT / 'evidence/tdmpc2-cheetah/captures/platform-study-2026-11'
ARCH_DN = OUT / 'evidence/dino-wm-pusht/captures/platform-study-2026-11'
ARCH_INDEX = OUT / 'evidence/cross-model-comparisons/platform-study/run-index'
ARCH_STAGE_NAMES = {
    "td": {"encode": "Encode observation", "pi": "Policy prior (pi)", "next": "Latent dynamics (next)",
           "reward": "Reward head", "Q": "Terminal Q ensemble", "trajectory_scoring": "Trajectory scoring (exclusive)"},
    "dino": {"preprocess": "Preprocess", "encode_obs": "Encode observation", "encode_act": "Encode actions",
             "predict": "Predictor", "rollout": "Rollout (exclusive)", "goal_scoring": "Goal scoring (exclusive)"},
}
ARCH_REMAINDER = "Uninstrumented planner work"


def arch_blocks(folder, case="first_step"):
    return [read_json(p) for p in sorted(Path(folder).glob(f"{case}-[0-9].json"))]


def arch_summary(folder, case="first_step"):
    rows = [r for r in read_csv(Path(folder) / "summary.csv") if r["case"] == case]
    assert len(rows) == 1, folder
    return rows[0]


def arch_dataset(identity, key, gpu, folder, status, report_value=None, report_p95=None):
    """One raw architecture study directory -> dataset, latency, memory, and stage rows."""
    model, task = ("TD-MPC2", "cheetah-run") if key == "td" else ("DINO-WM", "PushT")
    blocks = arch_blocks(folder)
    summary = arch_summary(folder)
    p = blocks[0]["parameters"]
    assert all(b["gpu"].endswith(gpu) and b["parameters"] == p and b["strict_fp32"] for b in blocks), folder
    converged = summary["all_warmups_converged"] == "True"
    full_status = status if converged else status + "; warmup gate failed in at least one block (descriptive only)"
    d = dataset(identity, "architecture-lifan3", model, task, gpu, p["samples"], p["iterations"], p["horizon"],
                Path(folder) / "summary.csv", elites=p["elites"], status=full_status,
                horizon_semantics="total supplied action chunks; history 3" if key == "dino" else "latent transitions",
                input_source="PushT validation episode 0 / goal frame 40" if key == "dino" else "cheetah-run reset observation, seed 1",
                boundary=blocks[0]["boundary"])
    medians = [b["clean"]["median_ms"] for b in blocks]
    value = float(summary["mean_block_median_ms"])
    assert math.isclose(mean(medians), value, rel_tol=1e-9), folder
    if report_value is not None:
        assert abs(round(value, 2) - report_value) <= 0.011, (identity, value, report_value)
        checks.append(dict(check="raw_matches_archived_report_latency", dataset_id=identity, passed=True))
    if report_p95 is not None:
        assert abs(round(float(summary["mean_block_p95_ms"]), 2) - report_p95) <= 0.011, (identity, report_p95)
    add_latency(d, medians, [b["clean"]["p95_ms"] for b in blocks], len(blocks),
                sum(len(b["clean"]["samples_ms"]) for b in blocks), Path(folder) / "summary.csv",
                status="all warmups converged" if converged else "descriptive; warmup gate failed")
    memory.append(dict(dataset_id=identity,
                       peak_allocated_bytes=max(b["memory"]["peak_allocated_bytes"] for b in blocks),
                       resident_allocated_bytes=blocks[0]["memory"]["baseline_allocated_bytes"],
                       peak_reserved_bytes=max(b["memory"]["peak_reserved_bytes"] for b in blocks),
                       scope="max over independent processes; separate allocator pass", source=relative(Path(folder) / "summary.csv")))
    attributed = [b for b in blocks if b.get("attribution")]
    if attributed:
        a = attributed[0]["attribution"]
        decisions = len(a["samples_ms"])
        totals = defaultdict(float)
        for r in a["records"]:
            totals[ARCH_STAGE_NAMES[key][r["stage"]]] += r["exclusive_stream_ms"] / decisions
        wall = mean(a["samples_ms"])
        assert sum(totals.values()) <= wall, identity
        totals[ARCH_REMAINDER] = wall - sum(totals.values())
        source = Path(folder) / f"first_step-{blocks.index(attributed[0])}.json"
        add_stages(d, dict(totals), source,
                   "mean attributed decision wall; exclusive CUDA-stream stage ranges plus uninstrumented remainder; "
                   f"instrumented pass adds {100 * a['relative_overhead']:.1f}% overhead; not clean latency",
                   1, decisions, total=wall)
    return d


def collect_architecture():
    report = (OUT / 'evidence/cross-model-comparisons/platform-study/gpu-study-results.md')
    inputs.add(report)
    accepted = "raw platform-study capture; three independent processes"
    for key, gpu, folder, value, p95, peak in [
        ("dino", "A40", ARCH_DN / "study-dino-xGYFkRqf", 3071.08, 3081.19, 4065.16),
        ("dino", "H200", ARCH_DN / "study-dino-RWfRJjq8", 840.03, 841.21, 4088.16),
        ("td", "A40", ARCH_TD / "study-tdmpc2-aPWzYZgY", 17.56, 17.80, 41.73),
        ("td", "H200", ARCH_TD / "study-tdmpc2-MJl1bzxg", 9.73, 10.75, 65.61),
    ]:
        identity = f"arch-{key}-{gpu.lower()}-baseline"
        arch_dataset(identity, key, gpu, folder, accepted + "; unpaired native baseline", value, p95)
        assert abs(memory[-1]["peak_allocated_bytes"] / 2**20 - peak) < 0.01, identity
    # H200 DINO scaling grid (one collection, seven configurations).
    for n, i, h, value, peak, config in [(16,3,5,224.56,1177.80,"samples-16"),(64,3,5,849.63,4088.16,"baseline"),
                                         (256,3,5,3296.78,15729.48,"samples-256"),(64,3,3,396.22,3952.83,"horizon-3"),
                                         (64,3,7,1305.64,4165.49,"horizon-7"),(64,1,5,285.52,3972.16,"iterations-1"),
                                         (64,6,5,1697.15,4088.16,"iterations-6")]:
        identity = f"arch-dino-h200-grid-n{n}-i{i}-h{h}"
        arch_dataset(identity, "dino", "H200", ARCH_DN / "study-dino-kU4hlLxt" / config,
                     "raw separate scaling collection", value)
        assert abs(memory[-1]["peak_allocated_bytes"] / 2**20 - peak) < 0.01, identity
    # Three H200 TD-MPC2 eager grids. The report table used the 100-call extension.
    td_grid = {"baseline": (64,3,5), "samples-256": (256,3,5), "samples-1024": (1024,3,5), "horizon-3": (64,3,3),
               "horizon-7": (64,3,7), "iterations-1": (64,1,5), "iterations-6": (64,6,5)}
    reported = {(64,3,5): 11.27, (256,3,5): 12.04, (1024,3,5): 11.37, (64,3,3): 8.45, (64,3,7): 13.71, (64,6,5): 20.02}
    for prefix, folder, status in [
        ("grid", "study-tdmpc2-zG2rlnxp", "100-call extended grid; warmup-accepted; measured-window stationarity not established"),
        ("orig30", "study-tdmpc2-0EsB7MhJ", "original 30-call grid; warmup-accepted; superseded by 100-call extension"),
        ("diag300", "study-tdmpc2-zqPp5mIo", "final 300-call diagnostic; 20/21 blocks passed warmup; see measured-stability.json"),
    ]:
        for config, (n, i, h) in td_grid.items():
            arch_dataset(f"arch-td-h200-{prefix}-n{n}-i{i}-h{h}", "td", "H200", ARCH_TD / folder / config, status,
                         reported.get((n, i, h)) if prefix == "grid" else None)
    for key, n, i, h, folder, value in [
        ("td", 1024, 3, 5, ARCH_TD / "study-tdmpc2-mWw8oczH", 17.34),
        ("td", 64, 6, 5, ARCH_TD / "study-tdmpc2-eFE77ooh", 31.27),
        ("dino", 16, 3, 5, ARCH_DN / "study-dino-faV5e9Wg", 786.93),
        ("dino", 64, 6, 5, ARCH_DN / "study-dino-r9pK7Hnx", 6107.67),
    ]:
        arch_dataset(f"arch-{key}-a40-grid-n{n}-i{i}-h{h}", key, "A40", folder, "raw matched-platform scaling anchor", value)
    # Paired interventions: native and optimized arms alternate inside each process.
    for model, gpu, intervention, report_values in [
        ("tdmpc2", "a40", "CUDA graph replay", {"N64, I3": (17.62, 3.51), "N1024, I3": (18.06, 9.66), "N64, I6": (31.25, 6.34)}),
        ("tdmpc2", "h200", "CUDA graph replay", {"N64, I3": (10.61, 3.10)}),
        ("dino", "a40", "within-decision history reuse", {"N64, I3": (3091.21, 2765.42)}),
        ("dino", "h200", "within-decision history reuse", {"N64, I3": (847.56, 739.27)}),
    ]:
        source = ARCH_INDEX / "research-summary" / f"{model}-{gpu}-paired.csv"
        groups = defaultdict(list)
        for r in read_csv(source):
            groups[r["configuration"]].append(r)
        assert set(groups) == set(report_values), source
        key = "td" if model == "tdmpc2" else "dino"
        for config, rows in groups.items():
            base, opt = mean(float(r["native_ms"]) for r in rows), mean(float(r["optimized_ms"]) for r in rows)
            assert abs(round(base, 2) - report_values[config][0]) <= 0.011 and abs(round(opt, 2) - report_values[config][1]) <= 0.011, (source, config)
            n, i = map(int, re.match(r"N(\d+), I(\d+)", config).groups())
            identity = f"arch-{key}-{gpu}-baseline" if (n, i) == (64, 3) else f"arch-{key}-{gpu}-grid-n{n}-i{i}-h5"
            interventions.append(dict(dataset_id=identity, intervention=intervention, baseline_ms=base, optimized_ms=opt,
                                      reduction_pct=100 * (1 - opt / base), processes=len(rows),
                                      scope="paired native/optimized arms in each process; exact action/score checks; distinct from unpaired clean baseline",
                                      source=relative(source)))
    # Counter fixture has its own identity; do not attach replay time to clean latency.
    dataset("arch-td-a40-n1024-counter", "architecture-lifan3", "TD-MPC2", "cheetah-run", "A40", 1024, 3, 5,
            ARCH_TD / "counter-tdmpc2-next-3oiapLdi" / "summary.json",
            elites=8, status="first candidate dynamics invocation; no clean latency linked")
    for identity, stage, folder, bound in [
        ("arch-td-a40-baseline", "Candidate dynamics, N64", ARCH_TD / "counter-tdmpc2-next-VHVl81wH", "unknown"),
        ("arch-td-a40-n1024-counter", "Candidate dynamics, N1024", ARCH_TD / "counter-tdmpc2-next-3oiapLdi", "unknown"),
        ("arch-dino-a40-baseline", "Predictor, one early window", ARCH_DN / "counter-dino-predict-ZWqjBHFu", "mixed"),
    ]:
        s = read_json(folder / "summary.json")
        compute = s["calibration"]["strict_fp32_gemm"]["median_rate_per_second"] / 1e12
        bandwidth = s["calibration"]["streaming_copy"]["median_rate_per_second"] / 1e9
        counters.append(dict(dataset_id=identity, stage=stage, scope="one selected invocation; Nsight Compute replay",
                             AI_flop_per_byte=s["flop_per_dram_byte"], replay_TFLOPs=s["scalar_tflops"], DRAM_GBps=s["dram_gbs"],
                             compute_reference_TFLOPs=compute, bandwidth_reference_GBps=bandwidth,
                             replay_ms=s["replay_summed_kernel_ms"], kernel_time_coverage_pct=100, bound_class=bound,
                             roofline_side=None, applicable_roof_pct=None,
                             limitation="Logical streaming-copy reference is not a validated universal DRAM ceiling; coverage is selected invocation only",
                             source=relative(folder / "summary.json")))


def write_csv(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (TABLES / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def gpu_name(value):
    return next((gpu for gpu in ["H200", "A100", "A40"] if gpu in str(value).upper()), "unknown")


def add_analysis_fields():
    """Flatten stable identity fields into every table so CSVs need no manual join."""
    dmap = {d["dataset_id"]: d for d in datasets}
    for d in datasets:
        d["analysis_scope"] = "primary" if d["gpu"] in ["A40", "H200"] else "reference"
    for rows in [stages, latency, counters, energy, interventions, memory]:
        for r in rows:
            d = dmap[r["dataset_id"]]
            for key in ["analysis_scope", "source_branch", "model", "task", "gpu", "candidates", "iterations", "horizon", "horizon_semantics", "precision", "boundary"]:
                r[key] = d[key]
    for r in micro:
        r["gpu"] = gpu_name(r["gpu"])
        r["analysis_scope"] = "primary" if r["gpu"] in ["A40", "H200"] else "reference"
        r["source_branch"] = "vpal2"
        r["task"] = "PushT" if "DINO" in r["model"] else "cheetah-run"
    groups = [
        ("mjbove2", "TD-MPC2", "Reach-v2"),
        ("tdmpc2-profiling-cyz4", "TD-MPC2", "cheetah-run"),
        ("architecture-lifan3", "TD-MPC2", "cheetah-run"),
        ("architecture-lifan3", "DINO-WM", "PushT"),
        ("tyler", "DINO-WM", "Reach-v3"),
        ("vpal2", "DINO-WM", "PushT"),
        ("vpal2", "DINO-WM", "Reach-v3"),
        ("vpal2", "TD-MPC2", "cheetah-run"),
    ]
    def matching(rows, branch, task, gpu):
        return [r for r in rows if r["source_branch"] == branch and r["task"] == task and r["gpu"] == gpu]
    for branch, model, task in groups:
        for gpu in ["A40", "H200", "A100"]:
            clean = matching(latency, branch, task, gpu)
            ss = matching(stages, branch, task, gpu)
            cc = matching(counters, branch, task, gpu)
            ee = matching(energy, branch, task, gpu)
            mm = matching(micro, branch, task, gpu)
            reported = False  # architecture raw captures are now retained
            if reported:
                status = "report_derived_raw_unavailable"
            elif clean:
                status = "planner_measurements"
            elif mm:
                status = "component_only"
            elif branch == "mjbove2" and gpu == "H200":
                status = "pending_no_measurements"
            elif cc or ee:
                status = "counter_or_energy_measurements"
            else:
                status = "not_found_in_snapshot"
            coverage.append(dict(source_branch=branch, model=model, task=task, gpu=gpu,
                                 analysis_scope="reference" if gpu == "A100" else "primary",
                                 status=status, latency_configurations=len(clean),
                                 stage_rows_with_shares=sum(r["share_pct"] is not None for r in ss),
                                 measured_counter_rows=sum(r.get("AI_flop_per_byte") is not None for r in cc),
                                 energy_rows=len(ee), component_rows=len(mm),
                                 note="Report values only; raw stage maps inaccessible" if reported else
                                      "Component timings do not establish planner stage shares" if mm and not clean else
                                      "Absence means no matching measurements in the inspected files, not zero cost" if not clean else
                                      "Availability varies by configuration; see exact rows and sources"))


def collect_kernel_evidence():
    for prefix, folder in [("td-reach", TD / "2026-10-18-completion"), ("cyz4-cheetah", CYZ / "completion")]:
        rows = read_csv(folder / "counter_kernels.csv")
        roof = next(r for r in read_csv(folder / "roofs.csv") if r["device"] == "a40")
        for n in [256, 512, 1024]:
            target = [r for r in rows if r["device"] == "a40" and int(r["num_samples"]) == n and r["leaf_stage_id"] == "terminal_q"]
            if not target:
                continue
            for metric, label, divisor, reference in [
                ("rate_flop_s", "highest scalar FP32 rate in terminal Q", 1e12, float(roof["compute_flop_s"])),
                ("bandwidth_byte_s", "highest DRAM rate in terminal Q", 1e9, float(roof["bandwidth_byte_s"])),
            ]:
                r = max(target, key=lambda x: float(x[metric]))
                ratio = float(r[metric]) / reference
                # Conservative selected-kernel evidence; not a whole-stage label.
                bound = "unknown"
                if metric == "rate_flop_s" and ratio >= .79:
                    bound = "compute-bound evidence"
                if metric == "bandwidth_byte_s" and ratio >= .90:
                    bound = "memory-bound evidence"
                kernel_evidence.append(dict(dataset_id=f"{prefix}-a40-n{n}-i6-h3", stage="Estimate tail",
                                            metric=label, value=float(r[metric])/divisor,
                                            unit="TFLOP/s" if divisor == 1e12 else "GB/s",
                                            calibration=reference/divisor, reference_pct=ratio*100,
                                            classification=bound, kernel_name=r["kernel_name"],
                                            AI_flop_per_byte=float(r["AI"]),
                                            interpretation_rule="Descriptive evidence screen: >=79% compute reference or >=90% streaming reference; not a whole-stage bound",
                                            scope="selected kernel cold replay; descriptive comparison with calibrated reference",
                                            source=relative(folder / "counter_kernels.csv")))


def cell(value):
    if value is None or value == "":
        return "NA"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(value)
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(rows, columns):
    return "\n".join(["| " + " | ".join(label for _, label in columns) + " |",
                       "| " + " | ".join("---" for _ in columns) + " |"] +
                     ["| " + " | ".join(cell(r.get(key)) for key, _ in columns) + " |" for r in rows])


def link(path, label="source"):
    return f"[{label}]({path})"


def build_markdown():
    from report_layout import build_reports
    overview = []
    for r in latency:
        matching = [e for e in energy if e["dataset_id"] == r["dataset_id"] and e["target"] == "decision"
                    and e.get("arm", "native") == "native" and e.get("joules_per_unit") is not None]
        overview.append(dict(r, native_energy_J=mean(e["joules_per_unit"] for e in matching) if matching else None,
                             energy_estimates=len(matching), energy_statistic="mean of retained per-unit estimates; see energy.csv" if matching else None))
    graph = []
    clean = {r["dataset_id"]: r["latency_ms"] for r in latency}
    for r in stages:
        if r["analysis_scope"] == "primary":
            graph.append(dict(r, clean_latency_ms=clean.get(r["dataset_id"]),
                              graph_eligible="true" if r["share_pct"] is not None else "false",
                              graph_exclusion_reason=None if r["share_pct"] is not None else "No compatible total for a stage share"))
    write_csv("overview.csv", overview)
    write_csv("graph_stages.csv", graph)
    build_reports(OUT, dict(datasets=datasets, stages=stages, latency=latency, counters=counters,
                            energy=energy, interventions=interventions, micro=micro, memory=memory,
                            overview=overview, coverage=coverage, kernel_evidence=kernel_evidence),
                  table, cell)


def main():
    collect_td()
    collect_td("cheetah")
    collect_tyler()
    collect_vpal()
    collect_architecture()
    collect_kernel_evidence()
    recent = recent_results.collect(__import__(__name__))
    add_analysis_fields()
    for name, rows in recent.items():
        write_csv(name + ".csv", rows)
    for filename, rows in [("datasets.csv",datasets),("stages.csv",stages),("latency.csv",latency),
                           ("hardware_counters.csv",counters),("energy.csv",energy),
                           ("interventions.csv",interventions),("microbenchmarks.csv",micro),("memory.csv",memory),
                           ("coverage.csv",coverage),("kernel_evidence.csv",kernel_evidence)]:
        write_csv(filename, rows)
    build_markdown()
    recent_results.append_report(__import__(__name__), recent)
    assert all(check["passed"] for check in checks)
    print(json.dumps(dict(checks_passed=len(checks), datasets=len(datasets),
                          stage_rows=len(stages), latency_rows=len(latency),
                          counter_rows=len(counters), energy_rows=len(energy)), indent=2))


if __name__ == "__main__":
    main()
