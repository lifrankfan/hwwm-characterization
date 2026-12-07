"""CPU-only, capture_metadata-preserving analysis for the eager planner study.

No profiler counters or hardware ceilings are inferred from model sizes. NCU
imports require an explicit metric recipe and an explicit occurrence mapping.
NSYS joins use host launch correlation IDs, then enclosing host NVTX ranges.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

from .common import stats


SCHEMA_VERSION = 1
GROUPS = (
    "observation_h2d", "encode_observation", "prepare_proposals",
    "sample_candidates", "rollout_and_score", "estimate_tail",
    "update_distribution", "select_action", "action_d2h",
)
AXES = ("num_samples", "iterations", "horizon", "num_pi_trajs", "num_elites")
STAGE_GROUP = {
    "transfer_h2d": "observation_h2d", "prior_policy": "prepare_proposals",
    "prior_dynamics": "prepare_proposals", "planner_init": "prepare_proposals",
    "sample_actions": "sample_candidates", "reward_decode": "rollout_and_score",
    "return_accumulate": "rollout_and_score", "elite_select": "update_distribution",
    "action_select": "select_action", "transfer_d2h": "action_d2h",
    "observation_h2d": "observation_h2d", "h2d": "observation_h2d",
    "encode": "encode_observation", "encoder": "encode_observation",
    "encode_observation": "encode_observation",
    "policy_prior": "prepare_proposals", "policy_prior_policy": "prepare_proposals",
    "policy_prior_dynamics": "prepare_proposals", "prepare_buffers": "prepare_proposals",
    "initialize": "prepare_proposals", "initialize_proposals": "prepare_proposals",
    "sample_candidates": "sample_candidates", "candidate_sampling": "sample_candidates",
    "rollout_reward": "rollout_and_score", "rollout_dynamics": "rollout_and_score",
    "rollout_termination": "rollout_and_score", "accumulate_return": "rollout_and_score",
    "reward": "rollout_and_score", "dynamics": "rollout_and_score",
    "terminal_policy": "estimate_tail", "terminal_q": "estimate_tail",
    "terminal_value": "estimate_tail", "terminal_accumulate": "estimate_tail",
    "elite_selection": "update_distribution", "distribution_update": "update_distribution",
    "select_action": "select_action", "action_d2h": "action_d2h", "d2h": "action_d2h",
}


def number(value):
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        result = float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def truth(value):
    if isinstance(value, bool):
        return value
    if str(value).lower() in ("true", "1", "yes"):
        return True
    if str(value).lower() in ("false", "0", "no"):
        return False
    return None


def first(mapping, *keys, default=None):
    for key in keys:
        if key in mapping and mapping[key] is not None and mapping[key] != "":
            return mapping[key]
    return default


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    keys = fieldnames or list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list, tuple)) else v
                             for k, v in row.items()})


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def descriptive(values):
    values = sorted(v for value in values if (v := number(value)) is not None)
    return stats(values)


def validate_eager(metadata):
    configs = [metadata]
    for name in ("configuration", "resolved_config", "config", "requested_config"):
        if isinstance(metadata.get(name), dict):
            configs.append(metadata[name])
    flags = [truth(config["compile"]) for config in configs if "compile" in config]
    if True in flags:
        raise ValueError("Compiled records are excluded: compile=true is forbidden in this study")
    if not flags or any(flag is None for flag in flags):
        raise ValueError("Cannot verify eager execution: an explicit compile=false is required")
    if metadata.get("execution_mode", "eager") != "eager":
        raise ValueError("Only execution_mode=eager is supported")


def configuration(metadata, summary=None):
    for source in (metadata, summary or {}):
        for key in ("configuration", "resolved_config", "config"):
            if isinstance(source.get(key), dict):
                return source[key]
    return {}


def protocol(metadata, run_path):
    """Unknown identity fields isolate runs rather than accidentally pool data."""
    cfg = configuration(metadata)
    precision = metadata.get("precision", cfg.get("profile_precision"))
    if isinstance(precision, dict):
        precision = first(precision, "name", "mode", "precision", default=precision)
    checkpoint = metadata.get("checkpoint", {})
    fixture = first(metadata, "input_bank", "inputs", "input_fixture", default={})
    checkpoint_hash = first(metadata, "checkpoint_sha256", "checkpoint_hash")
    if isinstance(checkpoint, dict):
        checkpoint_hash = checkpoint_hash or first(checkpoint, "sha256", "hash")
    input_hash = first(metadata, "input_sha256", "input_bank_sha256", "input_hash", "input_bank_hash")
    if isinstance(fixture, dict):
        input_hash = input_hash or first(fixture, "sha256", "content_hash", "hash")
    gpu = metadata.get("gpu", {})
    if not isinstance(gpu, dict):
        gpu = {"name": gpu}
    result = {
        "checkpoint_sha256": checkpoint_hash, "input_sha256": input_hash,
        "precision": precision, "t0": metadata.get("t0", cfg.get("profile_t0")),
        "eval_mode": metadata.get("eval_mode", cfg.get("profile_eval_mode")),
        "state_policy": metadata.get("state_policy", cfg.get("profile_state_policy")),
        "boundary": metadata.get("boundary", "cpu_observation_to_cpu_action"),
        "input_kind": metadata.get("input_kind", fixture.get("kind") if isinstance(fixture, dict) else None),
        "seed": cfg.get("seed", metadata.get("seed")), "task": cfg.get("task"),
        "hardware": first(gpu, "uuid", "name", "model", default=metadata.get("gpu_uuid")),
        "code": first(metadata, "source_hashes", "code", "code_revision", "git"),
        "fixed_configuration": {k: v for k, v in cfg.items()
                                if k not in AXES and not k.startswith("profile_")
                                and k not in ("checkpoint", "work_dir", "exp_name")},
    }
    missing = [k for k in ("checkpoint_sha256", "input_sha256", "precision", "t0", "eval_mode", "state_policy", "hardware")
               if result[k] is None]
    if missing:
        result["incomplete_identity_isolated_to_run"] = str(run_path)
        result["missing_identity_fields"] = missing
    serialized = json.dumps(result, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()[:16], result


def stage_statistics(rows):
    """Sum exclusive leaf occurrences within each call *before* computing stats.

    Invalid or missing duration in one group invalidates that call/group instead
    of treating an incomplete measurement as zero. Inclusive parents are ignored.
    Percentages use each call's measured leaf sum; they are not clean-wall shares.
    """
    totals = defaultdict(lambda: defaultdict(float))
    fine = defaultdict(lambda: defaultdict(float))
    invalid = set()
    fine_invalid = set()
    warnings = []
    seen = set()
    for row in rows:
        if truth(first(row, "is_leaf", "leaf", default=True)) is False:
            continue
        if row.get("measurement_kind", "in_call_stage") != "in_call_stage":
            continue
        call = str(first(row, "call_id", "call", default=""))
        group = first(row, "group_id", "group", default="unattributed")
        stage = first(row, "stage_id", "stage", default=group)
        if not call:
            warnings.append("Skipped stage row without call_id")
            continue
        seen.add(call)
        duration = number(first(row, "cuda_ms", "event_ms", "duration_ms", "cuda_event_ms"))
        if duration is None or duration < 0 or truth(row.get("valid", True)) is False:
            invalid.add((call, group))
            fine_invalid.add((call, stage))
            continue
        totals[call][group] += duration
        fine[call][stage] += duration
    for call, group in invalid:
        totals[call].pop(group, None)
    for call, stage in fine_invalid:
        fine[call].pop(stage, None)
    group_names = list(dict.fromkeys([*GROUPS, *(g for groups in totals.values() for g in groups)]))
    groups = {}
    for group in group_names:
        samples = [groups[group] for groups in totals.values() if group in groups]
        shares = [100 * values[group] / sum(values.values()) for call, values in totals.items()
                  if group in values and sum(values.values()) > 0 and not any(c == call for c, _ in invalid)]
        groups[group] = {**descriptive(samples), "mean_share_pct": descriptive(shares)["mean"],
                         "status": "complete" if samples else "unavailable",
                         "missing_or_invalid_calls": len(seen) - len(samples)}
    stages = {stage: descriptive(values[stage] for values in fine.values() if stage in values)
              for stage in sorted({stage for values in fine.values() for stage in values})}
    return {"groups": groups, "stages": stages,
            "per_call_group_ms": dict(totals), "call_count": len(seen),
            "warnings": sorted(set(warnings)), "measurement_kind": "intrusive_cuda_events",
            "percentile_method": "nearest_rank",
            "share_denominator": "sum of exclusive measured leaf event durations per call"}


def kernel_family(name):
    lower = name.lower()
    for family, pattern in (
        ("gemm", r"gemm|gemv|cublas|mma"), ("normalization_softmax", r"norm|softmax"),
        ("rng", r"rand|philox|normal_distribution"), ("gather_topk", r"topk|gather|sort|index"),
        ("reduction", r"reduce|reduction|scan"), ("activation", r"relu|gelu|tanh|sigmoid|silu"),
        ("copy", r"memcpy|copy"), ("elementwise", r"elementwise|vectorized|pointwise|fill"),
    ):
        if re.search(pattern, lower):
            return family
    return "unclassified"


def kernel_identity(row):
    fields = ("config_id", "group_id", "stage_id", "kernel_name", "shape_id", "precision", "launch_signature", "context")
    return {key: row.get(key, "unknown") for key in fields}


def select_kernels(rows, target=.95, max_groups=40):
    if not 0 < target <= 1 or max_groups < 1:
        raise ValueError("target must be in (0,1] and max_groups >= 1")
    grouped = {}
    for row in rows:
        duration = number(first(row, "total_time_ns", "duration_ns"))
        if duration is None or duration < 0:
            continue
        identity = kernel_identity(row)
        key = row.get("matching_key") or hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        if key not in grouped:
            grouped[key] = {**identity, "matching_key": key, "occurrences": 0, "total_time_ns": 0.0}
        grouped[key]["occurrences"] += int(number(row.get("occurrences", 1)) or 0)
        grouped[key]["total_time_ns"] += duration
    ranked = sorted(grouped.values(), key=lambda row: row["total_time_ns"], reverse=True)
    total = sum(row["total_time_ns"] for row in ranked)
    cumulative = 0
    selected = []
    for rank, row in enumerate(ranked, start=1):
        cumulative += row["total_time_ns"]
        row.update(rank=rank, time_share=row["total_time_ns"] / total if total else None,
                   cumulative_share=cumulative / total if total else None,
                   family=kernel_family(row["kernel_name"]))
        if len(selected) < max_groups and (not selected or sum(r["total_time_ns"] for r in selected) < target * total):
            selected.append(row)
    # Sample small stages too, without silently exceeding the explicit bound.
    covered_stages = {r["stage_id"] for r in selected}
    for row in ranked:
        if row["stage_id"] not in covered_stages and len(selected) < max_groups:
            selected.append(row)
            covered_stages.add(row["stage_id"])
    selected_keys = {row["matching_key"] for row in selected}
    for row in ranked:
        row["selected"] = row["matching_key"] in selected_keys
    coverage = sum(row["total_time_ns"] for row in selected) / total if total > 0 else None
    return {"schema_version": SCHEMA_VERSION, "status": "complete" if total > 0 else "unavailable",
            "target_time_coverage": target, "achieved_time_coverage": coverage,
            "target_met": coverage is not None and coverage >= target, "max_groups": max_groups,
            "total_kernel_time_ns": total, "ranked": ranked, "selected": selected,
            "uncovered_stages": sorted({r["stage_id"] for r in ranked} - covered_stages),
            "coverage_scope": "GPU kernel time only; does not establish FLOP or byte coverage",
            "selection_note": "Use stage NVTX, kernel name, launch shape and early/later context; verify captured instances against each matching_key."}


def roofline_point(flops, dram_bytes, duration_s):
    f, b, t = map(number, (flops, dram_bytes, duration_s))
    errors = []
    if f is None or f < 0:
        errors.append("missing/invalid executed FLOPs")
    if b is None or b <= 0:
        errors.append("missing/zero/invalid DRAM traffic")
    if t is None or t <= 0:
        errors.append("missing/zero/invalid corresponding kernel duration")
    valid = not errors
    return {"status": "complete" if valid else "unavailable", "reason": "; ".join(errors),
            "flops": f, "dram_bytes": b, "duration_s": t,
            "arithmetic_intensity_flop_byte": f / b if valid else None,
            "achieved_flop_s": f / t if valid else None,
            "achieved_dram_byte_s": b / t if valid else None}


UNIT_FACTORS = {
    "second": 1., "seconds": 1., "s": 1., "msecond": 1e-3, "ms": 1e-3,
    "usecond": 1e-6, "us": 1e-6, "µs": 1e-6, "nsecond": 1e-9, "ns": 1e-9,
    "byte": 1., "bytes": 1., "kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9,
    "kib": 1024., "mib": 1024. ** 2, "gib": 1024. ** 3,
    "inst": 1., "instruction": 1., "instructions": 1., "flop": 1., "flops": 1., "": 1.,
}


def metric_value(metrics, rule, dimension):
    name = rule["metric"] if isinstance(rule, dict) else rule
    if name not in metrics:
        raise ValueError(f"missing counter {name}")
    entry = metrics[name]
    value = number(entry["value"])
    unit = entry["unit"].strip().lower()
    if value is None:
        raise ValueError(f"invalid counter value {name}: {entry['value']}")
    expected = rule.get("unit") if isinstance(rule, dict) else None
    if expected is not None and unit != expected.lower():
        raise ValueError(f"{name}: expected unit {expected}, got {unit}")
    time_units = {"second", "seconds", "s", "msecond", "ms", "usecond", "us", "µs", "nsecond", "ns"}
    byte_units = {"byte", "bytes", "kbyte", "mbyte", "gbyte", "kib", "mib", "gib"}
    count_units = {"inst", "instruction", "instructions", "flop", "flops", ""}
    allowed = {"time": time_units, "bytes": byte_units, "flops": count_units}[dimension]
    if unit not in allowed:
        raise ValueError(f"{name}: unsupported {dimension} unit {unit!r}; provide raw total counters, not rates")
    factor = UNIT_FACTORS[unit]
    coefficient = number(rule.get("coefficient", 1)) if isinstance(rule, dict) else 1
    if coefficient is None or coefficient <= 0:
        raise ValueError(f"{name}: coefficient must be positive")
    if dimension == "flops" and re.search(r"fma|ffma|dfma|hfma", name, re.I) and coefficient < 2:
        raise ValueError(f"{name}: FMA must count as two operations (or more for packed/tensor instructions)")
    return value * factor * coefficient


def ncu_csv_rows(path):
    """Skip NCU diagnostic preamble, preserve the ordinary quoted CSV header."""
    lines = Path(path).read_text().splitlines()
    for index, line in enumerate(lines):
        cells = next(csv.reader([line]))
        if "Metric Name" in cells and "Metric Value" in cells:
            return list(csv.DictReader(io.StringIO("\n".join(lines[index:]))))
    raise ValueError("NCU raw CSV must contain Metric Name/Metric Unit/Metric Value columns")


def import_ncu(path, spec, mapping):
    """Convert same-instance NCU counters; recipes document arithmetic coverage.

    A tensor-instruction recipe must supply an architecture-specific FLOP factor
    and its citation. Scalar FMA counters use coefficient 2. No default tensor
    factor exists. Mapping contains explicit NCU instance IDs and NSYS match keys.
    """
    if spec.get("fma_operations") != 2:
        raise ValueError("metric recipe must explicitly declare fma_operations: 2")
    for field in ("arithmetic_path", "flop_metrics", "dram_metrics", "time_metric", "source", "numerator_coverage"):
        if not spec.get(field):
            raise ValueError(f"metric recipe missing {field}")
    if spec.get("memory_level", "DRAM") != "DRAM":
        raise ValueError("This importer uses DRAM bytes; L1/L2 roofs require a separate analysis")
    tensor_recipe_error = None
    if "tensor" in spec["arithmetic_path"].lower():
        if not spec.get("architecture") or not spec.get("operations_per_instruction_basis"):
            tensor_recipe_error = "tensor FLOP recipe requires architecture and operations_per_instruction_basis with architecture-specific capture_metadata"
    validate_eager(mapping)
    instances = mapping.get("instances", {})
    grouped = defaultdict(dict)
    names = {}
    for row in ncu_csv_rows(path):
        instance_id = str(row.get("ID", ""))
        if not instance_id:
            raise ValueError("NCU export lacks per-instance ID; aggregate metrics are not compatible")
        name = row.get("Kernel Name", "unknown")
        key = (instance_id, row.get("Process ID", ""), name)
        metric = row.get("Metric Name", "")
        value = {"value": row.get("Metric Value"), "unit": row.get("Metric Unit", "")}
        if metric in grouped[key] and grouped[key][metric] != value:
            raise ValueError(f"Conflicting duplicate counter {metric} for NCU ID {instance_id}")
        grouped[key][metric] = value
        names[key] = row
    results = []
    spec_hash = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    for (instance_id, process_id, name), metrics in grouped.items():
        identity = dict(instances.get(f"{process_id}:{instance_id}", instances.get(instance_id, {})))
        if identity.get("kernel_name") and identity["kernel_name"] != name:
            raise ValueError(f"NCU ID {instance_id}: kernel differs from explicit instance mapping")
        errors = []
        values = []
        for rules, dimension in ((spec["flop_metrics"], "flops"), (spec["dram_metrics"], "bytes"), ([spec["time_metric"]], "time")):
            try:
                if dimension == "flops" and tensor_recipe_error:
                    raise ValueError(tensor_recipe_error)
                values.append(sum(metric_value(metrics, rule, dimension) for rule in rules))
            except ValueError as exc:
                errors.append(str(exc))
                values.append(None)
        point = roofline_point(*values)
        if errors:
            point["reason"] = "; ".join(errors)
        mapped = bool(identity.get("matching_key") and identity.get("stage_id"))
        results.append({**identity, **point, "ncu_instance_id": instance_id, "kernel_name": name,
                        "compile": False, "execution_mode": "eager",
                        "arithmetic_path": spec["arithmetic_path"], "memory_level": "DRAM",
                        "fma_operations": 2, "numerator_coverage": spec["numerator_coverage"],
                        "metric_source": spec["source"], "metric_recipe_sha256": spec_hash,
                        "raw_counter_path": str(Path(path).resolve()), "raw_counter_sha256": digest(path),
                        "metric_names": sorted(metrics), "attribution_status": "explicit_mapping" if mapped else "unattributed",
                        "replay_mode": mapping.get("replay_mode", "unknown"),
                        "cache_control": mapping.get("cache_control", "unknown"),
                        "clock_control": mapping.get("clock_control", "unknown"),
                        "measurement_context": mapping.get("measurement_context", "in_call"),
                        "occurrences": 1})
    return results


def aggregate_roofline(points, kernels=(), level="stage"):
    """Work/traffic sums, split by arithmetic path; explicit representative weights.

    Multiple NCU samples of the same NSYS match key are averaged as representative
    instances, then expanded by the NSYS occurrence count. This is an estimate,
    clearly separate from direct measured single-instance data.
    """
    matched = {}
    for kernel in select_kernels(kernels)["ranked"]:
        matched[kernel["matching_key"]] = kernel
    stage_time = defaultdict(float)
    for kernel in matched.values():
        stage_time[(kernel.get("config_id"), kernel.get("group_id"), kernel.get("stage_id") if level == "stage" else kernel.get("group_id"))] += kernel["total_time_ns"]
    grouped = defaultdict(list)
    for point in points:
        if truth(point.get("compile")) is not False:
            raise ValueError("Roofline records must declare compile=false")
        key = tuple(point.get(k, "unknown") for k in (
            "config_id", "group_id", "stage_id", "precision", "arithmetic_path", "measurement_context"))
        if level == "group":
            key = (*key[:2], key[1], *key[3:])
        grouped[key].append(point)
    output = []
    for key, group in grouped.items():
        same_match = defaultdict(list)
        missing = 0
        for point in group:
            if point.get("status") != "complete" or roofline_point(point.get("flops"), point.get("dram_bytes"), point.get("duration_s"))["status"] != "complete":
                missing += 1
                continue
            same_match[point.get("matching_key") or f"unmatched:{id(point)}"].append(point)
        f_total = b_total = t_total = original_time = 0.
        occurrences = 0
        estimated = False
        for match, reps in same_match.items():
            kernel = matched.get(match)
            # Trust keys only when attribution and precision/config fields agree.
            if kernel is not None:
                for field in ("config_id", "group_id", "stage_id", "precision", "kernel_name"):
                    if any(str(r.get(field, "unknown")) != str(kernel.get(field, "unknown")) for r in reps):
                        raise ValueError(f"Mismatch for matching_key {match}: {field}")
            weight = kernel["occurrences"] if kernel is not None else len(reps)
            f_total += statistics.mean(float(r["flops"]) for r in reps) * weight
            b_total += statistics.mean(float(r["dram_bytes"]) for r in reps) * weight
            t_total += statistics.mean(float(r["duration_s"]) for r in reps) * weight
            occurrences += weight
            if kernel is not None:
                estimated = True
                original_time += kernel["total_time_ns"]
        identity = dict(zip(("config_id", "group_id", "stage_id", "precision", "arithmetic_path", "measurement_context"), key))
        point = roofline_point(f_total if occurrences else None, b_total if occurrences else None, t_total if occurrences else None)
        denominator = stage_time.get(key[:3])
        output.append({**identity, **point, "aggregation": "representative-instance estimate over covered subset" if estimated else "measured counter-instance subset",
                       "aggregation_level": level,
                       "occurrences": occurrences, "counter_instances": len(group), "unavailable_instances": missing,
                       "gpu_time_coverage": original_time / denominator if denominator and estimated else None,
                       "coverage_basis": "NSYS original-run matched kernel time; no FLOP/byte coverage claim",
                       "throughput_denominator": "sum of compatible counter-pass kernel durations; not stage elapsed time",
                       "stage_elapsed_throughput_flop_s": None})
    return output


def load_roofs(path):
    if not path:
        return []
    data = read_json(path)
    roofs = data.get("roofs", []) if isinstance(data, dict) else data
    for roof in roofs:
        for field in ("hardware", "arithmetic_path", "compute_peak_flop_s", "dram_bandwidth_byte_s", "source", "kind"):
            if not roof.get(field):
                raise ValueError(f"Hardware roof missing {field}")
        if roof["kind"] not in ("theoretical", "empirical"):
            raise ValueError("Roof kind must be theoretical or empirical")
        if roof.get("memory_level", "DRAM") != "DRAM":
            raise ValueError("DRAM counter traffic requires a DRAM bandwidth roof")
        if roof.get("sparsity", "dense") != "dense":
            raise ValueError("Sparse advertised ceilings do not apply to this dense planner")
        for key in ("compute_peak_flop_s", "dram_bandwidth_byte_s"):
            if number(roof[key]) is None or float(roof[key]) <= 0:
                raise ValueError(f"Roof {key} must be positive in SI units")
    return roofs


def import_nsys(path, metadata):
    """Read a supported NSYS SQLite schema without modifying the raw database.

    Only unique CUDA runtime correlations are attributed. Unknown/ambiguous
    schemas retain unassigned kernels, never a guessed host/GPU timestamp join.
    """
    validate_eager(metadata)
    cfg = configuration(metadata)
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        conn.close()
        raise ValueError("NSYS export has no CUPTI_ACTIVITY_KIND_KERNEL table; export a CUDA trace to SQLite")
    strings = {}
    if "StringIds" in tables:
        strings = {row["id"]: row["value"] for row in conn.execute("SELECT * FROM StringIds")}
    runtimes = defaultdict(list)
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        for row in conn.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
            item = dict(row)
            runtimes[item.get("correlationId")].append(item)
    ranges = defaultdict(list)
    if "NVTX_EVENTS" in tables:
        for row in conn.execute("SELECT * FROM NVTX_EVENTS"):
            item = dict(row)
            name = item.get("text") or strings.get(item.get("textId"), "")
            if str(name).startswith("tdmpc2.") and item.get("end") is not None:
                item["name"] = name
                ranges[item.get("globalTid")].append(item)
    for items in ranges.values():
        items.sort(key=lambda item: item.get("start", 0))
    precision = metadata.get("precision", cfg.get("profile_precision", "unknown"))
    if isinstance(precision, dict):
        precision = first(precision, "name", "mode", default="unknown")
    config_id = metadata.get("config_id", "unknown")
    shape = {k: cfg.get(k) for k in (*AXES, "action_dim", "latent_dim", "num_q", "model_size")}
    shape_id = json.dumps(shape, sort_keys=True, separators=(",", ":"))
    rows = []
    for row in conn.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        kernel = dict(row)
        start, end = kernel.get("start"), kernel.get("end")
        if start is None or end is None or end < start:
            continue
        candidates = runtimes.get(kernel.get("correlationId"), [])
        # globalPid/globalTid encode process ID in the high bits when present.
        if kernel.get("globalPid") is not None:
            same_process = [r for r in candidates if r.get("globalPid") == kernel["globalPid"]
                            or (isinstance(r.get("globalTid"), int) and r["globalTid"] >> 24 == kernel["globalPid"] >> 24)]
            candidates = same_process
        enclosing = []
        confidence = "unavailable_runtime_correlation"
        if len(candidates) == 1:
            launch = candidates[0]
            launch_time = launch.get("start")
            if launch_time is not None:
                enclosing = [r for r in ranges.get(launch.get("globalTid"), [])
                             if r.get("start", math.inf) <= launch_time <= r.get("end", -math.inf)]
                confidence = "runtime_correlation_and_host_nvtx" if enclosing else "runtime_correlated_no_nvtx"
        elif len(candidates) > 1:
            confidence = "ambiguous_runtime_correlation"
        context = {}
        stage = "unattributed"
        leaf_ranges = []
        for nvtx in enclosing:
            match = re.fullmatch(r"tdmpc2\.(stage|unselected|call|iteration|step)\.(.+)", nvtx["name"])
            if not match:
                continue
            kind, value = match.groups()
            if kind in ("stage", "unselected"):
                leaf_ranges.append(nvtx)
            else:
                context[kind] = value
        if leaf_ranges:
            leaf = min(leaf_ranges, key=lambda value: value["end"] - value["start"])
            stage = leaf["name"].split(".", 2)[2]
        name = first(kernel, "demangledName", "shortName", "name", default="unknown")
        name = strings.get(name, name)
        iteration = context.get("iteration")
        iteration_role = "once" if iteration is None else "early" if str(iteration) == "0" else "later"
        launch_shape = {k: kernel.get(k) for k in ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ", "staticSharedMemory", "dynamicSharedMemory")}
        normalized = {
            "config_id": config_id, "group_id": STAGE_GROUP.get(stage, "unattributed"), "stage_id": stage,
            "kernel_name": str(name), "shape_id": shape_id, "precision": precision,
            "launch_signature": json.dumps(launch_shape, sort_keys=True, separators=(",", ":")),
            "context": iteration_role, "call_id": context.get("call"), "iteration": iteration,
            "step": context.get("step"), "start_ns": start, "end_ns": end,
            "duration_ns": end - start, "total_time_ns": end - start, "occurrences": 1,
            "stream": kernel.get("streamId"), "correlation_id": kernel.get("correlationId"),
            "attribution_confidence": confidence, "family": kernel_family(str(name)),
            "raw_path": str(Path(path).resolve()), "compile": False,
        }
        normalized["matching_key"] = hashlib.sha256(json.dumps(kernel_identity(normalized), sort_keys=True).encode()).hexdigest()[:20]
        rows.append(normalized)
    conn.close()
    return rows


def suggested_ncu_mapping(selection, raw_csv, metadata=None):
    """Conservative mapping candidates for bounded captures, requiring review.

    Exact kernel names alone cannot prove stage/shape context. Only a capture
    explicitly scoped to ONE selected matching key can be confirmed automatically
    by the caller. This command emits candidate lists, never guessed assignments.
    """
    captured = {}
    for row in ncu_csv_rows(raw_csv):
        captured[(row.get("Process ID", ""), row.get("ID", ""))] = row.get("Kernel Name", "")
    candidates = []
    for (pid, instance), name in captured.items():
        matches = [r for r in selection["selected"] if r["kernel_name"] == name]
        candidates.append({"instance_id": f"{pid}:{instance}", "kernel_name": name,
                           "candidate_matching_keys": [r["matching_key"] for r in matches],
                           "status": "needs_capture_scope_verification"})
    return {"schema_version": SCHEMA_VERSION, "compile": False, "execution_mode": "eager",
            "instances": {}, "candidates": candidates,
            "instruction": "Populate instances only after verifying the capture stage, configuration, precision, launch shape and early/later context against selection.json. Never join independent profiler timestamps.",
            "selection": selection["selected"], "metadata": metadata or {}}


def flatten_numeric(value, prefix=""):
    output = {}
    if isinstance(value, dict):
        for key, item in value.items():
            output.update(flatten_numeric(item, f"{prefix}.{key}" if prefix else key))
    elif not isinstance(value, (list, tuple, bool)) and number(value) is not None:
        output[prefix] = number(value)
    return output


def load_run(path):
    metadata = read_json(path / "metadata.json", {})
    summary = read_json(path / "summary.json", {})
    record = {"path": str(path.resolve()), "metadata": metadata, "summary": summary,
              "status": summary.get("status", metadata.get("status", "pending")),
              "reason": summary.get("reason", metadata.get("reason", "")), "warnings": []}
    try:
        validate_eager(metadata)
    except ValueError as exc:
        record.update(status="excluded", reason=str(exc), excluded=True)
        return record
    cfg = configuration(metadata, summary)
    cohort, protocol_info = protocol(metadata, path)
    calls = read_csv(path / "calls.csv")
    valid_calls = [r for r in calls if truth(r.get("valid", True)) is not False
                   and r.get("timing_pass", "clean_wall") != "cuda_event"
                   and r.get("phase", "measured") not in ("warmup", "cold")]
    # A malformed file must never pool different first/subsequent/eval/boundary cohorts.
    call_groups = defaultdict(list)
    for row in valid_calls:
        key = tuple(str(row.get(k, protocol_info.get(k))) for k in ("t0", "eval_mode", "boundary"))
        call_groups[key].append(row)
    if len(call_groups) > 1:
        record["warnings"].append("calls.csv contains multiple t0/eval/boundary cohorts; latency summary unavailable until split")
        latency = descriptive([])
    else:
        latency = descriptive(first(r, "wall_ms", "decision_wall_ms", "duration_ms") for r in valid_calls)
    if not calls and isinstance(summary.get("decision_wall_ms"), dict):
        latency = summary["decision_wall_ms"]
        record["warnings"].append("Latency uses saved summary because calls.csv is missing")
    stages = stage_statistics(read_csv(path / "stages.csv"))
    memory = read_json(path / "memory.json", {})
    energy = read_csv(path / "energy_blocks.csv")
    valid_energy = [row for row in energy if row.get("status") == "complete"]
    # Block ratios are preserved. The overall ratio weights by actual call counts.
    call_count = sum(number(first(r, "call_count", "calls")) or 0 for r in valid_energy)
    energy_total = sum(number(first(r, "total_energy_J", "energy_J")) or 0 for r in valid_energy)
    all_energy_valid = all(number(first(r, "total_energy_J", "energy_J")) is not None for r in valid_energy)
    joules_call = energy_total / call_count if call_count and all_energy_valid else None
    mode = first(metadata, "mode", "profile_mode", default=cfg.get("profile_mode", metadata.get("profile_options", {}).get("mode", summary.get("mode", "unknown"))))
    record.update(config=cfg, config_id=metadata.get("config_id", summary.get("config_id", path.parent.name)),
                  cohort_id=cohort, protocol=protocol_info, mode=mode, latency=latency, stages=stages,
                  memory=memory, memory_flat=flatten_numeric(memory), energy_blocks=energy,
                  energy_per_call_J=joules_call, power_samples=read_csv(path / "power_samples.csv"),
                  cold_start=read_json(path / "cold_start.json", {}), microbench=read_csv(path / "microbench.csv"))
    return record


def linear_fit(points):
    """Ordinary least squares with intercept; no DINO slope assumption."""
    points = [(float(x), float(y)) for x, y in points if number(x) is not None and number(y) is not None]
    if len(points) < 3 or len({x for x, _ in points}) < 2:
        return None
    xbar, ybar = statistics.mean(x for x, _ in points), statistics.mean(y for _, y in points)
    xx = sum((x - xbar) ** 2 for x, _ in points)
    slope = sum((x - xbar) * (y - ybar) for x, y in points) / xx
    intercept = ybar - slope * xbar
    residuals = [y - (intercept + slope * x) for x, y in points]
    yy = sum((y - ybar) ** 2 for _, y in points)
    return {"count": len(points), "intercept_ms": intercept, "slope_ms_per_unit": slope,
            "r_squared": 1 - sum(r * r for r in residuals) / yy if yy else None,
            "residuals_ms": residuals, "note": "descriptive fit, not a causal or extrapolation claim"}


def fits_for_runs(runs):
    groups = defaultdict(list)
    for run in runs:
        if run.get("excluded") or run.get("mode") != "clean" or run["latency"].get("median") is None:
            continue
        cfg = run["config"]
        # P/K fixed; N*I regression additionally fixes H. N*I*H allows H sweep.
        for axes in (("num_samples", "iterations"), ("num_samples", "iterations", "horizon")):
            held = tuple((k, cfg.get(k)) for k in AXES if k not in axes)
            x = math.prod(number(cfg.get(k)) or 0 for k in axes)
            if x > 0:
                groups[(run["cohort_id"], axes, held)].append((x, run["latency"]["median"]))
    return [{"cohort_id": key[0], "predictor": " * ".join(key[1]), "held_fixed": dict(key[2]), **fit}
            for key, points in groups.items() if (fit := linear_fit(points)) is not None]


def comparison_rows(runs):
    """Observed one-axis changes only; no claim about unprofiled settings."""
    groups = defaultdict(list)
    for run in runs:
        if run.get("excluded") or run.get("status") != "complete":
            continue
        groups[(run["cohort_id"], run["mode"])].append(run)
    output = []
    for (cohort, mode), group in groups.items():
        for index, left in enumerate(group):
            for right in group[index + 1:]:
                differences = [axis for axis in AXES if left["config"].get(axis) != right["config"].get(axis)]
                if len(differences) != 1:
                    continue
                axis = differences[0]
                a, b = left, right
                if (number(a["config"].get(axis)) or 0) > (number(b["config"].get(axis)) or 0):
                    a, b = b, a
                base = {"cohort_id": cohort, "mode": mode, "parameter": axis,
                        "from": a["config"].get(axis), "to": b["config"].get(axis),
                        "from_run": a["path"], "to_run": b["path"]}
                if mode == "stages":
                    for stage in GROUPS:
                        x, y = a["stages"]["groups"][stage]["median"], b["stages"]["groups"][stage]["median"]
                        if x is not None and y is not None:
                            output.append({**base, "metric": f"{stage}.median_event_ms", "before": x, "after": y,
                                           "ratio": y / x if x > 0 else None, "uncertainty": "intrusive CUDA events; no roofline movement inferred"})
                elif mode == "clean":
                    x, y = a["latency"].get("median"), b["latency"].get("median")
                    if x is not None and y is not None:
                        output.append({**base, "metric": "decision_wall_ms.median", "before": x, "after": y,
                                       "ratio": y / x if x > 0 else None, "uncertainty": "performance replay only; no task-success evidence"})
    return output


def precision_comparisons(runs):
    groups = defaultdict(list)
    for run in runs:
        if run.get("excluded") or run.get("mode") != "clean" or run["latency"].get("median") is None:
            continue
        identity = dict(run["protocol"])
        identity.pop("precision", None)
        key = json.dumps({"protocol": identity, "axes": {axis: run["config"].get(axis) for axis in AXES}}, sort_keys=True)
        groups[key].append(run)
    result = []
    for key, values in groups.items():
        if len({str(v["protocol"].get("precision")) for v in values}) < 2:
            continue
        baseline = next((v for v in values if v["protocol"].get("precision") == "strict_fp32"), None)
        for value in values:
            median = value["latency"]["median"]
            base = baseline["latency"]["median"] if baseline else None
            result.append({"comparison_id": hashlib.sha256(key.encode()).hexdigest()[:12],
                           "config_id": value["config_id"], "precision": value["protocol"].get("precision"),
                           "median_ms": median, "p95_ms": value["latency"].get("p95"),
                           "strict_fp32_speedup": base / median if base is not None and median > 0 else None,
                           "run_path": value["path"], "quality_claim": "none; inspect validate-mode numerical checks separately"})
    return result


def figure_safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))[:160]


def make_figures(runs, kernels, roofpoints, roofs, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return [], ["Figure generation unavailable: install matplotlib in the analysis environment; tables/report remain available."]
    figures = []
    warnings = []
    directory = Path(output) / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "figure.dpi": 130})

    def save(fig, stem, title):
        stem = figure_safe_name(stem)
        fig.suptitle(title + " (uncompiled)")
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(directory / f"{stem}.{suffix}", bbox_inches="tight")
        plt.close(fig)
        figures.append({"title": title, "png": f"figures/{stem}.png", "pdf": f"figures/{stem}.pdf"})

    usable = [r for r in runs if not r.get("excluded")]
    cohorts = defaultdict(list)
    for run in usable:
        if run["mode"] == "clean" and run["latency"].get("median") is not None:
            cohorts[run["cohort_id"]].append(run)
    for cohort, data in cohorts.items():
        for axis in AXES:
            fixed = defaultdict(list)
            for run in data:
                fixed[tuple((a, run["config"].get(a)) for a in AXES if a != axis)].append(run)
            if not any(len({r["config"].get(axis) for r in values}) > 1 for values in fixed.values()):
                continue
            fig, ax = plt.subplots(figsize=(7, 4))
            for fixed_key, values in fixed.items():
                values = sorted(values, key=lambda r: number(r["config"].get(axis)) or 0)
                if len({r["config"].get(axis) for r in values}) < 2:
                    continue
                label = ",".join(f"{a}={v}" for a, v in fixed_key)
                ax.plot([r["config"][axis] for r in values], [r["latency"]["median"] for r in values], "o-", label=label + " median")
                ax.plot([r["config"][axis] for r in values], [r["latency"].get("p95") for r in values], "x--", label=label + " p95")
            ax.set(xlabel=axis, ylabel="CPU observation → CPU action wall time (ms)")
            ax.legend(fontsize=6)
            save(fig, f"latency_{cohort}_{axis}", f"Replay latency, cohort {cohort}")

    precision_groups = defaultdict(list)
    for row in precision_comparisons(runs):
        precision_groups[row["comparison_id"]].append(row)
    for comparison_id, data in precision_groups.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([r["precision"] for r in data], [r["median_ms"] for r in data])
        ax.set_ylabel("Median CPU observation → CPU action wall time (ms)")
        save(fig, "precision_" + comparison_id, "Precision comparison with matching shape and protocol")

    for index, run in enumerate(usable):
        name = f"{index}_{run['config_id']}_{run['mode']}"
        groups = run["stages"]["groups"]
        available = [g for g in GROUPS if groups[g]["count"]]
        if available:
            fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
            axs[0].barh(available, [groups[g]["mean"] for g in available])
            axs[0].set_xlabel("Mean per-call exclusive leaf total (ms)")
            share_groups = [g for g in available if groups[g]["mean_share_pct"] is not None]
            axs[1].barh(share_groups, [groups[g]["mean_share_pct"] for g in share_groups])
            axs[1].set_xlabel("Mean per-call share of measured leaf time (%)")
            save(fig, "stages_" + name, "Intrusive CUDA event stages; means are additive")
            fine = run["stages"]["stages"]
            fig, ax = plt.subplots(figsize=(8, max(3, .25 * len(fine))))
            ax.barh(list(fine), [s["mean"] for s in fine.values()])
            ax.set_xlabel("Mean per-call sum of leaf occurrences (ms)")
            save(fig, "fine_stages_" + name, "Fine stage timings")
        cold = flatten_numeric(run["cold_start"])
        cold = {k: v for k, v in cold.items() if k.endswith("ms") and ("first" in k or "load" in k or "construct" in k)}
        if cold and run["latency"].get("median") is not None:
            cold["steady_median_ms"] = run["latency"]["median"]
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.barh(list(cold), list(cold.values()))
            ax.set_xlabel("Duration (ms); cold initialization and steady calls are distinct")
            save(fig, "cold_" + name, "Cold initialization versus steady state")
        samples = run["power_samples"]
        valid = [(number(first(s, "timestamp_monotonic_ns", "timestamp_ns")), number(first(s, "power_W", "power_w"))) for s in samples]
        valid = [(t, p) for t, p in valid if t is not None and p is not None]
        if valid:
            origin = min(t for t, _ in valid)
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot([(t - origin) / 1e9 for t, _ in valid], [p for _, p in valid], ".-", linewidth=.7)
            ax.set(xlabel="Time since first recorded sample (s)", ylabel="GPU power (W)")
            save(fig, "power_" + name, "Sampled GPU board power")
        blocks = [b for b in run["energy_blocks"] if b.get("status") == "complete" and number(b.get("energy_per_call_J")) is not None]
        if blocks:
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.bar([str(b.get("block_id", i)) for i, b in enumerate(blocks)], [float(b["energy_per_call_J"]) for b in blocks])
            ax.set(xlabel="Sustained block ID", ylabel="Integrated GPU energy / calls (J/call)")
            save(fig, "energy_" + name, "Energy amortized over sustained blocks")
        micros = [m for m in run["microbench"] if number(first(m, "median_ms", "wall_ms", "wall_median_ms")) is not None]
        if micros:
            fig, ax = plt.subplots(figsize=(8, max(3, .3 * len(micros))))
            labels = [str(first(m, "benchmark", "label", "benchmark_label", default=i)) for i, m in enumerate(micros)]
            ax.barh(labels, [number(first(m, "median_ms", "wall_ms", "wall_median_ms")) for m in micros])
            ax.set_xlabel("Median isolated/composite wall time (ms); overlapping benchmarks")
            save(fig, "microbench_" + name, "Diagnostic component/composite benchmarks; do not add")

    memory_groups = defaultdict(list)
    for run in usable:
        if run["memory_flat"]:
            memory_groups[run["cohort_id"]].append(run)
    for cohort, values in memory_groups.items():
        for axis in AXES:
            if len({r["config"].get(axis) for r in values}) < 2:
                continue
            fig, ax = plt.subplots(figsize=(8, 4))
            plotted = False
            for metric in sorted({k for r in values for k in r["memory_flat"] if "peak" in k and ("allocated" in k or "reserved" in k) and "bytes" in k}):
                held = defaultdict(list)
                for r in values:
                    if metric in r["memory_flat"]:
                        held[tuple((a, r["config"].get(a)) for a in AXES if a != axis)].append(r)
                for key, data in held.items():
                    data.sort(key=lambda r: number(r["config"].get(axis)) or 0)
                    if len(data) > 1:
                        ax.plot([r["config"].get(axis) for r in data], [r["memory_flat"][metric] / 1024 ** 3 for r in data], "o-", label=metric + " " + str(key))
                        plotted = True
            if plotted:
                ax.set(xlabel=axis, ylabel="Recorded GPU allocator peak (GiB)")
                ax.legend(fontsize=5)
                save(fig, f"memory_{cohort}_{axis}", "Memory, with other planner parameters held fixed")
            else:
                plt.close(fig)

    by_config = defaultdict(list)
    for kernel in kernels:
        by_config[kernel.get("config_id", "unknown")].append(kernel)
    for config_id, data in by_config.items():
        selection = select_kernels(data)
        ranked = selection["ranked"]
        if not ranked:
            continue
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(range(1, len(ranked) + 1), [100 * r["cumulative_share"] for r in ranked], "o-", markersize=2)
        ax.axhline(95, linestyle="--", color="gray", label="95% GPU time")
        ax.set(xlabel="Ranked stage / shape / precision / launch / context kernel group", ylabel="Cumulative GPU kernel time (%)")
        ax.legend()
        save(fig, "pareto_" + config_id, "Kernel-time coverage")
        timeline = [k for k in data if number(k.get("start_ns")) is not None and number(k.get("end_ns")) is not None]
        if timeline:
            # Display one raw report only; independent profiler clocks never mix.
            raw = timeline[0].get("raw_path")
            timeline = [k for k in timeline if k.get("raw_path") == raw]
            first_call = next((k.get("call_id") for k in timeline if k.get("call_id") is not None), None)
            if first_call is not None:
                timeline = [k for k in timeline if k.get("call_id") == first_call]
            stage_names = sorted({k.get("group_id", "unattributed") for k in timeline})
            start = min(float(k["start_ns"]) for k in timeline)
            fig, ax = plt.subplots(figsize=(10, max(3, .4 * len(stage_names))))
            for y, stage in enumerate(stage_names):
                spans = [((float(k["start_ns"]) - start) / 1e6, (float(k["end_ns"]) - float(k["start_ns"])) / 1e6) for k in timeline if k.get("group_id", "unattributed") == stage]
                ax.broken_barh(spans, (y - .35, .7))
            ax.set_yticks(range(len(stage_names)), stage_names)
            ax.set_xlabel("GPU time since first captured kernel (ms), one raw trace")
            save(fig, "timeline_" + config_id, "Representative asynchronous GPU timeline")

    config_runs = {r["config_id"]: r for r in usable}
    roof_groups = defaultdict(list)
    for point in roofpoints:
        if point.get("status") == "complete":
            roof_groups[(point.get("aggregation_level", "stage"), point.get("stage_id"), point.get("arithmetic_path"), point.get("measurement_context"))].append(point)
    for (level, stage, path, context), data in roof_groups.items():
        positive = [p for p in data if number(p.get("arithmetic_intensity_flop_byte")) and number(p.get("achieved_flop_s"))]
        if not positive:
            continue
        fig, ax = plt.subplots(figsize=(7, 5))
        precisions = sorted({str(p.get("precision", "unknown")) for p in positive})
        markers = {p: ("o", "s", "^", "D", "v", "X")[i % 6] for i, p in enumerate(precisions)}
        varying = [a for a in AXES if len({config_runs.get(p.get("config_id"), {}).get("config", {}).get(a) for p in positive}) > 1]
        color_axis = varying[0] if varying else "num_samples"
        colors = [number(config_runs.get(p.get("config_id"), {}).get("config", {}).get(color_axis)) for p in positive]
        available_colors = [c for c in colors if c is not None]
        norm = matplotlib.colors.Normalize(min(available_colors), max(available_colors)) if available_colors and min(available_colors) != max(available_colors) else None
        for point, color in zip(positive, colors):
            label = str(point.get("config_id", "unknown"))[:12]
            coverage = number(point.get("gpu_time_coverage"))
            ax.scatter(float(point["arithmetic_intensity_flop_byte"]), float(point["achieved_flop_s"]) / 1e12,
                       marker=markers[str(point.get("precision", "unknown"))], s=40 + 120 * (coverage or 0),
                       color=plt.cm.viridis(norm(color)) if norm is not None and color is not None else None,
                       label=label + f" {point.get('precision')} {color_axis}={color}")
        # Connect only a single-axis change within a proven comparison cohort.
        for index, left in enumerate(positive):
            a = config_runs.get(left.get("config_id"))
            if not a:
                continue
            for right in positive[index + 1:]:
                b = config_runs.get(right.get("config_id"))
                if not b or a["cohort_id"] != b["cohort_id"]:
                    continue
                changed = [axis for axis in AXES if a["config"].get(axis) != b["config"].get(axis)]
                if changed != [color_axis]:
                    continue
                ax.plot([left["arithmetic_intensity_flop_byte"], right["arithmetic_intensity_flop_byte"]],
                        [left["achieved_flop_s"] / 1e12, right["achieved_flop_s"] / 1e12], color="gray", alpha=.4, linewidth=.8)
        xmin = min(float(p["arithmetic_intensity_flop_byte"]) for p in positive) / 2
        xmax = max(float(p["arithmetic_intensity_flop_byte"]) for p in positive) * 2
        xs = [10 ** (math.log10(xmin) + (math.log10(xmax) - math.log10(xmin)) * i / 100) for i in range(101)]
        hardware_values = {config_runs.get(p.get("config_id"), {}).get("protocol", {}).get("hardware") for p in positive}
        for point in positive:
            gpu = config_runs.get(point.get("config_id"), {}).get("metadata", {}).get("gpu", {})
            if isinstance(gpu, dict):
                hardware_values.update(gpu.get(k) for k in ("name", "model", "uuid") if gpu.get(k))
        matching_roofs = [r for r in roofs if r["arithmetic_path"] == path and r["hardware"] in hardware_values]
        for roof in matching_roofs:
            ax.plot(xs, [min(float(roof["compute_peak_flop_s"]), float(roof["dram_bandwidth_byte_s"]) * x) / 1e12 for x in xs], "--", label=f"{roof['hardware']} {roof['kind']} roof")
        if not matching_roofs:
            ax.text(.02, .98, "Ceiling unavailable: supply a matching, cited hardware roof", transform=ax.transAxes, va="top", fontsize=7)
        ax.set(xscale="log", yscale="log", xlabel="Measured/weighted executed FLOP / DRAM byte", ylabel="Executed throughput (TFLOP/s)")
        ax.legend(fontsize=5, loc="best")
        save(fig, f"roofline_{level}_{stage}_{path}_{context}", f"{stage}: {path}, {context}, covered subset")
    return figures, warnings


def report_markdown(runs, figures, warnings, fits, comparisons, kernel_selections, roofpoints, roofs):
    def display(value):
        return "unavailable" if value is None else f"{value:.5g}"

    lines = ["# Uncompiled TD-MPC2 measurement report", "",
             "This report is regenerated from saved records. It does not execute a planner or collect new GPU measurements. "
             "All accepted records explicitly declare `compile=false`. Missing results remain unavailable.", "",
             "Clean latency covers CPU observation to ready CPU action. Stages use intrusive CUDA events and are not substituted for clean latency. "
             "Per-call exclusive stage occurrences are summed before computing statistics; independent stage medians are never added. "
             "Percentiles recomputed here use nearest rank. Checkpoints, inputs, precision, first/subsequent calls, state policy and evaluation mode define separate cohorts.", "",
             "## Recorded runs", "", "| Run | Mode | Status | Cohort | Median / p95 ms | Energy J/call |", "| --- | --- | --- | --- | --- | --- |"]
    for run in runs:
        latency = run.get("latency", {})
        lines.append(f"| `{run['path']}` | {run.get('mode', 'unknown')} | {run['status']} | {run.get('cohort_id', 'excluded')} | {display(latency.get('median'))} / {display(latency.get('p95'))} | {display(run.get('energy_per_call_J'))} |")
    if not runs:
        lines.extend(["", "No saved run metadata/summary records were found. No measured figures were generated."])
    lines.extend(["", "## Status and limitations", ""])
    for run in runs:
        if run.get("reason"):
            lines.append(f"- `{run['path']}`: {run['reason']}")
        for warning in run.get("warnings", []):
            lines.append(f"- `{run['path']}`: {warning}")
        if run.get("protocol", {}).get("missing_identity_fields"):
            lines.append(f"- `{run['path']}` is isolated because identity is incomplete: {', '.join(run['protocol']['missing_identity_fields'])}.")
    lines.extend(f"- {w}" for w in warnings)
    lines.append("- Replay performance does not establish task success. Profiler durations and energy are not clean workload measurements.")
    lines.extend(["", "## Seven stages and transfers", "",
                  "Main groups: encode observation, prepare proposals, sample candidates, roll out and score, estimate tail, update distribution, select action. "
                  "Observation H2D and action D2H are separate transfer groups. Parent/inclusive ranges are excluded. "
                  "Percentage bars normalize each call by its sum of measured leaf durations; launch gaps and instrumentation overhead limit interpretation. "
                  "The nine component/composite microbenchmarks overlap and are kept separate in `microbench_results.csv`.", ""])
    for run in runs:
        if not run.get("stages", {}).get("call_count"):
            continue
        lines.extend([f"### `{run['config_id']}` — intrusive stage totals", "",
                      "| Group | Valid calls | Mean ms | Median ms | p95 ms | Mean measured share % |", "| --- | --- | --- | --- | --- | --- |"])
        for group, row in run["stages"]["groups"].items():
            lines.append(f"| {group} | {row['count']} | {display(row['mean'])} | {display(row['median'])} | {display(row['p95'])} | {display(row['mean_share_pct'])} |")
        lines.append("")
    lines.extend(["## Parameter effects supported by recorded data", ""])
    if comparisons:
        lines.extend(["Only pairs with one changed planner parameter and the same cohort/mode are compared. Full evidence paths and all comparisons are in `parameter_effects.csv`.", "",
                      "| Parameter | Change | Metric | Observed ratio | Uncertainty |", "| --- | --- | --- | --- | --- |"])
        for row in comparisons[:60]:
            lines.append(f"| {row['parameter']} | {row['from']} → {row['to']} | {row['metric']} | {display(row['ratio'])} | {row['uncertainty']} |")
    else:
        lines.append("No controlled parameter contrasts are available. Expected effects in the implementation brief remain hypotheses.")
    if fits:
        lines.extend(["", "Latency fits include an intercept. Fixed-parameter strata and residuals are saved in `latency_fits.json`; no through-origin DINO slope is imposed."])
    lines.extend(["", "## Kernel coverage and rooflines", ""])
    for config_id, selection in kernel_selections.items():
        coverage = selection.get("achieved_time_coverage")
        lines.append(f"- `{config_id}`: selected {len(selection['selected'])} groups, GPU-time coverage {display(100 * coverage if coverage is not None else None)}%; 95% target {'met' if selection['target_met'] else 'not met'}. Uncovered stages: {', '.join(selection['uncovered_stages']) or 'none among observed stages'}.")
    if not kernel_selections:
        lines.append("No normalized kernel records are available. Capture/export NSYS to SQLite, then run `python analyze_planner_profiles.py import-nsys RUN/trace.sqlite --metadata RUN/metadata.json --output RUN/kernels.csv`.")
    if not roofpoints:
        lines.extend(["", "No compatible counter-derived roofline points are available. Counter fields are not inferred from model parameters or allocator memory.", "",
                      "1. Rank recorded kernels: `python analyze_planner_profiles.py select-kernels RUN/kernels.csv --output selection.json --target 0.95 --max-groups 40`.",
                      "2. Capture bounded NCU instances using the selected NVTX stage, kernel, launch shape and early/later iteration context. Preserve replay/cache/clock settings.",
                      "3. Generate mapping candidates: `python analyze_planner_profiles.py mapping-template selection.json RUN/ncu_raw.csv --output mapping.json`; verify capture scope before assigning instance IDs.",
                      "4. Generate the scalar recipe template: `python analyze_planner_profiles.py metric-template --output metrics.json`; verify installed counter availability and arithmetic path. Tensor instructions require a separate architecture-correct recipe.",
                      "5. Import compatible counters: `python analyze_planner_profiles.py import-ncu RUN/ncu_raw.csv --metric-spec metrics.json --mapping mapping.json --output RUN/roofline.csv`.",
                      "6. Re-run analysis. Supply `--roofs roofs.json` only for cited, matching hardware/path ceilings; point-only plots remain valid without ceilings."])
    lines.extend(["", "FMA is two operations. Arithmetic intensity is summed FLOPs / summed measured DRAM bytes, never the mean of kernel intensities. "
                  "Different arithmetic paths remain separate. NSYS occurrence weights match explicit stage/kernel/shape/precision/context keys, not absolute timestamps across captures. "
                  "Weighted representative instances are estimates over the covered subset. Time coverage is not FLOP/byte coverage. "
                  "Throughput uses the sum of compatible counter-pass kernel durations; effective stage-elapsed throughput remains unavailable without compatible interval-union accounting. "
                  "A point below a roof does not alone establish a bandwidth bottleneck.", ""])
    if roofs:
        lines.append("Supplied ceilings (SI FLOP/s and DRAM byte/s; dense arithmetic):")
        lines.extend(f"- {r['hardware']}, {r['arithmetic_path']}, {r['kind']}: {r['source']}" for r in roofs)
    else:
        lines.append("Hardware ceilings: unavailable; none were guessed.")
    lines.extend(["", "## Figures", ""])
    for figure in figures:
        lines.extend([f"### {figure['title']}", "", f"![{figure['title']}]({figure['png']})", "", f"[PDF]({figure['pdf']})", ""])
    if not figures:
        lines.append("No measured figures are available from the supplied records.")
    return "\n".join(lines) + "\n"


def analyze(root, output, *, kernel_paths=(), roofline_paths=(), roofs_path=None, no_figures=False):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    directories = sorted({p.parent for name in ("metadata.json", "summary.json") for p in root.rglob(name)
                          if output.resolve() not in p.resolve().parents or root.resolve() == output.resolve()})
    if (root / "metadata.json").exists() and root not in directories:
        directories.append(root)
    runs, warnings = [], []
    for path in directories:
        try:
            runs.append(load_run(path))
        except (ValueError, OSError, TypeError) as exc:
            runs.append({"path": str(path.resolve()), "status": "unavailable", "reason": f"Unreadable/incompatible records: {exc}", "excluded": True})
    # Preserve unexecuted entries from manifests, rather than silently omitting them.
    known_paths = {r["path"] for r in runs}
    for manifest_path in root.rglob("manifest.json"):
        manifest = read_json(manifest_path, {})
        entries = first(manifest, "jobs", "runs", "configurations", default=[])
        if isinstance(entries, dict):
            entries = list(entries.values())
        for job in entries:
            if not isinstance(job, dict):
                continue
            run_path = first(job, "output_dir", "path")
            if run_path is None:
                continue
            absolute = str(Path(run_path).resolve())
            if absolute not in known_paths:
                runs.append({"path": absolute, "status": job.get("status", "pending"),
                             "reason": job.get("reason", "No saved metadata; planned manifest entry"),
                             "mode": job.get("mode", "unknown"), "excluded": True})
                known_paths.add(absolute)
    kernels = []
    explicit_kernel_paths = {Path(p).resolve() for p in kernel_paths}
    for run in runs:
        if run.get("excluded"):
            continue
        path = Path(run["path"])
        cached = path / "kernels.csv"
        if cached.exists():
            for row in read_csv(cached):
                if truth(row.get("compile")) is True:
                    raise ValueError(f"Compiled kernel record found in {cached}")
                row.setdefault("config_id", run["config_id"])
                kernels.append(row)
            explicit_kernel_paths.discard(cached.resolve())
        else:
            databases = sorted({*path.glob("*.sqlite"), *path.glob("raw/*.sqlite")})
            if databases:
                try:
                    imported = import_nsys(databases[0], run["metadata"])
                    kernels.extend(imported)
                    write_csv(output / "normalized" / f"{run['config_id']}_kernels.csv", imported)
                    if len(databases) > 1:
                        warnings.append(f"{path}: multiple SQLite captures found; imported only {databases[0].name} to avoid duplicate weighting")
                except (ValueError, sqlite3.Error) as exc:
                    warnings.append(f"{path}: NSYS import unavailable: {exc}")
    for path in explicit_kernel_paths:
        for row in read_csv(path):
            if truth(row.get("compile")) is not False:
                raise ValueError(f"External kernel records {path} must declare compile=false")
            kernels.append(row)
    roofpoints = []
    normalized_roof_paths = {Path(p).resolve() for p in roofline_paths}
    for run in runs:
        if not run.get("excluded") and (Path(run["path"]) / "roofline.csv").exists():
            normalized_roof_paths.add(Path(run["path"]) / "roofline.csv")
    for path in normalized_roof_paths:
        roofpoints.extend(read_csv(path))
    # Explicit status preserved for incomplete/missing profiler counters.
    aggregates = aggregate_roofline(roofpoints, kernels) + aggregate_roofline(roofpoints, kernels, level="group") if roofpoints else []
    roofs = load_roofs(roofs_path)
    selections = {}
    for config_id in sorted({str(k.get("config_id", "unknown")) for k in kernels}):
        selections[config_id] = select_kernels([k for k in kernels if str(k.get("config_id", "unknown")) == config_id])
        write_json(output / "kernel_selection" / (figure_safe_name(config_id) + ".json"), selections[config_id])
    fits = fits_for_runs(runs)
    comparisons = comparison_rows(runs)
    precision_rows = precision_comparisons(runs)
    figures, plot_warnings = ([], []) if no_figures else make_figures(runs, kernels, aggregates, roofs, output)
    warnings.extend(plot_warnings)
    if no_figures:
        warnings.append("Figures were explicitly disabled with --no-figures.")
    rows = []
    stage_rows, micro_rows, memory_rows, energy_rows = [], [], [], []
    for run in runs:
        row = {"run_path": run["path"], "config_id": run.get("config_id"), "cohort_id": run.get("cohort_id"),
               "mode": run.get("mode"), "status": run["status"], "reason": run.get("reason"),
               "compile": False if not run.get("excluded") else None,
               "precision": run.get("protocol", {}).get("precision"),
               **{key: run.get("config", {}).get(key) for key in AXES},
               "median_ms": run.get("latency", {}).get("median"), "p95_ms": run.get("latency", {}).get("p95"),
               "measured_calls": run.get("latency", {}).get("count"), "energy_per_call_J": run.get("energy_per_call_J")}
        rows.append(row)
        if run.get("excluded"):
            continue
        for group, values in run["stages"]["groups"].items():
            stage_rows.append({"run_path": run["path"], "cohort_id": run["cohort_id"], "group_id": group, **values})
        micro_rows.extend({"run_path": run["path"], **r} for r in run["microbench"])
        memory_rows.append({"run_path": run["path"], "cohort_id": run["cohort_id"], **run["memory_flat"]})
        energy_rows.extend({"run_path": run["path"], "cohort_id": run["cohort_id"], **r} for r in run["energy_blocks"])
    for name, data in (("results_table", rows), ("stage_totals", stage_rows), ("microbench_results", micro_rows),
                       ("memory_results", memory_rows), ("energy_results", energy_rows), ("kernels", kernels),
                       ("roofline_instances", roofpoints), ("roofline_aggregates", aggregates),
                       ("parameter_effects", comparisons), ("precision_comparisons", precision_rows)):
        write_csv(output / f"{name}.csv", data)
    write_json(output / "latency_fits.json", fits)
    write_json(output / "analysis_summary.json", {"schema_version": SCHEMA_VERSION, "compile": False,
               "status": "complete", "runs": rows, "warnings": warnings, "figures": figures,
               "roofline_status": "complete" if any(p["status"] == "complete" for p in aggregates) else "unavailable",
               "percentile_method": "nearest_rank", "hardware_roofs": roofs})
    (output / "report.md").write_text(report_markdown(runs, figures, warnings, fits, comparisons, selections, aggregates, roofs))
    return {"output": str(output.resolve()), "runs": len(runs), "figures": len(figures), "warnings": warnings}


def scalar_metric_template():
    return {"schema_version": SCHEMA_VERSION, "fma_operations": 2,
            "arithmetic_path": "scalar_fp32", "architecture": "verify the actual GPU instruction path",
            "source": "https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts",
            "numerator_coverage": "FP32 predicated-on per-thread ADD, MUL and FMA only; excludes tensor, transcendental, integer and other operations",
            "memory_level": "DRAM",
            "flop_metrics": [
                {"metric": "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum", "coefficient": 1, "unit": "inst"},
                {"metric": "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum", "coefficient": 1, "unit": "inst"},
                {"metric": "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum", "coefficient": 2, "unit": "inst"}],
            "dram_metrics": [{"metric": "dram__bytes_read.sum"}, {"metric": "dram__bytes_write.sum"}],
            "time_metric": {"metric": "gpu__time_duration.sum"},
            "warning": "Verify names with installed ncu --query-metrics. This scalar numerator is NOT total tensor GEMM FLOPs. Missing counters remain unavailable."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("analyze", help="Regenerate reports and figures from saved data only")
    report.add_argument("root", type=Path)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--kernels", type=Path, action="append", default=[])
    report.add_argument("--roofline", type=Path, action="append", default=[])
    report.add_argument("--roofs", type=Path)
    report.add_argument("--no-figures", action="store_true")
    nsys = sub.add_parser("import-nsys", help="Normalize NSYS SQLite with host launch correlation and NVTX attribution")
    nsys.add_argument("sqlite", type=Path)
    nsys.add_argument("--metadata", type=Path, required=True)
    nsys.add_argument("--output", type=Path, required=True)
    selection = sub.add_parser("select-kernels", help="Bounded representative groups with explicit original-time coverage")
    selection.add_argument("kernels", type=Path)
    selection.add_argument("--output", type=Path, required=True)
    selection.add_argument("--target", type=float, default=.95)
    selection.add_argument("--max-groups", type=int, default=40)
    ncu = sub.add_parser("import-ncu", help="Normalize same-instance counter metrics with an explicit arithmetic recipe")
    ncu.add_argument("csv", type=Path)
    ncu.add_argument("--metric-spec", type=Path, required=True)
    ncu.add_argument("--mapping", type=Path, required=True)
    ncu.add_argument("--output", type=Path, required=True)
    recipe = sub.add_parser("metric-template", help="Write a scalar FP32 recipe to verify against installed metrics")
    recipe.add_argument("--output", type=Path, required=True)
    mapping = sub.add_parser("mapping-template", help="Generate NCU instance candidates without guessing stage attribution")
    mapping.add_argument("selection", type=Path)
    mapping.add_argument("ncu_csv", type=Path)
    mapping.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "analyze":
            result = analyze(args.root, args.output, kernel_paths=args.kernels, roofline_paths=args.roofline,
                             roofs_path=args.roofs, no_figures=args.no_figures)
        elif args.command == "import-nsys":
            rows = import_nsys(args.sqlite, read_json(args.metadata))
            write_csv(args.output, rows)
            result = {"kernels": len(rows), "output": str(args.output)}
        elif args.command == "select-kernels":
            rows = read_csv(args.kernels)
            if any(truth(row.get("compile")) is not False for row in rows):
                raise ValueError("Kernel selection requires compile=false in normalized kernel records")
            data = select_kernels(rows, args.target, args.max_groups)
            write_json(args.output, data)
            write_csv(args.output.with_suffix(".csv"), data["ranked"])
            result = {k: v for k, v in data.items() if k not in ("ranked", "selected")}
        elif args.command == "import-ncu":
            rows = import_ncu(args.csv, read_json(args.metric_spec), read_json(args.mapping))
            write_csv(args.output, rows)
            result = {"counter_instances": len(rows), "available": sum(r["status"] == "complete" for r in rows), "output": str(args.output)}
        elif args.command == "metric-template":
            write_json(args.output, scalar_metric_template())
            result = {"output": str(args.output), "status": "template_requires_metric_and_arithmetic_path_verification"}
        else:
            write_json(args.output, suggested_ncu_mapping(read_json(args.selection), args.ncu_csv))
            result = {"output": str(args.output), "status": "candidate_mapping_requires_capture_scope_verification"}
    except (ValueError, OSError, sqlite3.Error, KeyError, TypeError) as exc:
        parser.exit(2, f"Analysis error: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
