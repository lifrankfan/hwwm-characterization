"""CPU-only serialization, configuration validation, and measurement statistics."""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from collections.abc import Mapping

PROFILE_DEFAULTS = {
    "mode": "clean", "dry_run": False, "precision": "strict_fp32",
    "input_bank": None, "output_dir": None, "eval_mode": True, "t0": False,
    "warmup_calls": 20, "measured_calls": 100, "input_count": 64, "input_seed": 1,
    "power_interval_ms": 100, "power_idle_seconds": 10.0,
    "power_block_seconds": 10.0, "power_blocks": 3, "power_max_calls": 100000,
    "event_timing": False, "capture_calls": 1, "capture_stage": None,
    "capture_iteration": None, "capture_step": None, "ncu_launch_count": 200,
    "ncu_kernel_regex": None, "profiler_child": False, "overwrite": False,
}
MODES = {"collect_inputs", "validate", "clean", "memory", "stages", "power",
         "nsys", "ncu", "microbench", "dry_run", "shapes", "calibrate", "warmup", "boundaries", "census", "capacity", "quality", "optimization", "precision_diagnostics", "roofs", "optimized_power"}
PRECISIONS = {"strict_fp32", "tf32", "bf16_autocast", "fp16_autocast"}


def to_plain(value):
    """Make metadata JSON-safe without importing numerical/CUDA libraries."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_plain(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [to_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if hasattr(value, "item"):
        try:
            return to_plain(value.item())
        except (ValueError, RuntimeError):
            pass
    if hasattr(value, "tolist"):
        return to_plain(value.tolist())
    return str(value)


def atomic_json(path, data):
    """Publish a complete JSON file so interrupted sessions retain prior status."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as f:
            name = f.name
            json.dump(to_plain(data), f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: to_plain(v) for k, v in row.items()})


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(to_plain(value), sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def stats(values):
    """Summarize finite observations; units are supplied by the caller's field."""
    xs = sorted(float(v) for v in values)
    if any(not math.isfinite(v) for v in xs):
        raise ValueError("Statistics require finite measurements; flag invalid calls separately.")
    if not xs:
        return {"count": 0, "mean": None, "median": None, "std": None,
                "min": None, "max": None, "p95": None, "p99": None,
                "percentile_method": "nearest_rank"}
    return {
        "count": len(xs), "mean": statistics.mean(xs), "median": statistics.median(xs),
        "std": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        "min": xs[0], "max": xs[-1],
        "p95": xs[math.ceil(0.95 * len(xs)) - 1],
        "p99": xs[math.ceil(0.99 * len(xs)) - 1], "percentile_method": "nearest_rank",
    }


def validate_settings(settings):
    """Reject unsupported workloads before importing torch or constructing an agent."""
    if not isinstance(settings, Mapping):
        settings = vars(settings)
    if settings.get("compile") is not False:
        raise ValueError("This benchmark requires compile=false; compiled runs are rejected.")
    if settings.get("task", "mw-reach") != "mw-reach":
        raise ValueError("This harness currently supports task=mw-reach with a compatible single-task checkpoint.")
    if settings.get("obs", "state") != "state" or settings.get("mpc", True) is not True:
        raise ValueError("Require obs=state and mpc=true for this planner characterization.")
    if settings.get("episodic", False) is not False:
        raise ValueError("The available Reach checkpoints require episodic=false.")
    for key in ("horizon", "iterations", "num_samples", "num_elites"):
        value = settings.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{key} must be an integer >= 1 (got {value!r}).")
    n, p, k = settings["num_samples"], settings.get("num_pi_trajs", 24), settings["num_elites"]
    if not isinstance(p, int) or isinstance(p, bool) or not 0 <= p <= n:
        raise ValueError("num_pi_trajs must satisfy 0 <= P <= num_samples; no automatic cap is applied.")
    if k > n:
        raise ValueError("num_elites must not exceed num_samples.")
    options = dict(PROFILE_DEFAULTS)
    options.update({key[len("profile_"):]: value for key, value in settings.items()
                    if key.startswith("profile_")})
    if options["mode"] not in MODES:
        raise ValueError(f"Unknown profile_mode={options['mode']!r}; choose {sorted(MODES)}.")
    if options["precision"] not in PRECISIONS:
        raise ValueError(f"Unknown profile_precision={options['precision']!r}; choose {sorted(PRECISIONS)}.")
    for key in ("t0", "eval_mode", "dry_run", "event_timing", "profiler_child", "overwrite"):
        if not isinstance(options[key], bool):
            raise ValueError(f"profile_{key} must be true or false.")
    for key in ("warmup_calls", "measured_calls", "input_count", "capture_calls", "ncu_launch_count",
                "power_blocks", "power_interval_ms", "power_max_calls"):
        value = options[key]
        minimum = 0 if key == "warmup_calls" else 1
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"profile_{key} must be an integer >= {minimum}.")
    for key in ("power_idle_seconds", "power_block_seconds"):
        if not isinstance(options[key], (int, float)) or isinstance(options[key], bool) or not math.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f"profile_{key} must be positive and finite.")
    for key in ("capture_iteration", "capture_step"):
        if options[key] is not None and (not isinstance(options[key], int) or isinstance(options[key], bool) or options[key] < 0):
            raise ValueError(f"profile_{key} must be a nonnegative integer or null.")
    return options
