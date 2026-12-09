#!/usr/bin/env python3
"""Analyze DINO-WM PushT planner sweep latency, scaling, power, and energy."""

import argparse
import bisect
import csv
import json
import math
import statistics
from datetime import datetime
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    index = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def stats(values):
    values = [float(value) for value in values]
    if not values:
        return {}
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_timestamp(value):
    for form in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            parsed = datetime.strptime(value.strip(), form)
            # nvidia-smi emits local node time without a timezone. Cluster
            # analysis runs use the same local timezone as collection.
            return parsed.timestamp()
        except ValueError:
            continue
    raise ValueError("Unsupported nvidia-smi timestamp: %s" % value)


def read_power(path):
    samples = []
    with path.open(newline="") as handle:
        for row in csv.reader(handle):
            if len(row) < 10:
                continue
            try:
                samples.append(
                    {
                        "time_s": parse_timestamp(row[0]),
                        "power_w": float(row[9].strip()),
                        "gpu_util_pct": float(row[6].strip()),
                        "memory_util_pct": float(row[7].strip()),
                        "memory_mib": float(row[8].strip()),
                        "sm_clock_mhz": float(row[10].strip()),
                        "memory_clock_mhz": float(row[11].strip()),
                        "temperature_c": float(row[5].strip()),
                    }
                )
            except (ValueError, IndexError):
                continue
    samples.sort(key=lambda item: item["time_s"])
    return samples


def interpolate(points, timestamp, key):
    times = [point["time_s"] for point in points]
    location = bisect.bisect_left(times, timestamp)
    if location <= 0:
        return points[0][key]
    if location >= len(points):
        return points[-1][key]
    left = points[location - 1]
    right = points[location]
    span = right["time_s"] - left["time_s"]
    if span <= 0:
        return left[key]
    ratio = (timestamp - left["time_s"]) / span
    return left[key] + ratio * (right[key] - left[key])


def interval_points(points, start_s, end_s, key):
    selected = [(start_s, interpolate(points, start_s, key))]
    selected.extend(
        (point["time_s"], point[key])
        for point in points
        if start_s < point["time_s"] < end_s
    )
    selected.append((end_s, interpolate(points, end_s, key)))
    return selected


def integrate_power(points, start_s, end_s):
    if not points or end_s <= start_s:
        return None
    window = interval_points(points, start_s, end_s, "power_w")
    energy = 0.0
    for left, right in zip(window, window[1:]):
        duration = right[0] - left[0]
        energy += 0.5 * (left[1] + right[1]) * duration
    return energy


def average_in_window(points, start_s, end_s, key):
    values = [
        point[key] for point in points if start_s <= point["time_s"] <= end_s
    ]
    return statistics.fmean(values) if values else None


def read_ns(path):
    return int(path.read_text().strip()) / 1.0e9


def idle_power(run_root, power):
    windows = []
    for label in ("before", "after"):
        start = run_root / ("idle_%s_start_ns.txt" % label)
        end = run_root / ("idle_%s_end_ns.txt" % label)
        if start.exists() and end.exists():
            windows.append((read_ns(start), read_ns(end)))
    values = []
    for start, end in windows:
        values.extend(
            item["power_w"] for item in power if start <= item["time_s"] <= end
        )
    if values:
        return statistics.fmean(values), "dedicated idle windows"
    if power:
        return percentile([item["power_w"] for item in power], 0.05), (
            "estimated as run-wide p05 because dedicated idle windows were unavailable"
        )
    return None, "unavailable"


def human_bytes(value):
    if value is None:
        return "n/a"
    return "%.2f GiB" % (value / (1024.0 ** 3))


def main():
    args = parse_args()
    run_root = args.run_root
    output_dir = args.output or (run_root / "analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    sweep_path = run_root / "clean_sweep" / "dino_pusht_planner_sweep.json"
    calls_path = run_root / "clean_sweep" / "dino_pusht_planner_calls.jsonl"
    power_path = run_root / "gpu_power.csv"

    sweep = json.loads(sweep_path.read_text())
    calls = [item for item in read_jsonl(calls_path) if item["phase"] == "measured"]
    power = read_power(power_path) if power_path.exists() else []
    baseline_power_w, baseline_method = idle_power(run_root, power)
    by_config = {}
    for configuration in sweep["configurations"]:
        config_id = configuration["config_id"]
        matching = [item for item in calls if item["config_id"] == config_id]
        energies = []
        dynamic_energies = []
        average_powers = []
        peak_powers = []
        average_utils = []
        for call in matching:
            start_s = call["start_unix_ns"] / 1.0e9
            end_s = call["end_unix_ns"] / 1.0e9
            energy = integrate_power(power, start_s, end_s)
            if energy is None:
                continue
            duration = end_s - start_s
            energies.append(energy)
            average_powers.append(energy / duration)
            interval = [
                point for point in power if start_s <= point["time_s"] <= end_s
            ]
            if interval:
                peak_powers.append(max(point["power_w"] for point in interval))
                average_utils.append(
                    statistics.fmean(point["gpu_util_pct"] for point in interval)
                )
            if baseline_power_w is not None:
                dynamic_energies.append(max(0.0, energy - baseline_power_w * duration))

        samples = int(configuration["samples"])
        iterations = int(configuration["iterations"])
        by_config[config_id] = {
            **configuration,
            "measured_call_count": len(matching),
            "energy_j": stats(energies),
            "dynamic_energy_j": stats(dynamic_energies),
            "average_power_w": stats(average_powers),
            "peak_power_w": stats(peak_powers),
            "average_gpu_util_pct": stats(average_utils),
            "energy_per_candidate_iteration_j": stats(
                [value / (samples * iterations) for value in energies]
            ),
            "dynamic_energy_per_candidate_iteration_j": stats(
                [value / (samples * iterations) for value in dynamic_energies]
            ),
        }

    analysis = {
        "scope": sweep["scope"],
        "metadata": sweep["metadata"],
        "idle_power_w": baseline_power_w,
        "idle_power_method": baseline_method,
        "power_sampling_interval_nominal_ms": 100 if power else None,
        "power_sample_count": len(power),
        "configurations": by_config,
    }
    (output_dir / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")

    lines = [
        "# DINO-WM PushT clean sweep",
        "",
        "Scope: observation and goal observation to selected five-action chunk; simulator excluded.",
        "",
        "GPU: `%s`" % sweep["metadata"].get("gpu", "unknown"),
        "",
        "Idle power: `%s W` (%s)"
        % (
            "%.2f" % baseline_power_w if baseline_power_w is not None else "unavailable",
            baseline_method,
        ),
        "",
        "| Samples | Iterations | Status | Median wall | P95 wall | Median CUDA | Peak CUDA memory | Median energy | Median dynamic energy |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in by_config.values():
        if item.get("status") != "ok":
            lines.append(
                "| %d | %d | %s | n/a | n/a | n/a | n/a | n/a | n/a |"
                % (item["samples"], item["iterations"], item.get("status", "error"))
            )
            continue
        wall = item["wall_ms"]
        cuda = item["cuda_ms"]
        energy = item["energy_j"]
        dynamic = item["dynamic_energy_j"]
        lines.append(
            "| %d | %d | ok | %.3f ms | %.3f ms | %.3f ms | %s | %s | %s |"
            % (
                item["samples"],
                item["iterations"],
                wall["median"],
                wall["p95"],
                cuda["median"],
                human_bytes(item.get("peak_cuda_allocated_bytes")),
                "%.3f J" % energy["median"] if energy else "n/a",
                "%.3f J" % dynamic["median"] if dynamic else "n/a",
            )
        )
    lines.extend(
        [
            "",
            "Energy is integrated from 100 ms NVML samples. Stage-level conclusions require the intrusive NVTX/Nsight runs and must not be inferred solely from this table.",
            "",
        ]
    )
    (output_dir / "SUMMARY.md").write_text("\n".join(lines))
    print("ANALYSIS_JSON=%s" % (output_dir / "analysis.json"))
    print("SUMMARY_MD=%s" % (output_dir / "SUMMARY.md"))


if __name__ == "__main__":
    main()
