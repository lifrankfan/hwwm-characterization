"""GPU power sampling in a separate process and conservative block integration.

Nothing in this module allocates a GPU. run_power is invoked by the user inside
their existing allocation. Pure integration helpers also support CPU tests.
"""
from __future__ import annotations

import bisect
import csv
import math
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import subprocess
import time

from profiling.common import atomic_json, stats, write_csv

SAMPLE_FIELDS = ["timestamp_monotonic_ns", "query_start_ns", "query_end_ns", "power_W",
                 "gpu_uuid", "utilization_pct", "memory_used_MiB", "sm_clock_MHz",
                 "memory_clock_MHz", "temperature_C", "backend", "phase"]


def integrate_power(samples, start_ns, end_ns, max_gap_s=0.5):
    """Trapezoidal integral with bracketing samples; never extrapolate coverage."""
    if end_ns <= start_ns:
        raise ValueError("Power window must have positive duration.")
    points = sorted((int(s["timestamp_monotonic_ns"]), float(s["power_W"])) for s in samples)
    if len(points) < 2 or any(not math.isfinite(p) or p < 0 for _, p in points):
        raise ValueError("Need at least two finite nonnegative power samples.")
    times = [t for t, _ in points]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Power timestamps must be unique and increasing.")
    if start_ns < times[0] or end_ns > times[-1]:
        raise ValueError("Power samples do not bracket the entire measurement window.")
    lo = max(0, bisect.bisect_right(times, start_ns) - 1)
    hi = min(len(points) - 1, bisect.bisect_left(times, end_ns))
    relevant = points[lo:hi + 1]
    gaps = [(b[0] - a[0]) / 1e9 for a, b in zip(relevant, relevant[1:])]
    largest_gap = max(gaps, default=0.0)
    if largest_gap > max_gap_s:
        raise ValueError(f"Power sample gap {largest_gap:.3f}s exceeds limit {max_gap_s:.3f}s.")

    def interpolate(t):
        idx = bisect.bisect_left(times, t)
        if idx < len(times) and times[idx] == t:
            return points[idx][1]
        a, b = points[idx - 1], points[idx]
        return a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0])

    clipped = [(start_ns, interpolate(start_ns))]
    clipped.extend((t, p) for t, p in relevant if start_ns < t < end_ns)
    clipped.append((end_ns, interpolate(end_ns)))
    energy = sum((b[0] - a[0]) / 1e9 * (a[1] + b[1]) / 2
                 for a, b in zip(clipped, clipped[1:]))
    return {"energy_J": energy, "duration_s": (end_ns - start_ns) / 1e9,
            "sample_count": len(relevant), "max_gap_s": largest_gap}


def energy_per_call(total_j, idle_w, duration_s, calls):
    if not isinstance(calls, int) or calls <= 0:
        raise ValueError("Energy amortization requires a positive integer call count.")
    if any(not math.isfinite(float(v)) for v in (total_j, idle_w, duration_s)):
        raise ValueError("Energy inputs must be finite.")
    dynamic = total_j - idle_w * duration_s
    return {"total_energy_J": total_j, "above_idle_energy_J": dynamic,
            "energy_per_call_J": total_j / calls,
            "above_idle_per_call_J": dynamic / calls,
            "quality_flag": "negative_above_idle" if dynamic < 0 else "ok"}


def _number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _query_smi(uuid):
    fields = "uuid,power.draw,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu"
    result = subprocess.run(["nvidia-smi", "--id=" + uuid, "--query-gpu=" + fields,
                             "--format=csv,noheader,nounits"], capture_output=True,
                            text=True, timeout=5, check=True)
    values = next(csv.reader(result.stdout.strip().splitlines()))
    if len(values) != 7:
        raise RuntimeError("Unexpected nvidia-smi power CSV format.")
    values = [v.strip() for v in values]
    if values[0] != uuid:
        raise RuntimeError("Power sampler GPU UUID differs from workload GPU.")
    power = _number(values[1])
    if power is None:
        raise RuntimeError("GPU power.draw is unavailable.")
    return dict(zip(["gpu_uuid", "power_W", "utilization_pct", "memory_used_MiB",
                     "sm_clock_MHz", "memory_clock_MHz", "temperature_C"],
                    [values[0], power] + [_number(v) for v in values[2:]]))


def _sampler_worker(uuid, path, interval_s, stop_event, ready_queue):
    """Keep telemetry work out of the process launching inference kernels."""
    backend = "nvidia-smi"
    nvml = None
    try:
        try:
            import pynvml as nvml
            nvml.nvmlInit()
            handle = nvml.nvmlDeviceGetHandleByUUID(uuid.encode())
            # Probe power before selecting NVML; telemetry may be unsupported.
            nvml.nvmlDeviceGetPowerUsage(handle)
            backend = "nvml"
        except Exception:
            nvml = None

        def query():
            if nvml is None:
                return _query_smi(uuid)
            def optional(fn):
                try:
                    return fn()
                except Exception:
                    return None
            return {"gpu_uuid": uuid,
                    "power_W": nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0,
                    "utilization_pct": optional(lambda: nvml.nvmlDeviceGetUtilizationRates(handle).gpu),
                    "memory_used_MiB": optional(lambda: nvml.nvmlDeviceGetMemoryInfo(handle).used / 2**20),
                    "sm_clock_MHz": optional(lambda: nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM)),
                    "memory_clock_MHz": optional(lambda: nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_MEM)),
                    "temperature_C": optional(lambda: nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU))}

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SAMPLE_FIELDS)
            writer.writeheader()
            first = True
            while not stop_event.is_set():
                start = time.monotonic_ns()
                sample = query()
                end = time.monotonic_ns()
                sample.update(timestamp_monotonic_ns=(start + end) // 2,
                              query_start_ns=start, query_end_ns=end, backend=backend, phase="")
                writer.writerow(sample)
                f.flush()
                if first:
                    ready_queue.put({"status": "ready", "backend": backend})
                    first = False
                stop_event.wait(max(0.0, interval_s - (end - start) / 1e9))
    except Exception as exc:
        ready_queue.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
    finally:
        if nvml is not None:
            try:
                nvml.nvmlShutdown()
            except Exception:
                pass


def resolve_gpu_uuid(ctx):
    """Resolve the workload's actual GPU; never assume physical GPU index zero."""
    import torch
    candidate = getattr(torch.cuda.get_device_properties(ctx.agent.device), "uuid", None)
    if candidate:
        candidate = candidate.decode() if isinstance(candidate, bytes) else str(candidate)
        if candidate.startswith("GPU-"):
            return candidate
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                             "--format=csv,noheader,nounits"], capture_output=True,
                            text=True, timeout=5, check=True)
    candidates = set()
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) == 2 and row[0].strip() == str(os.getpid()):
            candidates.add(row[1].strip())
    if len(candidates) != 1:
        raise RuntimeError("Cannot identify exactly one workload GPU UUID for power sampling.")
    return candidates.pop()


def run_power(ctx):
    """Run original act() in sufficiently long blocks; called only on user GPU runs."""
    import torch
    options = ctx.options
    output = Path(ctx.output_dir)
    interval = float(options.get("power_interval_ms", 100)) / 1000
    idle_seconds = float(options.get("power_idle_seconds", 10))
    block_seconds = float(options.get("power_block_seconds", 10))
    blocks_count = int(options.get("power_blocks", 3))
    target_max = int(options.get("power_max_calls", 100000))
    max_gap = max(0.5, 5 * interval)
    try:
        uuid = resolve_gpu_uuid(ctx)
    except Exception as exc:
        reason = f"GPU identity/power telemetry unavailable: {exc}"
        atomic_json(output / "power_status.json", {"status": "unavailable", "reason": reason})
        return {"status": "unavailable", "energy_status": "unavailable", "reason": reason}

    context = mp.get_context("spawn")
    stop = context.Event()
    ready = context.Queue()
    sampler = context.Process(target=_sampler_worker,
                              args=(uuid, str(output / "power_samples.csv"), interval, stop, ready),
                              daemon=True)
    sampler.start()
    blocks = []
    windows = []
    backend = None
    try:
        message = ready.get(timeout=15)
        if message["status"] != "ready":
            raise RuntimeError(message.get("reason", "Power sampler failed."))
        backend = message["backend"]
        # Pilot deliberately precedes the idle baseline and all block boundaries.
        torch.cuda.synchronize()
        pilot_start = time.monotonic_ns()
        for i in range(10):
            ctx.call(i)
        torch.cuda.synchronize()
        pilot_per_call = (time.monotonic_ns() - pilot_start) / 1e9 / 10
        calls = max(1, math.ceil(block_seconds / max(pilot_per_call, 1e-9) * 1.1))
        if calls > target_max:
            raise RuntimeError(f"Power block requires about {calls} calls, exceeding profile_power_max_calls={target_max}.")
        idle_start = time.monotonic_ns()
        time.sleep(idle_seconds)
        idle_end = time.monotonic_ns()
        windows.append({"phase": "idle_before", "start_monotonic_ns": idle_start, "end_monotonic_ns": idle_end})
        call_offset = 0
        for block_id in range(blocks_count):
            if not sampler.is_alive():
                raise RuntimeError("Power sampler stopped during measurement.")
            torch.cuda.synchronize()
            start = time.monotonic_ns()
            for i in range(calls):
                ctx.call(call_offset + i)
            torch.cuda.synchronize()
            # Small isolated fixtures can accelerate after the short pilot.
            # Extend the actual workload, never pad a power window with idle.
            completed_calls = calls
            while (options.get("power_enforce_duration", False)
                   and (time.monotonic_ns() - start) / 1e9 < block_seconds):
                extra = min(target_max - completed_calls, max(1, calls // 20))
                if extra <= 0:
                    raise RuntimeError("Power duration target exceeds maximum call count.")
                for i in range(extra):
                    ctx.call(call_offset + completed_calls + i)
                completed_calls += extra
                torch.cuda.synchronize()
            calls = completed_calls
            end = time.monotonic_ns()
            duration = (end - start) / 1e9
            blocks.append({"block_id": block_id, "start_monotonic_ns": start,
                           "end_monotonic_ns": end, "call_count": calls, "duration_s": duration,
                           "status": "pending", "reason": "Awaiting post-workload idle baseline."})
            call_offset += calls
            write_csv(output / "energy_blocks.csv", blocks)
            if duration < block_seconds:
                # Keep the block, explicitly flag it below, and lengthen subsequent blocks.
                calls = min(target_max, math.ceil(calls * block_seconds / max(duration, 1e-9) * 1.1))
        idle_start = time.monotonic_ns()
        time.sleep(idle_seconds)
        idle_end = time.monotonic_ns()
        windows.append({"phase": "idle_after", "start_monotonic_ns": idle_start, "end_monotonic_ns": idle_end})
        # Get a sample after the final boundary; query midpoint uncertainty is preserved.
        time.sleep(max(0.5, interval * 3))
    except Exception as exc:
        reason = f"Power measurement unavailable: {type(exc).__name__}: {exc}"
        atomic_json(output / "power_status.json", {"status": "unavailable", "reason": reason,
                                                  "gpu_uuid": uuid, "backend": backend})
        return {"status": "unavailable", "energy_status": "unavailable", "reason": reason}
    finally:
        stop.set()
        sampler.join(timeout=7)
        if sampler.is_alive():
            sampler.terminate()
            sampler.join(timeout=2)
        atomic_json(output / "power_windows.json", {"idle_windows": windows,
                                                   "gpu_uuid": uuid, "backend": backend,
                                                   "clock": "monotonic_ns",
                                                   "sampling_interval_ms": interval * 1000})

    with (output / "power_samples.csv").open(newline="", encoding="utf-8") as f:
        samples = list(csv.DictReader(f))
    try:
        idle_results = [integrate_power(samples, w["start_monotonic_ns"], w["end_monotonic_ns"], max_gap)
                        for w in windows]
        idle_w = sum(r["energy_J"] for r in idle_results) / sum(r["duration_s"] for r in idle_results)
    except ValueError as exc:
        reason = f"Idle baseline coverage invalid: {exc}"
        atomic_json(output / "power_status.json", {"status": "unavailable", "reason": reason})
        return {"status": "unavailable", "energy_status": "unavailable", "reason": reason}
    for block in blocks:
        block["idle_W"] = idle_w
        try:
            result = integrate_power(samples, block["start_monotonic_ns"], block["end_monotonic_ns"], max_gap)
            block.update(energy_per_call(result["energy_J"], idle_w, block["duration_s"], block["call_count"]))
            block.update(sample_count=result["sample_count"], max_gap_s=result["max_gap_s"], status="complete", reason="")
            if block["duration_s"] < block_seconds:
                block.update(status="failed", reason="Block shorter than requested sensor-integration duration.")
        except ValueError as exc:
            block.update(status="unavailable", reason=str(exc))
    for sample in samples:
        timestamp = int(sample["timestamp_monotonic_ns"])
        sample["phase"] = "pilot_or_gap"
        for window in windows:
            if window["start_monotonic_ns"] <= timestamp <= window["end_monotonic_ns"]:
                sample["phase"] = window["phase"]
        for block in blocks:
            if block["start_monotonic_ns"] <= timestamp <= block["end_monotonic_ns"]:
                sample["phase"] = f"block_{block['block_id']}"
    write_csv(output / "power_samples.csv", samples, SAMPLE_FIELDS)
    write_csv(output / "energy_blocks.csv", blocks)
    valid = [block for block in blocks if block["status"] == "complete"]
    summary = {"status": "complete" if len(valid) == blocks_count else "unavailable",
               "energy_status": "complete" if len(valid) == blocks_count else "unavailable",
               "reason": "" if len(valid) == blocks_count else "Some power blocks failed coverage/duration validation; inspect energy_blocks.csv.",
               "energy_scope": "amortized_gpu_energy_per_call", "gpu_uuid": uuid,
               "power_backend": backend, "idle_baseline": "model_resident_before_and_after",
               "idle_W": idle_w, "blocks_requested": blocks_count, "blocks_valid": len(valid),
               "energy_per_call_J": stats(b["energy_per_call_J"] for b in valid),
               "above_idle_per_call_J": stats(b["above_idle_per_call_J"] for b in valid),
               "block_throughput_calls_s": stats(b["call_count"] / b["duration_s"] for b in valid),
               "power_sample_query_ms": stats((int(s["query_end_ns"]) - int(s["query_start_ns"])) / 1e6 for s in samples),
               "sensor_effective_resolution": "not_inferred_from_poll_interval"}
    atomic_json(output / "power_status.json", summary)
    return summary
