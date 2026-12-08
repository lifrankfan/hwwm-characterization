"""Separate, original-planner timing, memory, and diagnostic microbench passes."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping

from profiling.common import atomic_json, stats, write_csv
from profiling.runtime import (ProfileUnsupported, capture_state, configure_precision,
                               gpu_memory, restore_state, rss_bytes)


def _finite(value) -> bool:
    import torch
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, Mapping) or hasattr(value, "items"):
        return all(_finite(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(_finite(v) for v in value)
    return True


def _tensors(value, prefix="output") -> dict:
    import torch
    if isinstance(value, torch.Tensor):
        return {prefix: value.detach().clone()}
    if isinstance(value, Mapping) or hasattr(value, "items"):
        return {k: v for name, item in value.items() for k, v in _tensors(item, f"{prefix}.{name}").items()}
    if isinstance(value, (tuple, list)):
        return {k: v for i, item in enumerate(value) for k, v in _tensors(item, f"{prefix}.{i}").items()}
    return {}


def numerical_validation(ctx) -> dict:
    """Compare fixed-input model components against strict FP32 outside timing.

    Planner actions can diverge because elite/Q selection is stochastic and
    discontinuous. Their error is diagnostic; nonfinite module results fail the
    numerical preflight even if the original planner's nan_to_num masks them.
    """
    import torch
    original_state = capture_state(ctx.agent)
    chosen = ctx.options.get("precision", "strict_fp32")
    rows = []
    try:
        configure_precision("strict_fp32")
        with torch.no_grad():
            obs = ctx.observations[0].to(ctx.agent.device).unsqueeze(0)
            z = ctx.agent.model.encode(obs, None).repeat(ctx.cfg.num_samples, 1)
            actions, _ = ctx.agent.model.pi(z, None)
            fixtures = {
                "encode": lambda: ctx.agent.model.encode(obs, None),
                "dynamics": lambda: ctx.agent.model.next(z, actions, None),
                "reward_logits": lambda: ctx.agent.model.reward(z, actions, None),
                "policy": lambda: ctx.agent.model.pi(z, None),
                "terminal_q": lambda: ctx.agent.model.Q(z, actions, None, return_type="avg"),
            }
            for label, fn in fixtures.items():
                state = capture_state(ctx.agent)
                configure_precision("strict_fp32")
                reference = _tensors(fn())
                restore_state(ctx.agent, state)
                configure_precision(chosen)
                with ctx.autocast():
                    actual = _tensors(fn())
                for key, ref in reference.items():
                    current = actual[key]
                    finite = _finite(ref) and _finite(current)
                    delta = (current.float() - ref.float()).abs()
                    rows.append({"component": label, "tensor": key, "reference_dtype": str(ref.dtype),
                                 "actual_dtype": str(current.dtype), "shape": list(current.shape),
                                 "finite": finite, "max_abs_error": float(delta.max()) if finite else None,
                                 "rms_error": float(delta.square().mean().sqrt()) if finite else None,
                                 "max_rel_error_floor_1e_6": float((delta / ref.float().abs().clamp_min(1e-6)).max()) if finite else None})
            configure_precision("strict_fp32")
            restore_state(ctx.agent, original_state)
            reference_action = ctx.agent.act(ctx.observations[0], t0=ctx.options.get("t0", False),
                                            eval_mode=ctx.options.get("eval_mode", True), task=None)
            restore_state(ctx.agent, original_state)
            configure_precision(chosen)
            actual_action = ctx.call(0)
            action_error = float((actual_action.float()-reference_action.float()).abs().max())
        finite = all(row["finite"] for row in rows) and _finite(reference_action) and _finite(actual_action)
        report = {"status": "complete" if finite else "unsupported", "finite": finite,
                  "reference_precision": "strict_fp32", "tested_precision": chosen,
                  "components": rows, "planner_action_max_abs_error": action_error if math.isfinite(action_error) else None,
                  "interpretation": "Fixed-input module error/dtype diagnostics; no action-similarity or task-success claim. Nonfinite outputs reject this precision cohort.",
                  "compile": False}
        atomic_json(ctx.output_dir / "numerical_validation.json", report)
        ctx.metadata["numerical_validation"] = report
        if not finite:
            raise ProfileUnsupported("Nonfinite component or action output; see numerical_validation.json.")
        return report
    finally:
        configure_precision(chosen)
        restore_state(ctx.agent, original_state)
        torch.cuda.synchronize()


def run_clean(ctx) -> dict:
    """No profiler, hooks, event recording, validation, or IO inside clean calls."""
    import torch
    count = int(ctx.options.get("measured_calls", 100))
    rows, actions = [], []
    ctx.reset_measurement_state()
    block_cpu_start = time.process_time_ns()
    block_start = time.perf_counter_ns()
    for index in range(count):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        action = ctx.call(index)
        torch.cuda.synchronize()
        end = time.perf_counter_ns()
        # CPU outputs are tiny and held until after the measured block.
        actions.append(action)
        rows.append(_call_row(ctx, index, start, end, "clean_wall"))
    block_end = time.perf_counter_ns()
    block_cpu_end = time.process_time_ns()
    for row, action in zip(rows, actions):
        row["valid"] = _finite(action)
    clean_valid = all(r["valid"] for r in rows)
    write_csv(ctx.output_dir / "calls.csv", rows)
    event_rows = []
    if ctx.options.get("event_timing", False):
        ctx.reset_measurement_state()
        pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(count)]
        # Initialize event objects outside the measured calls.
        for start_event, end_event in pairs:
            start_event.record()
            end_event.record()
        torch.cuda.synchronize()
        for index, (start_event, end_event) in enumerate(pairs):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            start_event.record()
            action = ctx.call(index)
            end_event.record()
            torch.cuda.synchronize()
            end = time.perf_counter_ns()
            row = _call_row(ctx, index, start, end, "cuda_event")
            row.update(cuda_stream_elapsed_ms=start_event.elapsed_time(end_event), valid=_finite(action))
            event_rows.append(row)
        write_csv(ctx.output_dir / "cuda_event_calls.csv", event_rows)
    return {"status": "complete" if clean_valid else "failed", "reason": None if clean_valid else "Nonfinite measured action(s)",
            "measurement": "CUDA-synchronized wall time around ORIGINAL agent.act; simulator, setup, warmup, validation, IO excluded",
            "decision_wall_ms": stats([r["wall_ms"] for r in rows]),
            "cuda_stream_elapsed_ms": stats([r["cuda_stream_elapsed_ms"] for r in event_rows]) if event_rows else None,
            "event_pass_status": "complete" if event_rows else "not_requested",
            "stream_time_interpretation": "Separate intrusive pass; stream elapsed time includes host submission gaps and is not summed kernel time",
            "cpu_activity": {"process_cpu_ns": block_cpu_end-block_cpu_start, "block_wall_ns": block_end-block_start,
                             "core_equivalents": (block_cpu_end-block_cpu_start)/(block_end-block_start),
                             "scope": "entire measured-call loop including outside-timer synchronization and buffering"},
            "cpu_peak_rss_bytes": rss_bytes(), "cpu_rss_scope": "process_lifetime_high_water_mark",
            "boundary": "cpu_observation_to_cpu_action", "percentile_method": "nearest_rank",
            "calls_file": "calls.csv", "compile": False}


def _call_row(ctx, index, start, end, timing_pass):
    return {"run_id": ctx.metadata.get("run_id"), "config_id": ctx.metadata.get("config_id"),
            "cohort": "first_step" if ctx.options.get("t0", False) else "subsequent_step",
            "call_id": index, "input_id": index % len(ctx.observations),
            "t0": ctx.options.get("t0", False), "eval_mode": ctx.options.get("eval_mode", True),
            "precision": ctx.options.get("precision", "strict_fp32"), "compile": False,
            "start_ns": start, "end_ns": end, "clock_domain": "perf_counter_ns",
            "wall_ms": (end-start)/1e6, "decision_wall_ms": (end-start)/1e6,
            "cuda_stream_elapsed_ms": None, "timing_pass": timing_pass,
            "boundary": "cpu_observation_to_cpu_action", "valid": None}


def run_memory(ctx) -> dict:
    import torch
    count = int(ctx.options.get("measured_calls", 100))
    ctx.reset_measurement_state()
    torch.cuda.synchronize()
    baseline = gpu_memory()
    torch.cuda.reset_peak_memory_stats()
    actions = [ctx.call(index) for index in range(count)]
    torch.cuda.synchronize()
    block = {"calls": count, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
             "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    block["delta_allocated_bytes"] = block["peak_allocated_bytes"] - baseline["allocated_bytes"]
    block["delta_reserved_bytes"] = block["peak_reserved_bytes"] - baseline["reserved_bytes"]
    block["valid"] = all(_finite(action) for action in actions)
    report = {"status": "complete" if block["valid"] else "failed", "measurement_kind": "separate_memory_pass",
              "compile": False, "unit": "bytes", "baseline": baseline,
              "post_load": ctx.metadata["memory_post_load"], "post_warmup": ctx.metadata["memory_post_warmup"],
              "block": block, "reset_scope": "peak allocator counters reset immediately before block and separately before each call",
              "empty_cache_between_calls": False, "allocator_configuration": ctx.metadata.get("allocator_configuration"),
              "prepared_fixtures": "CPU input bank; model, optimizer objects, and planner state resident on device",
              "cpu_peak_rss_bytes": rss_bytes(), "cpu_rss_scope": "process_lifetime_high_water_mark"}
    atomic_json(ctx.output_dir / "memory.json", report)
    per_call = []
    ctx.reset_measurement_state()
    for index in range(count):
        torch.cuda.synchronize()
        before = gpu_memory()
        torch.cuda.reset_peak_memory_stats()
        action = ctx.call(index)
        torch.cuda.synchronize()
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        per_call.append({"call_id": index, "input_id": index % len(ctx.observations),
                         "baseline_allocated_bytes": before["allocated_bytes"], "baseline_reserved_bytes": before["reserved_bytes"],
                         "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
                         "delta_allocated_bytes": peak_allocated-before["allocated_bytes"],
                         "delta_reserved_bytes": peak_reserved-before["reserved_bytes"], "valid": _finite(action)})
    report["per_call"] = per_call
    if not all(r["valid"] for r in per_call):
        report["status"] = "failed"
    atomic_json(ctx.output_dir / "memory.json", report)
    write_csv(ctx.output_dir / "memory_calls.csv", per_call)
    return {"status": report["status"], "memory_file": "memory.json", "memory": report}


def run_microbench(ctx) -> dict:
    """The nine example labels are independent, overlapping diagnostics."""
    import torch
    cfg, model = ctx.cfg, ctx.agent.model
    count = int(ctx.options.get("measured_calls", 100))
    warmup = int(ctx.options.get("warmup_calls", 20))
    obs_cpu = ctx.observations[0]
    with torch.no_grad(), ctx.autocast():
        obs_gpu = obs_cpu.to(ctx.agent.device).unsqueeze(0)
        z_one = model.encode(obs_gpu, None)
        z = z_one.repeat(cfg.num_samples, 1)
        a, _ = model.pi(z, None)
        trajectory = a.unsqueeze(0).repeat(cfg.horizon, 1, 1).contiguous()
        fixture_hash = hashlib.sha256(obs_cpu.numpy().tobytes()).hexdigest()
        specs = [
            ("observation_h2d", "isolated_component", "observation", "cpu_observation_to_gpu_batch", [list(obs_cpu.shape)],
             lambda: obs_cpu.to(ctx.agent.device, non_blocking=True).unsqueeze(0)),
            ("encode_observation", "isolated_component", "observation", "device_module_only", [list(obs_gpu.shape)],
             lambda: model.encode(obs_gpu, None)),
            ("dynamics_step", "isolated_component", "rollout", "device_module_only", [list(z.shape), list(a.shape)],
             lambda: model.next(z, a, None)),
            ("reward_prediction", "isolated_component", "rollout", "device_module_only_logits_no_decode", [list(z.shape), list(a.shape)],
             lambda: model.reward(z, a, None)),
            ("policy_prior", "isolated_component", "terminal", "device_module_only", [list(z.shape)],
             lambda: model.pi(z, None)),
            ("terminal_value", "isolated_component", "terminal", "device_ensemble_and_decode_no_actor", [list(z.shape), list(a.shape)],
             lambda: model.Q(z, a, None, return_type="avg")),
            ("trajectory_scoring", "composite", "rollout_and_tail", "device_estimate_value", [list(z.shape), list(trajectory.shape)],
             lambda: ctx.agent._estimate_value(z, trajectory, None)),
            ("planning", "composite", "planner", "device_planner_only", [list(obs_gpu.shape)],
             lambda: ctx.agent.plan(obs_gpu, t0=ctx.options.get("t0", False), eval_mode=ctx.options.get("eval_mode", True), task=None)),
            ("end_to_end", "composite", "planner", "cpu_observation_to_cpu_action", [list(obs_cpu.shape)],
             lambda: ctx.call(0)),
        ]
        if cfg.num_pi_trajs:
            z_prior = z_one.repeat(cfg.num_pi_trajs, 1)
            a_prior, _ = model.pi(z_prior, None)
            specs.extend([
                ("dynamics_step", "isolated_component", "proposal", "device_module_only", [list(z_prior.shape), list(a_prior.shape)],
                 lambda: model.next(z_prior, a_prior, None)),
                ("policy_prior", "isolated_component", "proposal", "device_module_only", [list(z_prior.shape)],
                 lambda: model.pi(z_prior, None)),
            ])
        rows, raw_rows = [], []
        for label, kind, role, boundary, shapes, fn in specs:
            ctx.reset_measurement_state()
            for _ in range(warmup):
                result = fn()
            torch.cuda.synchronize()
            result = fn()
            torch.cuda.synchronize()
            finite = _finite(result)
            del result
            durations = []
            for index in range(count):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                result = fn()
                torch.cuda.synchronize()
                end = time.perf_counter_ns()
                duration = (end-start)/1e6
                durations.append(duration)
                raw_rows.append({"benchmark": label, "batch_role": role, "call_id": index,
                                 "wall_ms": duration, "boundary": boundary, "measurement_kind": kind,
                                 "compile": False})
                del result
            # Memory is collected separately from component timing, after
            # event-free warmup; reserved cache may reflect earlier components.
            baseline = gpu_memory()
            torch.cuda.reset_peak_memory_stats()
            result = fn()
            torch.cuda.synchronize()
            peak_allocated = torch.cuda.max_memory_allocated()
            peak_reserved = torch.cuda.max_memory_reserved()
            finite = finite and _finite(result)
            del result
            summary = stats(durations)
            row = {"benchmark": label, "benchmark_label": label, "measurement_kind": kind,
                   "batch_role": role, "boundary": boundary, "fixture_shapes": str(shapes),
                   "fixture_sha256": fixture_hash, "fixture_definition": "first real observation encoded; policy action repeated across horizon",
                   "t0": ctx.options.get("t0", False), "eval_mode": ctx.options.get("eval_mode", True),
                   "precision": ctx.options.get("precision", "strict_fp32"), "compile": False,
                   "status": "complete" if finite else "failed", "finite": finite,
                   "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
                   "delta_allocated_bytes": peak_allocated-baseline["allocated_bytes"],
                   "delta_reserved_bytes": peak_reserved-baseline["reserved_bytes"],
                   "allocator_scope": "shared prepared fixtures and cached reservations across components",
                   **{f"{key}_ms" if key not in ("count", "percentile_method") else key: value for key, value in summary.items()}}
            rows.append(row)
            write_csv(ctx.output_dir / "microbench.csv", rows)
            write_csv(ctx.output_dir / "microbench_calls.csv", raw_rows)
    return {"status": "complete" if all(r["finite"] for r in rows) else "failed", "microbench_file": "microbench.csv",
            "benchmarks": len(rows), "additive": False,
            "interpretation": "Independent overlapping component/composite benchmarks; never sum these timings or memory peaks."}
