"""Installed-version discovery and bounded, user-initiated Nsight captures.

No GPU allocation or job submission is performed. Parent launchers wrap the
single-configuration script, whose child gates capture after exact warmup.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import os
import shutil
import subprocess
import time

from .common import atomic_json, write_csv


class ProfilerUnavailable(RuntimeError):
    pass


def profiler_executable(tool):
    default = tool
    if tool == "nsys" and Path("/usr/local/bin/nsys").is_file():
        default = "/usr/local/bin/nsys"
    return shutil.which(os.environ.get(f"{tool.upper()}_BIN", default))


def _query(argv, timeout=20):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return {"command": argv, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"command": argv, "returncode": None, "stdout": "", "stderr": str(exc)}


def discover_profiler(tool, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if tool not in ("nsys", "ncu"):
        raise ValueError("Profiler must be nsys or ncu")
    executable = profiler_executable(tool)
    if executable is None:
        info = {"tool": tool, "status": "unavailable", "reason": f"{tool} is not on PATH. Load the Nsight module in your existing GPU shell."}
        atomic_json(output_dir / "profiler_discovery.json", info)
        raise ProfilerUnavailable(info["reason"])
    version = _query([executable, "--version"])
    help_result = _query([executable, "profile", "--help"] if tool == "nsys" else [executable, "--help"])
    info = {"tool": tool, "executable": executable, "version": version,
            "help": help_result, "status": "complete"}
    if tool == "ncu":
        info["sections"] = _query([executable, "--list-sections"])
        info["metrics"] = _query([executable, "--query-metrics"])
    atomic_json(output_dir / "profiler_discovery.json", info)
    if help_result["returncode"] != 0:
        raise ProfilerUnavailable(f"Could not inspect {tool} options; see profiler_discovery.json")
    return info


def build_profiler_command(tool, python_command, output_dir, options):
    """Return argv and save discovery/setup; never launch the workload here."""
    output_dir = Path(output_dir)
    if not any(arg.lstrip("+") == "compile=false" for arg in python_command):
        raise ValueError("Every profiler child command must explicitly contain compile=false")
    if any(arg.lstrip("+") == "compile=true" for arg in python_command):
        raise ValueError("Compiled profiling is forbidden")
    child = [str(arg) for arg in python_command if not str(arg).lstrip("+").startswith("profile_profiler_child=")]
    child.append("+profile_profiler_child=true")
    info = discover_profiler(tool, output_dir)
    exe = info["executable"]
    help_text = info["help"]["stdout"] + info["help"]["stderr"]
    required = ["--capture-range"] if tool == "nsys" else ["--profile-from-start", "--nvtx-include", "--launch-count"]
    missing = [flag for flag in required if flag not in help_text]
    if missing:
        raise ProfilerUnavailable(f"Installed {tool} lacks required gated/bounded flags: {missing}")
    setup = {"tool": tool, "compile": False, "execution_mode": "eager", "options": options,
             "status": "pending", "capture_scope": "post_warmup_cudaProfilerStart_Stop",
             "raw_prefix": str(output_dir / "capture")}
    if tool == "nsys":
        traces = ["cuda", "nvtx", "osrt"]
        for optional in ("cublas", "cudnn"):
            if optional in help_text:
                traces.append(optional)
        argv = [exe, "profile", "--output", str(output_dir / "capture"),
                "--trace=" + ",".join(traces), "--capture-range=cudaProfilerApi"]
        if "--capture-range-end" in help_text:
            argv.append("--capture-range-end=stop")
        # These are timeline-only defaults; user can enable OS sampling in a
        # separate manual capture if permitted by this cluster.
        for flag in ("--sample", "--cpuctxsw"):
            if flag in help_text:
                argv.append(flag + "=none")
        setup["cpu_sampling"] = "disabled; CUDA runtime/NVTX trace remains available"
        setup["traces"] = traces
    else:
        stage = options.get("capture_stage")
        if not stage or not re.fullmatch(r"[a-z_]+", str(stage)):
            raise ValueError("NCU requires +profile_capture_stage=<leaf_stage_id> from the Nsight Systems selection report; choose one bounded stage at a time")
        count = int(options.get("ncu_launch_count", 200))
        if not 1 <= count <= 10000:
            raise ValueError("profile_ncu_launch_count must be between 1 and 10000")
        sections_text = info["sections"]["stdout"] + info["sections"]["stderr"]
        candidates = ["SpeedOfLight", "SpeedOfLight_RooflineChart", "Occupancy",
                      "MemoryWorkloadAnalysis", "ComputeWorkloadAnalysis", "WarpStateStats"]
        sections = [s for s in candidates if re.search(r"\b" + re.escape(s) + r"\b", sections_text)]
        if not sections:
            raise ProfilerUnavailable("No requested NCU sections discovered; inspect profiler_discovery.json")
        argv = [exe, "--export", str(output_dir / "capture"), "--profile-from-start", "off",
                "--nvtx", "--nvtx-include", f"tdmpc2.stage.{stage}/", "--launch-count", str(count)]
        if options.get("ncu_metrics"):
            argv += ["--metrics", options["ncu_metrics"]]
            sections = []
        else:
            for section in sections:
                argv += ["--section", section]
        for flag, value in (("--replay-mode", "kernel"), ("--cache-control", "all"), ("--clock-control", "none")):
            if flag in help_text:
                argv += [flag, value]
        if options.get("ncu_kernel_regex"):
            if "--kernel-name" not in help_text:
                raise ProfilerUnavailable("Installed NCU lacks --kernel-name filtering")
            argv += ["--kernel-name", "regex:" + str(options["ncu_kernel_regex"])]
        setup.update({"sections": sections, "missing_sections": [s for s in candidates if s not in sections],
                      "stage_id": stage, "iteration": options.get("capture_iteration"),
                      "step": options.get("capture_step"), "launch_count_limit": count,
                      "replay_mode": "kernel", "cache_control": "all", "clock_control": "none",
                      "counter_semantics": "Measured counter subset only; original-run time/energy require clean/nsys artifacts. Tensor/scalar FLOP paths must be derived from supported architecture-specific metrics.",
                      "coverage_status": "pending_nsys_correspondence; no claimed 95% coverage"})
    argv += child
    setup["command"] = argv
    atomic_json(output_dir / "profiler_setup.json", setup)
    return argv


def export_profiler_artifacts(tool, output_dir, options=None):
    """Export completed raw reports, preserving diagnostics and partial failures."""
    output_dir = Path(output_dir)
    executable = profiler_executable(tool)
    if not executable:
        return {"status": "unavailable", "reason": f"{tool} unavailable for export"}
    reports, operations = [], []
    if tool == "nsys":
        reports = sorted(output_dir.glob("*.nsys-rep"))
        if reports:
            operations.append(("nsys_export", [executable, "export", "--type", "sqlite", "--output", str(output_dir / "capture.sqlite"), str(reports[0])]))
            # SQLite is the authoritative lossless record for launch correlation;
            # stats are convenient raw summaries, never stage attribution.
            operations.append(("nsys_kernel_stats", [executable, "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv", str(output_dir / "capture.sqlite")]))
            operations.append(("nsys_api_stats", [executable, "stats", "--report", "cuda_api_sum", "--format", "csv", str(output_dir / "capture.sqlite")]))
            operations.append(("nsys_copy_stats", [executable, "stats", "--report", "cuda_gpu_mem_time_sum", "--format", "csv", str(output_dir / "capture.sqlite")]))
    elif tool == "ncu":
        reports = sorted(output_dir.glob("*.ncu-rep"))
        if reports:
            operations.append(("ncu_raw", [executable, "--import", str(reports[0]), "--page", "raw", "--csv"]))
    else:
        raise ValueError("Profiler must be nsys or ncu")
    results = []
    for name, argv in operations:
        record = _query(argv, timeout=60)
        (output_dir / (name + ".csv")).write_text(record.pop("stdout"))
        (output_dir / (name + ".stderr.log")).write_text(record["stderr"])
        results.append(record)
    status = "complete" if reports and all(r["returncode"] == 0 for r in results) else "unavailable"
    result = {"status": status, "raw_reports": [str(p) for p in reports], "operations": results,
              "reason": None if status == "complete" else "No raw report or an export failed; inspect profiler diagnostics. Raw artifacts are preserved.",
              "roofline_status": "pending_counter_import_and_nsys_matching" if tool == "ncu" else "not_collected_by_nsys"}
    atomic_json(output_dir / "profiler_exports.json", result)
    return result


def run_capture(ctx, tool):
    """Child-side warmed workload; parent launcher supplies Nsight injection."""
    import torch
    from .stages import (STAGE_GROUPS, StageRecorder, stage_capacity, staged_act,
                         validate_equivalence)
    if not ctx.options.get("profiler_child", False):
        raise RuntimeError("Profiler capture requires the parent launcher; missing profile_profiler_child=true")
    if tool not in ("nsys", "ncu"):
        raise ValueError("Unknown profiler capture tool")
    if ctx.agent.cfg.compile:
        raise ValueError("Profiler captures require compile=false")
    stage = ctx.options.get("capture_stage")
    if stage is not None and stage not in STAGE_GROUPS:
        raise ValueError(f"Unknown capture_stage {stage!r}; choose {sorted(STAGE_GROUPS)}")
    if tool == "ncu" and stage is None:
        raise ValueError("NCU requires an explicit capture_stage")
    for key, limit in (("capture_iteration", ctx.agent.cfg.iterations), ("capture_step", ctx.agent.cfg.horizon)):
        value = ctx.options.get(key)
        if value is not None and not 0 <= value < limit:
            raise ValueError(f"{key} must be less than the effective dimension {limit}")
    check = validate_equivalence(ctx.agent, ctx.observations[0],
        t0=ctx.options.get("t0", False), eval_mode=ctx.options.get("eval_mode", True),
        autocast=ctx.autocast)
    atomic_json(ctx.output_dir / "capture_validation.json", check)
    if check["status"] != "complete":
        raise RuntimeError("Capture refused because staged planner equivalence failed")
    recorder = StageRecorder(ctx.agent.device, capacity=stage_capacity(ctx.agent.cfg),
        events=False, nvtx=True, selected_iteration=ctx.options.get("capture_iteration"),
        selected_step=ctx.options.get("capture_step"))
    count = int(ctx.options.get("capture_calls", 1))
    if not 1 <= count <= 10:
        raise ValueError("Short profiler captures require 1 <= profile_capture_calls <= 10")
    calls, leaves = [], []
    torch.cuda.synchronize(ctx.agent.device)
    torch.cuda.profiler.start()
    try:
        for index in range(count):
            recorder.reset(index)
            start = time.perf_counter_ns()
            with ctx.autocast():
                staged_act(ctx.agent, ctx.observations[index % len(ctx.observations)], recorder,
                    t0=ctx.options.get("t0", False), eval_mode=ctx.options.get("eval_mode", True))
            torch.cuda.synchronize(ctx.agent.device)
            calls.append({"call_id": index, "profiler_wall_ms": (time.perf_counter_ns() - start) / 1e6,
                          "measurement_kind": "profiler_perturbed_not_clean_latency"})
            leaves.extend(recorder.finish())
    finally:
        torch.cuda.profiler.stop()
    write_csv(ctx.output_dir / "capture_calls.csv", calls)
    write_csv(ctx.output_dir / "capture_stages.csv", leaves)
    summary = {"status": "complete", "tool": tool, "compile": False, "execution_mode": "eager",
               "calls": count, "capture_stage": stage,
               "capture_iteration": ctx.options.get("capture_iteration"), "capture_step": ctx.options.get("capture_step"),
               "q_instrumentation": "unsplit terminal_q includes original full Q and return assembly",
               "roofline_status": "pending_export_matching_and_counter_validation",
               "raw_report_status": "parent_profiler_finalizes_after_child_exits",
               "nvtx_matching": "Join GPU correlationId to CUDA launch globalTid/start; choose deepest enclosing CPU NVTX leaf. Never compare GPU timestamps directly to host ranges."}
    atomic_json(ctx.output_dir / "capture_summary.json", summary)
    return summary
