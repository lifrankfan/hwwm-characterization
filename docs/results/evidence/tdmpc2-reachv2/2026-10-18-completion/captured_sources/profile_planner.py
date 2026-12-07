#!/usr/bin/env python3
"""Profile the uncompiled Reach planner inside an existing GPU allocation.

See profiling/README.md for input collection, smoke, sweep, and profiler commands.
The CPU-only path is +profile_dry_run=true and never initializes CUDA.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

TDMPC2_ROOT = Path(os.environ.get("TDMPC2_ROOT", Path(__file__).resolve().parents[3] / "tdmpc2")).resolve()
sys.path.insert(1, str(TDMPC2_ROOT / "tdmpc2"))

from profiling.common import PROFILE_DEFAULTS, atomic_json, to_plain, validate_settings
from profiling.runtime import (ProfileUnavailable, ProfileUnsupported, SCHEMA_VERSION,
                               build_runtime, collect_inputs, config_dict, dry_run,
                               original_path, resolve_cfg)


def _status_for_exception(exc):
    if isinstance(exc, ProfileUnsupported):
        return "unsupported"
    if isinstance(exc, (ProfileUnavailable, ImportError, ModuleNotFoundError)) or type(exc).__name__ == "ProfilerUnavailable":
        return "unavailable"
    if "outofmemory" in type(exc).__name__.lower() or "out of memory" in str(exc).lower():
        return "oom"
    return "failed"


def _profile_options(cfg):
    settings = config_dict(cfg)
    options = dict(PROFILE_DEFAULTS)
    options.update({key[len("profile_"):]: value for key, value in settings.items() if key.startswith("profile_")})
    validate_settings(settings)
    if options["mode"] == "dry_run":
        options["dry_run"] = True
    return options


def _output_directory(options):
    if options.get("output_dir"):
        return original_path(options["output_dir"])
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    root = Path(__file__).resolve().parents[1]
    return root / "benchmark_results/tdmpc2_characterization" / f"{timestamp}-{options['mode']}-{os.getpid()}"


def _prepare_output(path, options):
    # A parent profiler owns the directory and hands it to exactly one child.
    occupied = path.exists() and any(path.iterdir())
    if occupied and not options.get("profiler_child", False):
        if not options.get("overwrite", False):
            raise FileExistsError(f"Output directory is not empty: {path}. Choose a new profile_output_dir, or explicitly use +profile_overwrite=true for a rerun.")
    path.mkdir(parents=True, exist_ok=True)


def _launch_profiler(cfg, output_dir, options):
    from profiling.profilers import build_profiler_command, export_profiler_artifacts
    # Resolve and check checkpoint/fixture metadata before launching a process.
    dry_run(cfg, output_dir, options)
    python_command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    # Make the parent-selected timestamped directory explicit for its child.
    if not any(arg.lstrip("+").startswith("profile_output_dir=") for arg in python_command):
        python_command.append(f"+profile_output_dir={output_dir}")
    command = build_profiler_command(options["mode"], python_command, output_dir, options)
    print("Profiler command:", shlex.join(command), flush=True)
    with (output_dir / "profiler_stdout.log").open("w") as stdout, (output_dir / "profiler_stderr.log").open("w") as stderr:
        result = subprocess.run(command, stdout=stdout, stderr=stderr)
    exported = export_profiler_artifacts(options["mode"], output_dir, options)
    import json
    summary_path = output_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if result.returncode or summary.get("status") != "complete":
        summary.update(status=summary.get("status") if summary.get("status") in {"failed", "oom", "unsupported", "unavailable"} else "failed",
                       reason=summary.get("reason") or f"Profiler subprocess exited {result.returncode}; see profiler_stderr.log.")
    summary["profiler_export"] = exported
    summary["profiler_returncode"] = result.returncode
    summary["profiler_command"] = command
    if summary.get("status") == "complete" and exported.get("status") != "complete":
        summary.update(status=exported.get("status", "unavailable"),
                       reason=exported.get("reason", "Profiler capture completed but exports are unavailable; see export diagnostics."))
    return summary


def execute(cfg):
    """Callable entry point; return an exit code and preserve explicit status."""
    output_dir = None
    options = dict(PROFILE_DEFAULTS)
    metadata = {}
    try:
        # This check occurs before importing torch or constructing an agent.
        options = _profile_options(cfg)
        output_dir = _output_directory(options)
        _prepare_output(output_dir, options)
        metadata = {"schema_version": SCHEMA_VERSION, "status": "pending", "mode": options["mode"],
                    "compile": False, "execution_mode": "eager", "profile_options": options,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(), "launch_command": list(sys.argv)}
        atomic_json(output_dir / "summary.json", metadata)
        if options.get("dry_run"):
            result = dry_run(cfg, output_dir, options)
        elif options["mode"] == "collect_inputs":
            result = collect_inputs(cfg, output_dir, options)
        elif options["mode"] in {"nsys", "ncu"} and not options.get("profiler_child"):
            result = _launch_profiler(cfg, output_dir, options)
        else:
            ctx = build_runtime(cfg, output_dir, options)
            if options["mode"] != "warmup":
                ctx.warmup()
            from profiling.collector import numerical_validation, run_clean, run_memory, run_microbench
            if options["mode"] != "warmup":
                numerical_validation(ctx)
            atomic_json(output_dir / "metadata.json", ctx.metadata)
            metadata.update(ctx.metadata)
            if options["mode"] in {"warmup", "boundaries", "census", "capacity", "quality", "optimization", "precision_diagnostics", "roofs", "optimized_power"}:
                from profiling import completion
                result = getattr(completion, "run_" + options["mode"])(ctx)
            elif options["mode"] in {"shapes", "calibrate"}:
                from profiling.extras import run_shapes, run_calibrate
                result = (run_shapes if options["mode"] == "shapes" else run_calibrate)(ctx)
            elif options["mode"] == "clean":
                result = run_clean(ctx)
            elif options["mode"] == "memory":
                result = run_memory(ctx)
            elif options["mode"] == "microbench":
                result = run_microbench(ctx)
            elif options["mode"] in {"stages", "validate"}:
                from profiling.stages import run_stages, run_validation
                result = (run_stages if options["mode"] == "stages" else run_validation)(ctx)
            elif options["mode"] == "power":
                from profiling.power import run_power
                result = run_power(ctx)
            elif options["mode"] in {"nsys", "ncu"}:
                from profiling.profilers import run_capture
                result = run_capture(ctx, options["mode"])
            else:
                raise ValueError(f"Unimplemented mode: {options['mode']}")
        summary = {**metadata, **result}
        # Result handlers may use status for a sub-operation. These invariants
        # always describe this study and cannot be overridden by an artifact.
        summary.update(schema_version=SCHEMA_VERSION, compile=False, execution_mode="eager", mode=options["mode"])
        atomic_json(output_dir / "summary.json", summary)
        print(f"{summary.get('status', 'failed')}: {output_dir / 'summary.json'}", flush=True)
        return 0 if summary.get("status") == "complete" else 1
    except Exception as exc:
        status = _status_for_exception(exc)
        # Configuration errors that occur before safe output reservation do
        # not write into an existing run directory.
        if output_dir is not None and metadata:
            atomic_json(output_dir / "summary.json", {**metadata, "status": status, "reason": str(exc),
                                                        "exception_type": type(exc).__name__})
            (output_dir / "error.log").write_text(traceback.format_exc())
        print(f"{status}: {exc}", file=sys.stderr, flush=True)
        return 1


def main():
    try:
        import hydra
    except ImportError:
        print("unavailable: hydra-core is missing. Activate the existing TD-MPC2 Python environment before running this script.", file=sys.stderr)
        return 1
    # The repository's training default selects submitit_local. This entry
    # point always executes locally in the user's existing interactive shell.
    if not any(arg.startswith("hydra/launcher=") for arg in sys.argv[1:]):
        sys.argv.append("hydra/launcher=basic")
    if not any(arg.startswith("hydra.job.chdir=") for arg in sys.argv[1:]):
        sys.argv.append("hydra.job.chdir=false")
    exit_code = 1

    @hydra.main(config_path=str(TDMPC2_ROOT / "tdmpc2"), config_name="config", version_base=None)
    def hydra_main(cfg):
        nonlocal exit_code
        exit_code = execute(cfg)

    hydra_main()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
