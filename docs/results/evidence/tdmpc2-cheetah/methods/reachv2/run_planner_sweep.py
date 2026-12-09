#!/usr/bin/env python3
"""Plan or execute sequential, resumable eager planner runs in an existing shell.

No scheduler commands are executed. Without --execute this is CPU-only planning.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from profiling.common import atomic_json, file_sha256, stable_hash, validate_settings

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("TDMPC2_ROOT", SCRIPT_DIR.parents[3] / "tdmpc2"))
BASELINE = {"task": "cheetah-run", "obs": "state", "model_size": 5, "seed": 1,
            "mpc": True, "episodic": False, "compile": False, "save_video": False,
            "horizon": 3, "iterations": 6, "num_samples": 512,
            "num_pi_trajs": 24, "num_elites": 64}


def preset_configurations(preset):
    base = dict(BASELINE, profile_precision="strict_fp32")
    presets = {
        "smoke": [base], "baseline": [base],
        "core": [dict(base, num_samples=n, iterations=i) for n in (128, 256, 512, 1024)
                 for i in (1, 3, 6, 12)],
        "horizon": [dict(base, horizon=h) for h in (1, 3, 5, 10)],
        "priors": [dict(base, num_pi_trajs=p) for p in (0, 24, 64)],
        "elites": [dict(base, num_elites=k) for k in (16, 32, 64, 128)],
        "precision": [dict(base, profile_precision=p) for p in
                      ("strict_fp32", "tf32", "bf16_autocast", "fp16_autocast")],
    }
    presets["roofline"] = [base] + [dict(base, **{key: value}) for key, values in
        [("num_samples", (128, 1024)), ("iterations", (1, 12)), ("horizon", (1, 10)),
         ("num_pi_trajs", (0, 64)), ("num_elites", (16, 128))] for value in values]
    presets["all"] = sum((presets[key] for key in ("core", "horizon", "priors", "elites", "precision")), [])
    if preset not in presets:
        raise ValueError(f"Unknown preset: {preset}")
    unique = {}
    for cfg in presets[preset]:
        unique.setdefault(stable_hash(cfg), cfg)
    return list(unique.values())


def parse_override(text):
    if "=" not in text:
        raise ValueError(f"Expected KEY=VALUE override, got {text!r}")
    key, value = text.split("=", 1)
    key = key.lstrip("+")
    if not key or any(c in key for c in ". /\\"):
        raise ValueError(f"Unsupported override key: {key!r}")
    try:
        value = json.loads(value)
    except json.JSONDecodeError:
        pass
    return key, value


def hydra_argument(key, value):
    prefix = "+" if key.startswith("profile_") else ""
    if value is None:
        rendered = "null"
    elif isinstance(value, bool):
        rendered = str(value).lower()
    elif isinstance(value, (int, float)):
        rendered = str(value)
    else:
        # Hydra parses these quotes; subprocess receives argv directly, never a shell.
        rendered = json.dumps(str(value))
    return prefix + key + "=" + rendered


def make_jobs(args):
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    bank = Path(args.input_bank).expanduser().resolve()
    if not checkpoint.is_file():
        raise ValueError(f"Checkpoint does not exist: {checkpoint}")
    modes = args.modes.split(",")
    accepted = {"validate", "clean", "memory", "stages", "microbench", "power", "nsys", "ncu"}
    if not modes or any(mode not in accepted for mode in modes):
        raise ValueError(f"--modes must be a comma-separated subset of {sorted(accepted)}")
    if "ncu" in modes and not args.capture_stage:
        raise ValueError("NCU requires --capture-stage from a prior Nsight Systems selection; whole-decision counters are not the default.")
    overrides = dict(parse_override(value) for value in args.override)
    forbidden = {"profile_mode", "profile_output_dir", "profile_input_bank", "profile_profiler_child",
                 "profile_dry_run", "checkpoint"}
    if forbidden.intersection(overrides):
        raise ValueError(f"Use named runner options instead of overriding {sorted(forbidden.intersection(overrides))}.")
    jobs = []
    seen = set()
    for cfg in preset_configurations(args.preset):
        cfg.update(checkpoint=str(checkpoint), profile_input_bank=str(bank),
                   profile_t0=args.t0, profile_eval_mode=not args.exploration,
                   profile_warmup_calls=args.warmup_calls if args.warmup_calls is not None else (2 if args.preset == "smoke" else 20),
                   profile_measured_calls=args.measured_calls if args.measured_calls is not None else (5 if args.preset == "smoke" else 100),
                   profile_capture_stage=args.capture_stage,
                   profile_capture_iteration=args.capture_iteration,
                   profile_capture_step=args.capture_step,
                   profile_capture_calls=args.capture_calls,
                   profile_ncu_kernel_regex=args.ncu_kernel_regex,
                   profile_ncu_launch_count=args.ncu_launch_count)
        cfg.update(overrides)
        validate_settings(cfg)
        for mode in modes:
            settings = dict(cfg, profile_mode=mode)
            identity = stable_hash(settings)
            if identity in seen:
                continue
            seen.add(identity)
            label = f"n{cfg['num_samples']}_i{cfg['iterations']}_h{cfg['horizon']}_p{cfg['num_pi_trajs']}_k{cfg['num_elites']}_{cfg['profile_precision']}"
            planned_output = Path(args.output).expanduser().resolve() / "runs" / (label + "_" + identity[:16]) / mode / "attempt_001" / "data"
            jobs.append({"job_id": identity[:16], "label": label, "mode": mode,
                         "output_dir": str(planned_output),
                         "settings": settings, "status": "pending", "attempts": []})
    return jobs


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def execute_job(job, args, output, deadline):
    attempt_number = len(job["attempts"]) + 1
    attempt_dir = output / "runs" / (job["label"] + "_" + job["job_id"]) / job["mode"] / f"attempt_{attempt_number:03d}"
    target = attempt_dir / "data"
    settings = dict(job["settings"], profile_output_dir=str(target))
    command = [sys.executable, str(SCRIPT_DIR / "profile_planner.py")]
    command += [hydra_argument(k, v) for k, v in settings.items()]
    command += ["hydra.run.dir=.", "hydra.output_subdir=null", "hydra/job_logging=disabled", "hydra/hydra_logging=disabled"]
    target.mkdir(parents=True, exist_ok=False)
    mode = job["mode"]
    options = {k[len("profile_"):]: v for k, v in settings.items() if k.startswith("profile_")}
    attempt = {"output_dir": str(target), "log_dir": str(attempt_dir), "status": "pending", "command": command,
               "start_utc": datetime.now(timezone.utc).isoformat()}
    job["attempts"].append(attempt)
    job["output_dir"] = str(target)
    job["status"] = "pending"
    try:
        if mode in {"nsys", "ncu"}:
            from profiling.profilers import build_profiler_command
            command = build_profiler_command(mode, command, target, options)
            attempt["command"] = command
        budget = min(args.per_job_minutes * 60, max(0.01, deadline - time.monotonic()))
        attempt["timeout_s"] = budget
        atomic_json(output / "manifest.json", args.manifest)
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", str(args.cpu_threads))
        env.setdefault("MKL_NUM_THREADS", str(args.cpu_threads))
        started = time.monotonic()
        with (attempt_dir / "stdout.log").open("w") as out, (attempt_dir / "stderr.log").open("w") as err:
            child = subprocess.Popen(command, cwd=SCRIPT_DIR, env=env, stdout=out, stderr=err, start_new_session=True)
            try:
                returncode = child.wait(timeout=budget)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise
        attempt.update(returncode=returncode, elapsed_s=time.monotonic() - started)
        summary = _read_json(target / "summary.json")
        status = summary.get("status", "failed")
        reason = summary.get("reason", "")
        if returncode and status == "complete":
            status, reason = "failed", f"Subprocess exited {returncode} despite a complete summary."
        if not summary:
            reason = f"Subprocess exited {returncode} without summary.json; inspect stderr.log."
        if mode in {"nsys", "ncu"} and returncode == 0:
            from profiling.profilers import export_profiler_artifacts
            exported = export_profiler_artifacts(mode, target, options)
            attempt["profiler_export"] = exported
            if exported.get("status") != "complete":
                status = exported.get("status", "unavailable")
                reason = exported.get("reason", "Profiler export was not complete.")
        attempt.update(status=status, reason=reason)
    except KeyboardInterrupt:
        attempt.update(status="failed", reason="Interrupted by user; raw artifacts preserved.")
        raise
    except subprocess.TimeoutExpired:
        attempt.update(status="failed", reason="Per-job or session budget expired; resume will use a new attempt directory.")
    except Exception as exc:
        status = "unavailable" if exc.__class__.__name__ == "ProfilerUnavailable" else "failed"
        attempt.update(status=status, reason=f"{type(exc).__name__}: {exc}")
    finally:
        attempt["end_utc"] = datetime.now(timezone.utc).isoformat()
        job["status"] = attempt["status"]
        job["reason"] = attempt.get("reason", "")
        atomic_json(output / "manifest.json", args.manifest)
    return job["status"]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=["smoke", "baseline", "core", "horizon", "priors", "elites", "precision", "roofline", "all"], default="smoke")
    p.add_argument("--modes", default="validate,clean,memory,stages,microbench")
    p.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT", str(REPO_ROOT / "checkpoints/cheetah-run-1.pt")))
    p.add_argument("--input-bank", default=os.environ.get("INPUT_BANK"), required="INPUT_BANK" not in os.environ)
    p.add_argument("--output", required=True, help="Study directory; use the same value with --resume.")
    p.add_argument("--execute", action="store_true", help="Run in this existing GPU allocation; otherwise only write/print the plan.")
    p.add_argument("--resume", action="store_true", help="Skip completed jobs; retry incomplete ones in new attempt directories.")
    p.add_argument("--max-minutes", type=float, default=50)
    p.add_argument("--per-job-minutes", type=float, default=15)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--warmup-calls", type=int)
    p.add_argument("--measured-calls", type=int)
    p.add_argument("--t0", action="store_true", help="Separate first-step cohort; default is warm-start carry.")
    p.add_argument("--exploration", action="store_true", help="Use eval_mode=false as a separate cohort.")
    p.add_argument("--capture-stage")
    p.add_argument("--capture-iteration", type=int)
    p.add_argument("--capture-step", type=int)
    p.add_argument("--capture-calls", type=int, default=1)
    p.add_argument("--ncu-kernel-regex")
    p.add_argument("--ncu-launch-count", type=int, default=200)
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--stop-on-error", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if not all(math.isfinite(v) and v > 0 for v in (args.max_minutes, args.per_job_minutes)) or args.cpu_threads < 1:
        raise ValueError("Time budgets and --cpu-threads must be positive.")
    jobs = make_jobs(args)
    output = Path(args.output).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    bank = Path(args.input_bank).expanduser().resolve()
    plan_signature = stable_hash([j["settings"] for j in jobs])
    previous = _read_json(output / "manifest.json")
    if previous:
        if not args.resume:
            raise ValueError("Output already contains a manifest. Use --resume or choose a new --output directory.")
        if previous.get("plan_signature") != plan_signature:
            raise ValueError("Resume settings differ from saved manifest; use the same settings or a new study directory.")
        if previous.get("checkpoint_sha256") != file_sha256(checkpoint):
            raise ValueError("Checkpoint changed since the original manifest.")
        if previous.get("input_bank_sha256") and (not bank.exists() or previous["input_bank_sha256"] != file_sha256(bank)):
            raise ValueError("Input bank changed since the original manifest.")
        manifest = previous
        jobs = manifest["jobs"]
        # A killed session leaves pending attempts; retain them and use a new attempt on retry.
        for job in jobs:
            for attempt in job.get("attempts", []):
                if attempt.get("status") == "pending":
                    attempt.update(status="failed", reason="Prior session ended before status finalization.")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Refusing to use a nonempty study directory without a matching manifest.")
        manifest = {"schema_version": 1, "run_id": output.name, "execution_mode": "eager",
                    "compile": False, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "plan_signature": plan_signature, "checkpoint_sha256": file_sha256(checkpoint),
                    "input_bank_sha256": file_sha256(bank) if bank.is_file() else None,
                    "input_bank_available": bank.is_file(), "jobs": jobs}
    if args.execute and not bank.is_file():
        raise ValueError("Input bank is missing. Run profile_planner.py +profile_mode=collect_inputs inside your allocation first.")
    if args.execute and manifest.get("input_bank_sha256") is None:
        manifest.update(input_bank_sha256=file_sha256(bank), input_bank_available=True)
    args.manifest = manifest
    atomic_json(output / "manifest.json", manifest)
    pending = [job for job in jobs if job["status"] != "complete"]
    print(f"{len(jobs)} jobs; {len(pending)} incomplete. compile=false. Manifest: {output / 'manifest.json'}")
    if not args.execute:
        print("Plan only: no GPU initialization, scheduler commands, or profiling subprocesses executed.")
        if not bank.is_file():
            print("Input bank is not yet available; collect it before --execute.")
        for job in pending:
            print(f"  {job['mode']:10} {job['label']} ({job['job_id']})")
        print("To execute this saved plan, repeat the command with --resume --execute inside your existing GPU shell.")
        return 0
    # Only the user-selected execution path queries CUDA; no GPU work on plan-only invocation.
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU visible. Enter your interactive allocation manually and activate the TD-MPC2 environment. No allocation will be started by this script.")
    deadline = time.monotonic() + args.max_minutes * 60
    try:
        for index, job in enumerate(pending, 1):
            if time.monotonic() >= deadline:
                print("Session budget reached; rerun with --resume in a later allocation.")
                break
            print(f"[{index}/{len(pending)}] {job['mode']} {job['label']}", flush=True)
            status = execute_job(job, args, output, deadline)
            print(f"  {status}: {job.get('reason', '')}", flush=True)
            if status != "complete" and args.stop_on_error:
                break
    except KeyboardInterrupt:
        print("Interrupted; manifest and partial artifacts saved.")
        return 130
    counts = {}
    for job in jobs:
        counts[job["status"]] = counts.get(job["status"], 0) + 1
    print(json.dumps(counts, sort_keys=True))
    return 0 if all(job["status"] == "complete" for job in jobs) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
