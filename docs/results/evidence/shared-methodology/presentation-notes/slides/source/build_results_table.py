#!/usr/bin/env python3
"""Freeze the DINO-WM PushT sweep into one results table for the slide deck.

Every chart in build_deck.js reads only the JSON written here. Configurations
without a completed run are emitted with status "pending" and no numbers.
"""

import argparse
import json
import os
import statistics
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TZ", "America/Chicago")  # nvidia-smi and sacct use node-local time
import time

time.tzset()

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import analyze_dino_pusht_results as adr  # noqa: E402

SAMPLES = (100, 300, 600)
ITERATIONS = (5, 10, 30)
REPRESENTATIVE = (300, 30)  # released DINO-WM conf/planner/cem.yaml


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sweep-root",
        type=Path,
        default=HERE.parent / "results" / "dino_pusht_grid_22953166",
    )
    parser.add_argument("--output", type=Path, default=HERE / "results_table.json")
    return parser.parse_args()


def read_sacct(path):
    rows = {}
    if not path.exists():
        return rows
    lines = path.read_text().strip().splitlines()
    header = lines[0].split("|")
    for line in lines[1:]:
        row = dict(zip(header, line.split("|")))
        task = row["JobID"].split("_")[-1]
        rows[int(task)] = row
    return rows


def sacct_time(value):
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S").timestamp()
    except ValueError:
        return None


def waterfall(run_root, calls, sacct_row, script_wall_s):
    ns = lambda name: adr.read_ns(run_root / name)  # noqa: E731
    first = calls["first"]
    warm = [c for c in calls["all"] if c["phase"] == "warmup"]
    measured = [c for c in calls["all"] if c["phase"] == "measured"]
    job_start = sacct_time(sacct_row.get("Start", "")) if sacct_row else None
    job_end = sacct_time(sacct_row.get("End", "")) if sacct_row else None
    t = {
        "idle_before_start": ns("idle_before_start_ns.txt"),
        "idle_before_end": ns("idle_before_end_ns.txt"),
        "first_start": first["start_unix_ns"] / 1e9,
        "first_end": first["end_unix_ns"] / 1e9,
        "warm_start": warm[0]["start_unix_ns"] / 1e9,
        "measured_start": measured[0]["start_unix_ns"] / 1e9,
        "measured_end": measured[-1]["end_unix_ns"] / 1e9,
        "idle_after_start": ns("idle_after_start_ns.txt"),
        "idle_after_end": ns("idle_after_end_ns.txt"),
    }
    script_start = t["idle_after_end"] - script_wall_s
    start = job_start if job_start is not None else script_start
    segments = [
        ("Job launch + environment setup", start, t["idle_before_start"]),
        ("Idle power baseline", t["idle_before_start"], t["idle_before_end"]),
        ("Python start + model load", t["idle_before_end"], t["first_start"]),
        ("Cold first planning call", t["first_start"], t["first_end"]),
        ("2 warmup calls", t["warm_start"], t["measured_start"]),
        ("30 measured planning calls", t["measured_start"], t["measured_end"]),
        ("Serialize results + exit", t["measured_end"], t["idle_after_start"]),
        ("Idle power baseline (after)", t["idle_after_start"], t["idle_after_end"]),
    ]
    if job_end is not None:
        segments.append(("Job teardown", t["idle_after_end"], max(job_end, t["idle_after_end"])))
    return [
        {"label": label, "start_s": a - start, "duration_s": max(0.0, b - a)}
        for label, a, b in segments
    ]


def power_trace(run_root, call, idle_w):
    power = adr.read_power(run_root / "gpu_power.csv")
    start = call["start_unix_ns"] / 1e9
    end = call["end_unix_ns"] / 1e9
    pad = 2.0
    points = [
        {"t_s": round(p["time_s"] - start, 2), "power_w": p["power_w"], "util_pct": p["gpu_util_pct"]}
        for p in power
        if start - pad <= p["time_s"] <= end + pad
    ]
    return {"call_repeat": call["repeat"], "call_duration_s": end - start, "idle_w": idle_w, "points": points}


def main():
    args = parse_args()
    root = args.sweep_root
    sacct = read_sacct(root / "sacct.txt")
    configs = []
    meta = None
    for task, (s, i) in enumerate((s, i) for s in SAMPLES for i in ITERATIONS):
        cid = "samples_%d_iterations_%d" % (s, i)
        run_root = root / "22953166" / ("%d_%s" % (task, cid))
        row = sacct.get(task, {})
        entry = {
            "task": task,
            "config_id": cid,
            "samples": s,
            "iterations": i,
            "slurm_state": row.get("State", "UNKNOWN"),
            "slurm_elapsed_s": int(row["ElapsedRaw"]) if row.get("ElapsedRaw") else None,
            "node": row.get("NodeList"),
            "status": "pending",
        }
        analysis_path = run_root / "analysis" / "analysis.json"
        complete = (run_root / "idle_after_end_ns.txt").exists()
        if complete and not analysis_path.exists():
            os.system("%s %s --run-root %s > /dev/null" % (
                sys.executable, HERE.parent / "analyze_dino_pusht_results.py", run_root))
        if complete and analysis_path.exists():
            analysis = json.loads(analysis_path.read_text())
            c = analysis["configurations"][cid]
            meta = meta or analysis["metadata"]
            calls_all = adr.read_jsonl(run_root / "clean_sweep" / "dino_pusht_planner_calls.jsonl")
            measured = [x for x in calls_all if x["phase"] == "measured"]
            slurm_out = root / "slurm" / ("dino-pusht-grid-22953166_%d.out" % task)
            script_wall = None
            for line in slurm_out.read_text().splitlines():
                if line.startswith("JOB_SCRIPT_WALL_SECONDS="):
                    script_wall = float(line.split("=")[1])
            median_call = sorted(measured, key=lambda x: x["wall_ms"])[len(measured) // 2]
            entry.update(
                status=c["status"],
                slurm_job_id=analysis["metadata"]["slurm_job_id"],
                n=c["wall_ms"]["count"],
                cold_s=c["first_call"]["wall_ms"] / 1e3,
                median_s=c["wall_ms"]["median"] / 1e3,
                p95_s=c["wall_ms"]["p95"] / 1e3,
                p99_s=c["wall_ms"]["p99"] / 1e3,
                cuda_median_s=c["cuda_ms"]["median"] / 1e3,
                cpu_over_wall=c["process_cpu_ms"]["median"] / c["wall_ms"]["median"],
                gpu_alloc_gib=c["peak_cuda_allocated_bytes"] / 2 ** 30,
                gpu_reserved_gib=c["peak_cuda_reserved_bytes"] / 2 ** 30,
                cpu_rss_gib=c["max_rss_kib"] / 2 ** 20,
                idle_w=analysis["idle_power_w"],
                mean_power_w=c["average_power_w"]["median"],
                peak_power_w=c["peak_power_w"]["median"],
                gpu_util_pct=c["average_gpu_util_pct"]["median"],
                energy_j=c["energy_j"]["median"],
                dynamic_energy_j=c["dynamic_energy_j"]["median"],
                ms_per_candidate_iteration=c["wall_ms"]["median"] / (s * i),
                j_per_candidate_iteration=c["energy_j"]["median"] / (s * i),
                model_load_s=analysis["metadata"]["model_load_seconds"],
                script_wall_s=script_wall,
                waterfall=waterfall(
                    run_root,
                    {"first": c["first_call"], "all": calls_all},
                    row,
                    script_wall,
                ),
            )
            if (s, i) == REPRESENTATIVE:
                entry["power_trace"] = power_trace(run_root, median_call, analysis["idle_power_w"])
        configs.append(entry)

    ok = [c for c in configs if c["status"] == "ok"]
    # Least-squares fit through the origin: latency = k * samples * iterations.
    xs = [c["samples"] * c["iterations"] for c in ok]
    ys = [c["median_s"] for c in ok]
    k = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    mean_y = statistics.fmean(ys)
    r2 = 1 - sum((y - k * x) ** 2 for x, y in zip(xs, ys)) / sum((y - mean_y) ** 2 for y in ys)
    max_dev = max(abs(y - k * x) / (k * x) for x, y in zip(xs, ys))
    smi = (root / "22953166" / "0_samples_100_iterations_5" / "nvidia_smi_start.txt").read_text()
    driver = next(l.split(":")[1].strip() for l in smi.splitlines() if "Driver Version" in l)
    lscpu = (root / "22953166" / "0_samples_100_iterations_5" / "lscpu.txt").read_text()
    cpu_model = next(l.split(":", 1)[1].strip() for l in lscpu.splitlines() if l.startswith("Model name"))
    commits = {
        name: (root / "22953166" / "0_samples_100_iterations_5" / ("%s_commit.txt" % name)).read_text().strip()
        for name in ("repo", "dino_wm")
    }
    # Batch-1 world-model component timings from the 2026-10-05 characterization job.
    char_path = HERE.parent / "results" / "a100_2026-10-05" / "dino_wm_full_characterization.json"
    char = json.loads(char_path.read_text())
    wm_components = {
        "slurm_job_id": "22682137",
        "source": "results/raw/legacy/a100_2026-10-05/dino_wm_full_characterization.json",
        "allow_tf32": char["allow_tf32"],
        "history_frames": char["input"]["history_frames"],
        "horizon": char["input"]["native_horizon"],
        # model.rollout: 1 context encode, then horizon loop predicts + 1 final predict
        "predictor_calls_per_pass": char["input"]["native_horizon"] + 1,
        "mean_ms": {name: value["mean_ms"] for name, value in char["components"].items()},
        "repeats": {name: value["repeats"] for name, value in char["components"].items()},
    }
    table = {
        "wm_components": wm_components,
        "array_job_id": "22953166",
        "result_path": "results/raw/dino_wm/pusht/a100/2026-10-17/sweep_22953166",
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "representative": {"samples": REPRESENTATIVE[0], "iterations": REPRESENTATIVE[1]},
        "metadata": meta,
        "driver_version": driver,
        "cpu_model": cpu_model,
        "commits": commits,
        "fit": {"ms_per_candidate_iteration": k * 1e3, "r2": r2, "max_rel_dev": max_dev, "n_points": len(ok)},
        "configurations": configs,
    }
    args.output.write_text(json.dumps(table, indent=1) + "\n")
    print("wrote %s: %d/%d complete; k=%.3f ms, R2=%.5f, max dev %.1f%%" % (
        args.output, len(ok), len(configs), k * 1e3, r2, 100 * max_dev))
    for c in ok:
        print(c["config_id"], ["%s %.1f" % (w["label"][:14], w["duration_s"]) for w in c["waterfall"]])


if __name__ == "__main__":
    main()
