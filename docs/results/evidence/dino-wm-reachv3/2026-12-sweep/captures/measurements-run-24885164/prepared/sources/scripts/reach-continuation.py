#!/usr/bin/env python3
"""One bounded continuation: preserve pilot, diagnose, resume, and evaluate."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_JOB_GPUS"):
        raise RuntimeError("Run only within the explicitly allocated GPU job")
    start = time.monotonic()
    deadline = start + 570  # Leave 30 seconds before Slurm's ten-minute hard cap.
    out = ROOT / "outputs/reach-v3-continuation-v1"
    model = out / "model"
    cache = ROOT / "data/reach-v3-pilot-v1-features"
    source = ROOT / "outputs/reach-v3-pilot-v1/model"
    out.mkdir(parents=True, exist_ok=True)
    if model.exists():
        raise ValueError("Continuation model already exists; refusing an implicit repeat")
    shutil.copytree(source / "checkpoints", model / "checkpoints")
    shutil.copy2(source / "hydra.yaml", model / "hydra.yaml")
    shutil.copy2(source / "training-report.json", out / "original-training-report.json")
    results = {"job_id": os.environ["SLURM_JOB_ID"], "source": str(source),
               "hard_gpu_minutes_cap": 10, "stages": []}

    def run(label, command, seconds):
        available = min(seconds, deadline - time.monotonic())
        if available < 5:
            results["stages"].append({"stage": label, "status": "skipped_deadline"})
            return False
        tick = time.monotonic()
        print(json.dumps({"starting": label, "timeout_seconds": available}), flush=True)
        try:
            with (out / (label + ".log")).open("w") as log:
                process = subprocess.run([str(x) for x in command], cwd=ROOT,
                                         stdout=log, stderr=subprocess.STDOUT, timeout=available)
            status = "completed" if process.returncode == 0 else "failed"
            code = process.returncode
        except subprocess.TimeoutExpired:
            status, code = "timed_out", None
        results["stages"].append({"stage": label, "status": status, "exit_code": code,
                                  "wall_seconds": time.monotonic() - tick})
        results["wall_seconds"] = time.monotonic() - start
        (out / "workflow.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results["stages"][-1]), flush=True)
        return status == "completed"

    python = ROOT / ".venv/dino/bin/python"
    learn = ROOT / "scripts/reach-learn.py"
    best = model / "checkpoints/model_best.pth"
    diagnostics = [python, learn, "diagnose", "--cache", cache,
                   "--device", "cuda", "--threads", "4", "--validation-windows", "2"]
    if not run("diagnostics-before", diagnostics + ["--checkpoint", best, "--output", out / "diagnostics-before.json"], 60):
        raise RuntimeError("Pre-training diagnostics failed; inspect log before spending more GPU time")
    trained = run("training", [python, learn, "train", "--cache", cache, "--output", model,
                               "--device", "cuda", "--threads", "4", "--history", "3",
                               "--batch-size", "4", "--max-steps", "100000", "--train-seconds", "240",
                               "--save-every", "100", "--validation-windows", "2", "--resume"], 290)
    run("diagnostics-after", diagnostics + ["--checkpoint", best, "--output", out / "diagnostics-after.json",
                                           "--profile-kernels"], 60)
    for policy in ("expert", "random"):
        run(policy + "-baseline", [ROOT / "scripts/reach-v3.sh", "random-baseline",
                                   "--policy", policy, "--seed", "10000", "--episodes", "3",
                                   "--max-steps", "100", "--output", out / (policy + "-baseline.json")], 30)
    remaining = int(min(180, deadline - time.monotonic() - 15))
    if remaining >= 20:
        run("closed-loop-eval", [ROOT / "scripts/reach-gpu.sh", "plan", "--device", "cuda",
                                 "--checkpoint", best, "--seed", "10000", "--episodes", "3",
                                 "--max-steps", "100", "--samples", "16", "--topk", "4",
                                 "--iterations", "2", "--horizon", "5", "--threads", "4",
                                 "--profile-stages", "--wall-seconds", str(remaining - 30),
                                 "--output", out / "closed-loop-eval.json"], remaining)
    results["training_completed"] = trained
    results["wall_seconds"] = time.monotonic() - start
    (out / "workflow.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        # Always summarize available results, even if the login-node monitor
        # disconnects. This is a running-job accounting snapshot; the monitor
        # refreshes exact elapsed time after Slurm reaches a terminal state.
        try:
            subprocess.run([sys.executable, str(ROOT / 'scripts/report-reach-continuation.py')],
                           cwd=ROOT, timeout=15, check=False)
        except subprocess.TimeoutExpired:
            print('Accounting report timed out; raw results remain available.', flush=True)
