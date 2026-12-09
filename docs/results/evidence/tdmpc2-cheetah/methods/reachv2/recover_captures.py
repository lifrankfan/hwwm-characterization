"""Retry selected timeline and calibration phases while preserving original captures."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def retry(target, argv, job_id):
    if target.exists():
        target.rename(target.with_name(f"{target.name}-before-{job_id}"))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_name(f"{target.name}-recovery-{job_id}.log").open("w") as log:
        try:
            result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=240)
            returncode = result.returncode
        except subprocess.TimeoutExpired:
            returncode = 124
    print(f"{target}: {returncode}", flush=True)
    return returncode == 0 or (target / "capture.sqlite").is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("device", choices=["a100", "a40"])
    parser.add_argument("phases", nargs="+", choices=["baseline", "candidate-scaling", "completion"])
    args = parser.parse_args()
    job_id = os.environ["SLURM_JOB_ID"]
    success = True
    for phase in args.phases:
        base = args.raw / phase / args.device
        entries = json.loads((base / "phases.json").read_text())
        for entry in entries:
            command = entry.get("command")
            if not command or entry.get("mode") not in {"nsys", "calibrate"}:
                continue
            target = Path(next(arg.split("=", 1)[1] for arg in command
                               if arg.startswith("+profile_output_dir=")))
            if not target.is_relative_to(base):
                raise ValueError(f"Capture path outside {base}: {target}")
            if entry["mode"] == "nsys" and (target / "capture.sqlite").is_file():
                continue
            success = retry(target, command, job_id) and success
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
