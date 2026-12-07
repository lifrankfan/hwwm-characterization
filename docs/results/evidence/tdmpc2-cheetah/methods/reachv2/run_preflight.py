"""Collect and validate the shared seed-1 Cheetah Run replay bank."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-bank", type=Path, required=True)
    args = parser.parse_args()
    harness = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable, str(harness / "profile_planner.py"), "task=cheetah-run",
        "model_size=5", "seed=1", "compile=false", "save_video=false",
        f"checkpoint={args.checkpoint.resolve()}",
        f"+profile_input_bank={args.input_bank.resolve()}",
        "hydra.run.dir=.", "hydra.output_subdir=null",
        "hydra/job_logging=disabled", "hydra/hydra_logging=disabled",
    ]
    tools = {}
    for name in ("nsys", "ncu"):
        executable = shutil.which(os.environ.get(f"{name.upper()}_BIN", name))
        if executable:
            version = subprocess.run([executable, "--version"], capture_output=True, text=True)
            tools[name] = {"path": executable, "version": version.stdout.strip(),
                           "returncode": version.returncode, "stderr": version.stderr.strip()}
        else:
            tools[name] = {"status": "unavailable"}
    (output / "environment.json").write_text(json.dumps({
        "python": sys.executable, "model_root": os.environ["TDMPC2_ROOT"],
        "checkpoint": str(args.checkpoint.resolve()),
        "input_bank": str(args.input_bank.resolve()), "tools": tools,
    }, indent=2))
    if not args.input_bank.exists():
        subprocess.run(command + [
            "+profile_mode=collect_inputs", "+profile_input_count=64",
            f"+profile_output_dir={output / 'collect'}",
        ], check=True)
    subprocess.run(command + [
        "+profile_mode=validate", "+profile_warmup_calls=2",
        f"+profile_output_dir={output / 'validate'}",
    ], check=True)


if __name__ == "__main__":
    main()
