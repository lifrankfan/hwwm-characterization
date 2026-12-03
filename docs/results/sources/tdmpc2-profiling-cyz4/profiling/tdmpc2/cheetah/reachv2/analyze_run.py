"""Generate the Cheetah Run reports and run-wide Slurm accounting."""

import argparse
from collections import Counter
import csv
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import sys

from profiling.analysis import read_csv, read_json
from profiling.common import atomic_json, write_csv


HARNESS = Path(__file__).resolve().parent
ROOT = HARNESS.parents[3]
PHASES = {
    "baseline": ("summarize_study.py", {"baseline", "recovery-baseline"}),
    "candidate-scaling": ("analyze_candidates.py", {"candidate-scaling", "recovery-candidate"}),
    "completion": ("analyze_completion.py", {"completion", "supplement", "recovery-completion"}),
}


def validate_handoff(raw, reports, jobs):
    checks = {}

    def block_counts(path, configuration_fields, expected_calls):
        table = read_csv(path)
        return Counter(tuple(row[field] for field in configuration_fields)
                       for row in table if int(row.get("calls", row.get("count", 0))) == expected_calls)

    devices = ("a100", "a40")
    baseline = block_counts(reports / "baseline/latency_blocks.csv", ("device",), 100)
    checks["baseline_clean_blocks"] = baseline == {(device,): 3 for device in devices}
    candidates = block_counts(reports / "candidate-scaling/latency_blocks.csv",
                              ("device", "num_samples"), 100)
    checks["candidate_clean_blocks"] = candidates == {
        (device, str(n)): 3 for device in devices for n in (256, 512, 1024)
    }
    completion = block_counts(reports / "completion/latency_blocks.csv",
                              ("device", "variant", "iterations"), 100)
    checks["completion_clean_blocks"] = completion == {
        (device, variant, str(iterations)): 3 for device in devices
        for variant, iterations in (("strict_fp32", 3), ("strict_fp32", 6),
                                    ("strict_fp32", 12), ("inference_mode", 6))
    }
    energy = read_csv(reports / "stage-energy/stage_energy.csv")
    energy_blocks = Counter(row["group_id"] for row in energy if row["status"] == "complete")
    checks["a40_stage_energy_blocks"] = len(energy_blocks) == 7 and set(energy_blocks.values()) == {3}
    figures = reports / "completion"
    checks["completion_png_pdf_pairs"] = all(
        len(list(figures.glob(f"figure{number:02d}_*.{extension}"))) == 1
        for number in (1, 2, 3, 4, 5, 6, 7, 8, 10) for extension in ("png", "pdf")
    )
    for phase in ("candidate-scaling", "completion"):
        validation = read_json(reports / phase / "validation.json", [])
        checks[f"{phase}_validation"] = bool(validation) and all(row["passed"] for row in validation)
    for job, (phase, _) in jobs.items():
        for log in (raw / "logs").glob(f"*-{job}.out"):
            target_phase = {
                "supplement": "completion", "recovery-baseline": "baseline",
                "recovery-candidate": "candidate-scaling", "recovery-completion": "completion",
            }.get(phase, phase)
            target = reports / target_phase
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log, target / log.name)
    atomic_json(reports / "handoff_validation.json", {
        "status": "complete" if all(checks.values()) else "review",
        "checks": checks,
    })
    if not all(checks.values()):
        sys.exit("Review the incomplete checks in handoff_validation.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--phase", choices=[*PHASES, "accounting"])
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.run_id):
        parser.error("invalid run ID")
    raw = ROOT / "results/tdmpc2/cheetah" / args.run_id
    reports = ROOT / "experiments/tdmpc2/cheetah" / args.run_id
    reports.mkdir(parents=True, exist_ok=True)
    jobs = {job: (phase, device) for phase, device, job in csv.reader(
        (raw / "jobs.tsv").read_text().splitlines(), delimiter="\t"
    )}
    if args.phase in (None, "accounting"):
        accounting = subprocess.run([
            "sacct", "-j", ",".join(jobs), "--allocations", "--parsable2",
            "--format=JobID,Partition,State,ElapsedRaw,AllocTRES,Start,End",
        ], check=True, capture_output=True, text=True).stdout
        (reports / "sacct.psv").write_text(accounting)
        balances = subprocess.run(["/sw/user/scripts/accounts"], check=True,
                                  capture_output=True, text=True).stdout
        (reports / "accounts-after.txt").write_text(balances)
        rows = []
        for row in csv.DictReader(accounting.splitlines(), delimiter="|"):
            phase, device = jobs[row["JobID"]]
            tres = dict(item.split("=", 1) for item in row["AllocTRES"].split(",") if "=" in item)
            elapsed = int(row["ElapsedRaw"])
            rows.append(dict(phase=phase, device=device, **row,
                             physical_gpu_hours=elapsed * int(tres.get("gres/gpu", 0)) / 3600,
                             account_hours=elapsed * float(tres.get("billing", 0)) / 3_600_000))
        write_csv(reports / "budget.csv", rows)
        (reports / "environment.json").write_text(json.dumps(
            json.loads((raw / "environment.json").read_text()), indent=2
        ))
    environment = json.loads((raw / "environment.json").read_text())
    tool_paths = {name.upper() + "_BIN": details["path"]
                  for name, details in environment["tools"].items() if "path" in details}
    for phase, (script, job_phases) in PHASES.items():
        if args.phase not in (None, phase):
            continue
        phase_jobs = ",".join(job for job, (kind, _) in jobs.items() if kind in job_phases)
        command = [sys.executable, str(HARNESS / script), "--raw", str(raw / phase),
                   "--output", str(reports / phase), "--jobs", phase_jobs]
        if phase == "baseline":
            command += ["--environment", str(raw / "environment.json")]
        subprocess.run(command, check=True, env={**os.environ, **tool_paths})
    if args.phase is None:
        validate_handoff(raw, reports, jobs)


if __name__ == "__main__":
    main()
