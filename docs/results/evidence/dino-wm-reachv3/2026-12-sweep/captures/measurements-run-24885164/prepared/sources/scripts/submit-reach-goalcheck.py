#!/usr/bin/env python3
"""Single recheck only if accounting leaves two minutes in the same allowance."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    out = ROOT / 'outputs/reach-v3-continuation-v1/goalcheck'
    ledger = out / 'submissions.jsonl'
    command = ['sbatch', '--parsable', '--export=ALL', '--account=bikd-delta-gpu',
               '--partition=gpuA100x4,gpuA40x4', '--nodes=1', '--ntasks=1', '--cpus-per-task=4',
               '--mem=24G', '--gpus-per-node=1', '--time=00:02:00', '--job-name=reach-goalcheck',
               '--chdir=' + str(ROOT), '--output=' + str(ROOT / 'logs/slurm/reach-goalcheck-%j.out'),
               str(ROOT / 'scripts/reach-goalcheck-job.sh')]
    print(shlex.join(command), flush=True)
    if not args.submit:
        print('DRY RUN: no scheduler call. Submission requires confirmed remaining time in the same 600-second authorization.')
        return
    if ledger.exists():
        raise RuntimeError('This recheck was already submitted; refusing another request')
    prior = json.loads((ROOT / 'outputs/reach-v3-continuation-v1/submissions.jsonl').read_text().splitlines()[0])
    prior_id = prior['job_id'].split(';')[0]
    raw = subprocess.check_output(['sacct', '-j', prior_id, '--format=JobID,State,ElapsedRaw,AllocTRES', '-P'], text=True)
    rows = raw.strip().splitlines()
    job = next(dict(zip(rows[0].split('|'), row.split('|'))) for row in rows[1:] if row.split('|')[0] == prior_id)
    if job['State'].split()[0] not in ('COMPLETED', 'FAILED', 'TIMEOUT', 'CANCELLED', 'OUT_OF_MEMORY', 'NODE_FAIL'):
        raise RuntimeError('Prior job is not terminal; remaining GPU time is not established')
    if 'gres/gpu=1' not in job['AllocTRES'].split(','):
        raise RuntimeError('Prior accounting must confirm exactly one allocated GPU')
    used = int(job['ElapsedRaw'])
    if used < 0 or used + 120 > 600:
        raise RuntimeError(f'Refusing: prior {used} seconds plus 120-second cap exceeds the 600-second authorization')
    queue = subprocess.check_output(['squeue', '-u', str(os.getuid()), '-h', '-o', '%j'], text=True)
    if any(name in ('reach-pilot', 'reach-continue', 'reach-goalcheck') for name in queue.splitlines()):
        raise RuntimeError('A Reach job is still pending/running; refusing overlapping spending')
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / 'logs/slurm').mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HWWM_ROOT=str(ROOT))
    job_id = subprocess.check_output(command, env=env, text=True).strip()
    record = {'job_id': job_id, 'submitted_utc': datetime.now(timezone.utc).isoformat(),
              'requested_gpus': 1, 'requested_wall_seconds': 120, 'authorization_seconds': 600,
              'prior_job_id': prior_id, 'prior_allocated_gpu_seconds': used,
              'combined_gpu_seconds_upper_bound': used + 120,
              'purpose': 'One same-seed recheck with settled expert goal, within the original ten-minute continuation authorization.'}
    with ledger.open('x') as stream:
        stream.write(json.dumps(record) + '\n')
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
