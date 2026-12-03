"""Watch one Slurm job and queue one Codex continuation when it stops."""
import argparse
import fcntl
import getpass
import json
from pathlib import Path
import shutil
import subprocess
import time


LIVE = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED',
        'RESIZING', 'REQUEUED', 'REQUEUE_FED', 'REQUEUE_HOLD', 'SIGNALING',
        'STAGE_OUT', 'STOPPED'}


def command(argv):
    return subprocess.run(argv, capture_output=True, text=True, timeout=60, check=True).stdout


def job_state(job):
    rows = command(['sacct', '-X', '-n', '-P', '-j', job,
                    '--format=JobIDRaw,State,ExitCode']).splitlines()
    for row in rows:
        fields = row.split('|')
        if fields[0] == job:
            state = fields[1].split()[0].rstrip('+')
            return state, fields[2]
    return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    parser.add_argument('--thread', required=True)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--interval', type=int, default=300)
    parser.add_argument('--message-file', type=Path, help='Task-specific continuation instructions')
    args = parser.parse_args()
    if not args.job.isdigit() or args.interval < 30:
        parser.error('Use a numeric job ID and interval >= 30 seconds')
    args.state_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.state_dir / 'watch.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    receipt = args.state_dir / 'queued.json'
    if receipt.exists():
        return
    codex = shutil.which('codex')
    if not codex:
        raise RuntimeError('codex executable unavailable')
    missing = 0
    while True:
        try:
            state, code = job_state(args.job)
            if state is None:
                # Confirm disappearance independently; transient query errors never count.
                active = args.job in command(['squeue', '-h', '-u', getpass.getuser(),
                                              '-o', '%i']).split()
                missing = missing + 1 if not active else 0
                if missing < 3:
                    time.sleep(args.interval)
                    continue
                state = 'MISSING_FROM_SQUEUE_AND_SACCT'
            else:
                missing = 0
            (args.state_dir / 'status.json').write_text(json.dumps(
                dict(job=args.job, state=state, exit_code=code, checked_at=time.time())) + '\n')
            if state not in LIVE:
                message = (f'Slurm watcher: job {args.job} is {state}, exit code {code}. '
                    'Resume the GPU research plan in docs/gpu-research-plan.md. '
                    'Inspect retained results and scheduler accounting before acting; '
                    'validate measurements, preserve failed gates, and finish the report/audit. '
                    'Do not duplicate any live job or enter a polling loop.')
                if args.message_file:
                    message += '\n\n' + args.message_file.read_text()
                result = subprocess.run([codex, 'queue', '--thread', args.thread,
                    '--message', message, '--resume'], capture_output=True, text=True, timeout=120)
                if result.returncode:
                    raise RuntimeError(f'Codex queue failed: {result.stderr}')
                receipt.write_text(json.dumps(dict(job=args.job, state=state,
                    thread=args.thread, queued_at=time.time(), stdout=result.stdout,
                    stderr=result.stderr), indent=2) + '\n')
                print(f'Queued continuation for job {args.job}: {state}', flush=True)
                return
        except (subprocess.SubprocessError, OSError, RuntimeError) as error:
            print(f'{time.ctime()}: {error}', flush=True)
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
