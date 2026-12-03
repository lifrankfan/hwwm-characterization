#!/usr/bin/env python3
"""Read-only, bounded Slurm monitor. No GPU work and no job submissions."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / 'outputs/reach-v3-continuation-v1'
    # Only one monitor may run, including across disconnected login sessions.
    with (out / 'watcher.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('An existing monitor holds the lock.', flush=True)
            return
        deadline = time.monotonic() + 3 * 3600
        previous = None
        terminal_observations = 0
        while time.monotonic() < deadline:
            try:
                process = subprocess.run([sys.executable, str(ROOT / 'scripts/report-reach-continuation.py')],
                                         cwd=ROOT, capture_output=True, text=True, timeout=20)
                if process.returncode != 0:
                    raise RuntimeError(process.stderr[-2000:])
                result = json.loads((out / 'completion.json').read_text())
                state = result['scheduler']['State']
                followup_state = (result.get('goalcheck_scheduler') or {}).get('State')
                status = {'pid': os.getpid(), 'job_id': result['job_id'], 'state': state,
                          'updated_utc': datetime.now(timezone.utc).isoformat(),
                          'terminal': result['terminal'],
                          'goalcheck_state': followup_state,
                          'allocated_gpu_hours': result['allocated_gpu_hours_so_far'],
                          'monitor_note': 'Only reads Slurm/results and writes reports; never submits jobs or runs models.'}
                (out / 'watcher-status.json').write_text(json.dumps(status, indent=2) + '\n')
                identity = (state, followup_state)
                if identity != previous or result['terminal']:
                    print(json.dumps(status), flush=True)
                    previous = identity
                if result['terminal']:
                    # Shared-filesystem negative directory caches can hide
                    # newly created evaluation files briefly after job exit.
                    # Refresh twice more over a minute before stopping.
                    terminal_observations += 1
                    if terminal_observations >= 3:
                        return
                else:
                    terminal_observations = 0
            except Exception as error:
                print(json.dumps({'monitor_error': repr(error), 'updated_utc': datetime.now(timezone.utc).isoformat()}), flush=True)
            time.sleep(30)
        print('Three-hour monitoring deadline reached; no jobs were changed or submitted.', flush=True)
        (out / 'watcher-expired.json').write_text(json.dumps({'monitor_expired': True,
             'updated_utc': datetime.now(timezone.utc).isoformat()}) + '\n')


if __name__ == '__main__':
    main()
