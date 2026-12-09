"""Poll registered Slurm jobs and retain accounting without inferring missing jobs are terminal."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess


def job_ids(value):
    result = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if (key == 'job' or key.endswith('_job')) and isinstance(child, int):
                result.add(child)
            result.update(job_ids(child))
    elif isinstance(value, list):
        for child in value:
            result.update(job_ids(child))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, default=Path('results/research-progress.json'))
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())
    ids = sorted(job_ids(registry))
    columns = ['JobIDRaw', 'JobName', 'Partition', 'State', 'ElapsedRaw', 'AllocTRES', 'ExitCode', 'NodeList']
    result = subprocess.run(['sacct', '-nP', '-j', ','.join(map(str, ids)), '--format=' + ','.join(columns)],
                            text=True, capture_output=True, check=True)
    raw = args.registry.parent / 'research-slurm-accounting.psv'
    raw.write_text('|'.join(columns) + '\n' + result.stdout)
    rows = {}
    for line in result.stdout.splitlines():
        values = line.split('|')
        if values[0].isdigit():
            rows[int(values[0])] = dict(zip(columns, values))
    snapshot = dict(observed_at=datetime.now(timezone.utc).isoformat(), jobs=rows,
                    unknown_jobs=sorted(set(ids) - rows.keys()))
    hours = {}
    for row in rows.values():
        resources = dict(field.split('=', 1) for field in row['AllocTRES'].split(',') if '=' in field)
        gpu_count = int(resources.get('gres/gpu', 0))
        partition = row['Partition']
        hours[partition] = hours.get(partition, 0.) + int(row['ElapsedRaw']) * gpu_count / 3600
    snapshot['allocated_gpu_hours_by_partition'] = hours
    (args.registry.parent / 'research-job-status.json').write_text(json.dumps(snapshot, indent=2) + '\n')
    terminal = ['COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED']
    live = {job: r for job, r in rows.items() if not any(r['State'].startswith(state) for state in terminal)}
    print(json.dumps(dict(live_jobs=live, unknown_jobs=snapshot['unknown_jobs'],
                          allocated_gpu_hours_by_partition=hours), indent=2))


if __name__ == '__main__':
    main()
