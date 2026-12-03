"""Run a fixed-budget randomized host-control study and inspect measured-window stability."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys


CONFIGURATIONS = [
    ('baseline', 64, 5, 3), ('samples-256', 256, 5, 3),
    ('samples-1024', 1024, 5, 3), ('horizon-3', 64, 3, 3),
    ('horizon-7', 64, 7, 3), ('iterations-1', 64, 5, 1),
    ('iterations-6', 64, 5, 6)]


def measured_windows(samples, window=100):
    if len(samples) != 3 * window or any(not 0 < x < float('inf') for x in samples):
        raise ValueError('Expected exactly three windows of finite positive samples')
    medians, tails = [], []
    for start in range(0, len(samples), window):
        values = sorted(samples[start:start + window])
        medians.append(statistics.median(values))
        index = .95 * (len(values) - 1)
        lower = int(index)
        tails.append(values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (index - lower))
    median_span = (max(medians) - min(medians)) / min(medians)
    tail_span = (max(tails) - min(tails)) / min(tails)
    return dict(medians_ms=medians, p95_ms=tails, median_relative_span=median_span,
                p95_relative_span=tail_span, passed=median_span <= .02 and tail_span <= .05)


def schedule():
    rng = random.Random(20261113)
    pairs = [(block, config) for block in range(3) for config in CONFIGURATIONS]
    rng.shuffle(pairs)
    result = []
    for index, (block, (label, samples, horizon, iterations)) in enumerate(pairs):
        policies = ['original', 'pinned_single']
        if index % 2:
            policies.reverse()
        for policy in policies:
            result.append(dict(block=block, configuration=label, samples=samples,
                               horizon=horizon, iterations=iterations, policy=policy))
    return result


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def analyze(directory):
    rows = []
    for path in sorted(directory.glob('**/first_step-[012].json')):
        report = json.loads(path.read_text())
        if 'clean' not in report:
            continue
        clean = measured_windows(report['clean']['samples_ms'])
        rows.append(dict(path=str(path), block=report['block'], status=report['status'],
            parameters=report['parameters'], cpu_affinity=report['cpu_affinity'],
            warmup_converged=report['warmup']['converged'], clean_windows=clean,
            median_ms=report['clean']['median_ms'],
            accepted=report['status'] == 'complete' and clean['passed']))
    if not rows:
        raise ValueError('No 300-call reports found')
    result = dict(rows=rows, blocks=len(rows),
        warmup_passed=sum(r['warmup_converged'] for r in rows),
        measured_window_passed=sum(r['clean_windows']['passed'] for r in rows),
        both_passed=sum(r['accepted'] for r in rows),
        note=('Prospective fixed-window diagnostic for the host study; does not establish a root cause.'
              if (directory / 'host-manifest.json').exists() else
              'Descriptive fixed-window diagnostic; retrospectively applied to older runs. Does not change their original gate or establish a root cause.'))
    save(directory / 'measured-stability.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}))
    return result


def run(directory):
    root = Path(os.environ['HWWM_PROFILE_ROOT'])
    source = Path(__file__).resolve().parent
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 8:
        raise RuntimeError('Host contrast requires the original eight-CPU allocation')
    protocol = source / 'host-stability-protocol.md'
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
        source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in source.iterdir() if p.suffix in ['.py', '.md', '.sbatch']},
        allocation_affinity=allowed, pinned_cpu=allowed[0], schedule=schedule(),
        slurm_job_id=os.getenv('SLURM_JOB_ID'), processes=[])
    save(directory / 'host-manifest.json', manifest)
    for item in manifest['schedule']:
        folder = directory / item['policy'] / item['configuration']
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / f"first_step-{item['block']}.json"
        if output.exists():
            raise RuntimeError(f'Refusing to overwrite a completed or partial process: {output}')
        pinned = item['policy'] == 'pinned_single'
        argv = [sys.executable, str(source / 'study.py'), 'tdmpc2', '--worker',
            '--case', 'first_step', '--block-index', str(item['block']),
            '--samples', str(item['samples']), '--horizon', str(item['horizon']),
            '--iterations', str(item['iterations']), '--window', '100',
            '--max-warmup', '1500', '--repeats', '300', '--output', str(output)]
        if item['block'] == 0:
            argv.append('--diagnostics')
        if pinned:
            argv = ['taskset', '--cpu-list', str(allowed[0])] + argv
        threads = '1' if pinned else '8'
        env = {**os.environ, 'OMP_NUM_THREADS': threads, 'MKL_NUM_THREADS': threads,
               'OPENBLAS_NUM_THREADS': threads}
        result = subprocess.run(argv, cwd=root, env=env)
        manifest['processes'].append(dict(**item, argv=argv, threads=int(threads), returncode=result.returncode))
        save(directory / 'host-manifest.json', manifest)
        if result.returncode:
            raise SystemExit(result.returncode)
    analyze(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['run', 'analyze'])
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    if args.mode == 'run':
        run(args.directory.resolve())
    else:
        analyze(args.directory)


if __name__ == '__main__':
    main()
