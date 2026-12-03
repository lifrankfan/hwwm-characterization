"""Validate native replay reports and summarize separate clean and traced measurements."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import statistics


def union_duration(events):
    end, total = float('-inf'), 0.
    for start, stop in sorted(events):
        total += max(0., stop - max(end, start))
        end = max(end, stop)
    return total


def trace_summary(path):
    events = json.loads(path.read_text())['traceEvents']
    ranges = [e for e in events if e.get('ph') == 'X' and e.get('name', '').startswith('native/')]
    launches = defaultdict(list)
    for event in events:
        if event.get('cat') in ['cuda_runtime', 'cuda_driver'] and 'correlation' in event.get('args', {}):
            launches[str(event['args']['correlation'])].append(event)
    kernels = [e for e in events if e.get('ph') == 'X' and e.get('cat') == 'kernel']
    copies = [e for e in events if e.get('ph') == 'X' and e.get('cat') in ['gpu_memcpy', 'gpu_memset']]
    groups, stages = defaultdict(lambda: [0, 0.]), defaultdict(lambda: [0, 0.])
    unmapped = 0
    for kernel in kernels:
        groups[kernel['name']][0] += 1
        groups[kernel['name']][1] += kernel['dur']
        candidates = launches.get(str(kernel.get('args', {}).get('correlation')), [])
        op = candidates[0] if len(candidates) == 1 else None
        owner = None
        if op:
            enclosing = [r for r in ranges if r['pid'] == op['pid'] and r['tid'] == op['tid']
                         and r['ts'] <= op['ts'] and op['ts'] + op.get('dur', 0) <= r['ts'] + r['dur'] + .01]
            if enclosing:
                owner = min(enclosing, key=lambda r: r['dur'])['name']
        if owner is None:
            owner = 'unmapped'
            unmapped += 1
        stages[owner][0] += 1
        stages[owner][1] += kernel['dur']
    active = [(e['ts'], e['ts'] + e['dur']) for e in kernels + copies]
    return dict(kernel_count=len(kernels), kernel_sum_ms=sum(e['dur'] for e in kernels) / 1000,
        launch_api_counts=dict(Counter(e['name'] for e in events
            if e.get('cat') in ['cuda_runtime', 'cuda_driver'] and 'Launch' in e.get('name', ''))),
        kernel_busy_union_ms=union_duration([(e['ts'], e['ts'] + e['dur']) for e in kernels]) / 1000,
        device_active_union_ms=union_duration(active) / 1000,
        first_to_last_device_ms=(max(b for a, b in active) - min(a for a, b in active)) / 1000 if active else None,
        copy_count=len(copies), unmapped_kernel_count=unmapped,
        kernels=[dict(name=k, calls=v[0], summed_ms=v[1] / 1000)
                 for k, v in sorted(groups.items(), key=lambda x: -x[1][1])],
        stages=[dict(stage=k, calls=v[0], summed_ms=v[1] / 1000) for k, v in stages.items()],
        note='Profiled kernel sums and union spans; separate from clean latency; unique CUDA correlation ID joins kernel to launch API, then innermost containing CPU native range')


def analyze(directory):
    reports = []
    for path in sorted(directory.glob('*-*.json')):
        if not re.fullmatch(r'(first_step|warm_start)-[0-9]+\.json', path.name):
            continue
        report = json.loads(path.read_text())
        if report.get('status') not in ['complete', 'warmup_not_converged']:
            raise ValueError(f'Incomplete or invalid report: {path}')
        if not report.get('replay_exact'):
            raise ValueError(f'Replay parity missing: {path}')
        if not report.get('sources_unchanged', True):
            raise ValueError(f'Source changed: {path}')
        samples = report['clean']['samples_ms']
        if not samples or any(not 0 < value < float('inf') for value in samples):
            raise ValueError(f'Invalid clean samples: {path}')
        trace = path.with_suffix('.trace.json')
        if trace.exists():
            trace_report = trace_summary(trace)
            path.with_suffix('.trace-summary.json').write_text(json.dumps(trace_report, indent=2) + '\n')
        reports.append((path, report))
    groups = defaultdict(list)
    for path, report in reports:
        groups[report['case']].append((path, report))
    summary = []
    for case, group in groups.items():
        identifiers = {json.dumps({k: r[k] for k in ['model', 'execution', 'gpu', 'checkpoint_sha256', 'workload', 'parameters']}, sort_keys=True)
                       for _, r in group}
        if len(identifiers) != 1:
            raise ValueError(f'Mismatched blocks for {case}')
        medians = [r['clean']['median_ms'] for _, r in group]
        summary.append(dict(case=case, model=group[0][1]['model'], gpu=group[0][1]['gpu'],
            execution=group[0][1]['execution'], blocks=len(group),
            all_warmups_converged=all(r['warmup']['converged'] for _, r in group),
            mean_block_median_ms=statistics.mean(medians), min_block_median_ms=min(medians),
            max_block_median_ms=max(medians),
            mean_block_p95_ms=statistics.mean(r['clean']['p95_ms'] for _, r in group),
            reports=[str(p) for p, _ in group]))
    if not summary:
        raise ValueError('No reports found')
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (directory / 'summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=[k for k in summary[0] if k != 'reports'])
        writer.writeheader()
        writer.writerows({k: v for k, v in row.items() if k != 'reports'} for row in summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory), indent=2))
