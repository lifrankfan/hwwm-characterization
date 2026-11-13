"""Validate the prospective host contrast and report all policy outcomes without retries."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from audit_study import sources, trace_map
from host_stability import measured_windows, schedule


def analyze(directory, *, emit=True):
    manifest = json.loads((directory / 'host-manifest.json').read_text())
    assert manifest['schedule'] == schedule(), 'Schedule differs from fixed design'
    protocol = directory / 'source/host-stability-protocol.md'
    assert hashlib.sha256(protocol.read_bytes()).hexdigest() == manifest['protocol_sha256']
    for filename, expected in manifest['source_hashes'].items():
        assert hashlib.sha256((directory / 'source' / filename).read_bytes()).hexdigest() == expected
    assert len(manifest['processes']) == 42 and all(p['returncode'] == 0 for p in manifest['processes']), 'Study incomplete or child failed'
    reports, rows = {}, []
    groups = defaultdict(list)
    for item in manifest['schedule']:
        path = directory / item['policy'] / item['configuration'] / f"first_step-{item['block']}.json"
        report = json.loads(path.read_text())
        assert report['model'] == 'tdmpc2' and report['execution'] == 'eager' and 'H200' in report['gpu']
        assert report['strict_fp32'] and report['replay_exact'] and report['sources_unchanged']
        assert report['status'] in ['complete', 'warmup_not_converged']
        assert report['case'] == 'first_step' and report['seed'] == 1
        assert all(report['parameters'][k] == item[k] for k in ['samples', 'horizon', 'iterations'])
        assert report['parameters']['elites'] == 8 and report['workload']['num_pi_trajs'] == 24
        assert report['warmup']['window'] == 100 and report['warmup']['max_calls'] == 1500
        assert report['warmup']['median_limit'] == .02 and report['warmup']['p95_limit'] == .05
        warmup = report['warmup']
        assert 300 <= len(warmup['samples_ms']) <= 1500 and len(warmup['samples_ms']) % 100 == 0
        assert all(math.isfinite(x) and x > 0 for x in warmup['samples_ms'])
        assert all(math.isfinite(x) for x in report['action'])
        recalculated = measured_windows(warmup['samples_ms'][-300:])
        assert recalculated['passed'] == warmup['converged']
        assert (report['status'] == 'complete') == warmup['converged']
        process = next(p for p in manifest['processes'] if all(p[k] == item[k]
                       for k in ['configuration', 'block', 'policy']))
        assert process['threads'] == (1 if item['policy'] == 'pinned_single' else 8)
        assert report['cpu_affinity'] == ([manifest['pinned_cpu']] if item['policy'] == 'pinned_single' else manifest['allocation_affinity'])
        sources(path.resolve(), report)
        if item['block'] == 0:
            trace_map(path)
        windows = measured_windows(report['clean']['samples_ms'])
        assert report['clean']['median_ms'] == statistics.median(report['clean']['samples_ms'])
        row = dict(policy=item['policy'], configuration=item['configuration'], block=item['block'],
            median_ms=report['clean']['median_ms'], p95_ms=report['clean']['p95_ms'],
            warmup_passed=report['warmup']['converged'], measured_windows=windows,
            stable=report['warmup']['converged'] and windows['passed'])
        rows.append(row)
        groups[(item['policy'], item['configuration'])].append(row)
        reports[(item['configuration'], item['block'], item['policy'])] = report
    contrasts = []
    for (configuration, block, policy), left in reports.items():
        if policy != 'original':
            continue
        right = reports[(configuration, block, 'pinned_single')]
        for key in ['parameters', 'workload', 'checkpoint_sha256', 'torch', 'cuda_runtime', 'action']:
            assert left[key] == right[key], f'Cross-policy mismatch: {configuration}/{block}/{key}'
        contrasts.append(dict(configuration=configuration, block=block,
            pinned_to_original_ratio=right['clean']['median_ms'] / left['clean']['median_ms']))
    configurations = [dict(policy=p, configuration=c, stable=all(r['stable'] for r in group),
        median_range_ms=[min(r['median_ms'] for r in group), max(r['median_ms'] for r in group)],
        mean_block_median_ms=statistics.mean(r['median_ms'] for r in group))
        for (p, c), group in sorted(groups.items())]
    result = dict(rows=rows, contrasts=contrasts, configurations=configurations,
        stable_configurations={policy: sum(c['stable'] for c in configurations if c['policy'] == policy)
                               for policy in ['original', 'pinned_single']},
        note='Composite host-policy contrast; no isolation of affinity versus thread count or proof of a scheduler root cause. Every process retained. Stable requires both prospective warmup and measured-window gates.')
    (directory / 'host-analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    flattened = [dict(policy=r['policy'], configuration=r['configuration'], block=r['block'],
        median_ms=r['median_ms'], p95_ms=r['p95_ms'], warmup_passed=r['warmup_passed'],
        measured_passed=r['measured_windows']['passed'], stable=r['stable'],
        measured_median_span=r['measured_windows']['median_relative_span'],
        measured_p95_span=r['measured_windows']['p95_relative_span']) for r in rows]
    for filename, data in [('host-blocks.csv', flattened), ('host-contrasts.csv', contrasts)]:
        with (directory / filename).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    if emit:
        print(json.dumps(dict(validated_processes=len(rows), stable_configurations=result['stable_configurations'])))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    analyze(parser.parse_args().directory)
