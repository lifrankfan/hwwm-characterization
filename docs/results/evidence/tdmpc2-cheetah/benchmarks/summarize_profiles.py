#!/usr/bin/env python3
"""Print profiling JSON as tables, using only the Python standard library."""
import argparse
import json
import math
import statistics
from pathlib import Path
import sys

DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / 'results'
STAGES = ('encode_observation', 'prepare_proposals', 'sample_candidates',
          'roll_out_and_score', 'estimate_tail', 'update_distribution', 'select_action')


def load_reports(inputs, tasks):
    paths = set()
    for source in inputs:
        if not source.exists():
            raise ValueError(f'Input does not exist: {source}')
        if source.is_dir():
            # Traces can be very large; only read checkpoint report filenames.
            paths.update(source.rglob('*.json'))
        else:
            paths.add(source)
    reports = []
    for path in sorted(paths):
        if path.name == 'manifest.json' or 'trace' in path.stem:
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            print(f'Warning: cannot read {path}: {error}', file=sys.stderr)
            continue
        if not isinstance(data, dict) or 'cases' not in data or 'checkpoint' not in data:
            continue
        task = data.get('metadata', {}).get('task', 'unknown')
        if not tasks or task in tasks:
            reports.append((path, data))
    return reports


def table(headers, rows):
    rows = [[str(value) for value in row] for row in rows]
    widths = [max(len(header), *(len(row[i]) for row in rows))
              for i, header in enumerate(headers)]
    def line(row):
        return ' | '.join(value.ljust(width) for value, width in zip(row, widths))
    return '\n'.join([line(headers), '-+-'.join('-' * width for width in widths),
                      *(line(row) for row in rows)])


def number(value, digits):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return f'{value:.{digits}f}'
    return '—'


def stats(metric, digits):
    return [number(metric.get(key), digits) for key in ('median_ms', 'p95_ms')]


def render_details(reports, case_filter='both', digits=3):
    output = ['Latency in milliseconds. Checkpoints and runs are shown separately.']
    for run in sorted({path.parent for path, _ in reports}):
        selected = [(path, data) for path, data in reports if path.parent == run]
        output.extend(['', f'Run: {run}'])
        manifest_path = run / 'manifest.json'
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text())
                output.append(f"Run status: {manifest.get('status', 'unknown')}")
            except (OSError, ValueError):
                output.append('Run status: unreadable manifest')
        metadata_rows, e2e_rows, stage_rows, boundary_rows = [], [], [], []
        for _, data in selected:
            meta = data.get('metadata', {})
            task = meta.get('task', 'unknown')
            checkpoint = Path(data['checkpoint']).stem
            planning = data.get('effective_planning', meta.get('requested_planning', {}))
            metadata_rows.append([task, checkpoint, meta.get('preset', '—'),
                meta.get('model_size', '—'), meta.get('gpu', '—'),
                planning.get('num_samples', '—'), planning.get('horizon', '—'),
                planning.get('iterations', '—'), planning.get('num_pi_trajs', '—'),
                planning.get('num_elites', '—'), meta.get('repeats', '—')])
            for case in ('first_step', 'warm_started'):
                if case_filter != 'both' and case != case_filter:
                    continue
                values = data['cases'].get(case)
                if not values:
                    continue
                prefix = [task, checkpoint, case]
                for mode, metric in values.get('end_to_end', {}).items():
                    e2e_rows.append(prefix + [mode] + stats(metric, digits))
                for stage in STAGES:
                    metric = values.get('stages', {}).get(stage, {})
                    stage_rows.append(prefix + [stage, values.get('stage_counts', {}).get(stage, '—')]
                                      + stats(metric, digits))
                for name in ('stage_total', 'instrumented_planning_span',
                             'instrumented_end_to_end', 'transfer_and_boundary_residual'):
                    boundary_rows.append(prefix + [name] + stats(values.get(name, {}), digits))
        output.extend(['', 'Workload', table(
            ['Task', 'Checkpoint', 'Preset', 'Model', 'GPU', 'N', 'H', 'K', 'P', 'Elites', 'Repeats'], metadata_rows)])
        for heading, headers, rows in [
            ('End-to-end wall latency (original act)',
             ['Task', 'Checkpoint', 'Case', 'Mode', 'Median ms', 'P95 ms'], e2e_rows),
            ('Eager stage CUDA spans (occurrences summed per decision)',
             ['Task', 'Checkpoint', 'Case', 'Stage', 'Calls', 'Median ms', 'P95 ms'], stage_rows),
            ('Eager instrumented totals and residual',
             ['Task', 'Checkpoint', 'Case', 'Metric', 'Median ms', 'P95 ms'], boundary_rows),
        ]:
            if rows:
                output.extend(['', heading, table(headers, rows)])
    output.extend(['', 'Stage timings come from a separate eager pass; they do not decompose compiled latency.',
                   'Totals use per-decision samples. Do not add stage medians or p95 values.',
                   'Residual includes transfers, boundary gaps and instrumentation.'])
    return '\n'.join(output) + '\n'


def percentile95(samples):
    ordered = sorted(samples)
    index = (len(ordered) - 1) * .95
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def pooled_summary(reports, case_filter='both', digits=3):
    groups, configurations = {}, {}
    for path, report in reports:
        meta = report.get('metadata', {})
        task = meta.get('task', 'unknown')
        signature = json.dumps({
            'planning': report.get('effective_planning', meta.get('requested_planning')),
            **{key: meta.get(key) for key in ('model_size', 'gpu', 'commit', 'torch', 'cuda', 'input_seed', 'sampling_protocol')},
            'dtype': report.get('dtype'),
        }, sort_keys=True)
        if task in configurations and configurations[task] != signature:
            raise ValueError(f'{task}: incompatible workloads/hardware/software cannot be pooled; select matching run directories')
        configurations[task] = signature
        for case in ('first_step', 'warm_started'):
            if case_filter != 'both' and case != case_filter:
                continue
            values = report['cases'].get(case)
            if not values:
                continue
            metrics = {stage: values.get('stages', {}).get(stage, {}).get('samples_ms') for stage in STAGES}
            for name in ('stage_total', 'instrumented_planning_span',
                         'instrumented_end_to_end', 'transfer_and_boundary_residual'):
                metrics[name] = values.get(name, {}).get('samples_ms')
            if any(not isinstance(samples, list) or not samples for samples in metrics.values()):
                raise ValueError(f'{path}: {case} requires raw samples for every stage and instrumented total')
            count = len(metrics['stage_total'])
            if any(len(samples) != count or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in samples)
                   for samples in metrics.values()):
                raise ValueError(f'{path}: {case} has invalid or unaligned samples')
            totals = metrics['stage_total']
            if any(total <= 0 or not math.isclose(total, sum(metrics[s][i] for s in STAGES), rel_tol=1e-5, abs_tol=1e-6)
                   for i, total in enumerate(totals)):
                raise ValueError(f'{path}: {case} stage totals do not match positive per-decision stage sums')
            group = groups.setdefault((case, task), {
                'metrics': {name: [] for name in metrics},
                'shares': {stage: [] for stage in STAGES}, 'reports': 0})
            group['reports'] += 1
            for name, samples in metrics.items():
                group['metrics'][name].extend(samples)
            for stage in STAGES:
                group['shares'][stage].extend(100 * value / total for value, total in zip(metrics[stage], totals))
    rows = []
    for case in ('first_step', 'warm_started'):
        for (group_case, task), group in sorted(groups.items()):
            if group_case != case:
                continue
            for name, samples in group['metrics'].items():
                share = (number(statistics.mean(group['shares'][name]), digits)
                         if name in STAGES else number(100., digits) if name == 'stage_total' else '—')
                rows.append([case, task, name, group['reports'], len(samples),
                             number(statistics.median(samples), digits),
                             number(percentile95(samples), digits), share])
    if not rows:
        raise ValueError('No matching cases found')
    return '\n'.join([
        'Eager instrumented summary: checkpoint samples pooled by task.',
        'Latency is in ms. Stage share is the mean of per-decision stage / seven-stage total percentages.',
        'Stage spans include launch gaps; shares describe elapsed stage time, not pure GPU computation.',
        'Instrumented planning/end-to-end totals overlap the stage total; residual includes transfers and boundary overhead.',
        '', table(['Case', 'Task', 'Stage / metric', 'Reports', 'Samples', 'Median ms', 'P95 ms', 'Mean stage share %'], rows),
    ]) + '\n'


def render(reports, case_filter='both', digits=3, details=False):
    summary = pooled_summary(reports, case_filter, digits)
    return (render_details(reports, case_filter, digits) + '\n' if details else '') + summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='*', type=Path,
                        help='Report files or directories; default: tdmpc2/results')
    parser.add_argument('--task', '--tasks', nargs='+', dest='tasks',
                        help='Include one or multiple task names; default: all tasks')
    parser.add_argument('--case', choices=['both', 'first_step', 'warm_started'], default='both')
    parser.add_argument('--digits', type=int, default=3)
    parser.add_argument('--details', action='store_true', help='Show original per-checkpoint tables before the final pooled summary')
    parser.add_argument('--output', type=Path, help='Also save the printed tables to a text file')
    args = parser.parse_args(argv)
    if not 0 <= args.digits <= 9:
        parser.error('--digits must be between 0 and 9')
    try:
        reports = load_reports(args.inputs or [DEFAULT_RESULTS], args.tasks)
        if not reports:
            parser.error('No matching profiling reports found')
        text = render(reports, args.case, args.digits, args.details)
        if args.output:
            args.output.write_text(text)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(text, end='')


if __name__ == '__main__':
    main()
