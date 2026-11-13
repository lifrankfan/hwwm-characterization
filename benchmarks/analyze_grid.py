"""Validate scaling-grid coverage and export latency, memory, and analytic GEMM work."""
import argparse
import csv
import json
from pathlib import Path

from analyze_study import analyze


def gemm_work(census):
    total = 0
    for entry in census:
        inputs = entry['inputs']
        if entry['operator'] == 'aten::addmm':
            a, b = inputs[1:3]
        elif entry['operator'] in ['aten::mm', 'aten::bmm']:
            a, b = inputs[:2]
        else:
            continue
        if len(a) == len(b) == 2:
            total += 2 * a[0] * a[1] * b[1] * entry['calls']
        elif len(a) == len(b) == 3:
            total += 2 * a[0] * a[1] * a[2] * b[2] * entry['calls']
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((args.directory / 'manifest.json').read_text())
    model = manifest['arguments']['model']
    axes = dict(samples=[16, 64, 256] if model == 'dino' else [64, 256, 1024],
                horizon=[3, 5, 7], iterations=[1, 3, 6])
    expected = ['baseline'] + [f'{axis}-{v}' for axis, values in axes.items()
                              for v in values if v != manifest['arguments'][axis]]
    rows, incomplete = [], []
    for label in expected:
        directory = args.directory / label
        if not directory.exists():
            incomplete.append(label)
            continue
        try:
            summary = analyze(directory)
        except ValueError as error:
            if not args.allow_partial:
                raise
            incomplete.append(f'{label}: {error}')
            continue
        row = summary[0]
        reports = [json.loads(Path(p).read_text()) for p in row['reports']]
        valid = (row['blocks'] == manifest['arguments']['blocks']
                 and row['all_warmups_converged']
                 and all(len(r['clean']['samples_ms']) == manifest['arguments']['repeats'] for r in reports))
        if not valid:
            incomplete.append(label + ': measurement gate failed')
        row.update(configuration=label, valid=valid, **reports[0]['parameters'])
        row['peak_allocated_mib'] = max(r['memory']['peak_allocated_bytes'] for r in reports) / 2**20
        row['analytic_gemm_flops'] = gemm_work(reports[0].get('shape_census', [])) or None
        rows.append(row)
    if incomplete and not args.allow_partial:
        raise ValueError(f'Grid incomplete or invalid: {incomplete}')
    result = dict(rows=rows, incomplete=incomplete,
        note='Error bars show range of process-block medians; analytic work counts only mm/addmm/bmm, not executed hardware instructions')
    (args.directory / 'grid-summary.json').write_text(json.dumps(result, indent=2) + '\n')
    if not rows:
        return
    with (args.directory / 'grid-summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=[k for k in rows[0] if k != 'reports'])
        writer.writeheader()
        writer.writerows({k: v for k, v in r.items() if k != 'reports'} for r in rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = dict(samples='Candidates N', horizon='Horizon H', iterations='Planning iterations I')
    display_name = 'DINO-WM' if model == 'dino' else 'TD-MPC2'
    fig, panels = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for panel, (axis, values) in zip(panels, axes.items()):
        selected = sorted([r for r in rows if r['configuration'] == 'baseline'
                           or r['configuration'].startswith(axis + '-')], key=lambda r: r[axis])
        valid = [r for r in selected if r['valid']]
        if valid:
            panel.errorbar([r[axis] for r in valid], [r['mean_block_median_ms'] for r in valid],
                yerr=[[r['mean_block_median_ms'] - r['min_block_median_ms'] for r in valid],
                      [r['max_block_median_ms'] - r['mean_block_median_ms'] for r in valid]],
                marker='o', capsize=4)
        panel.set(xlabel=labels[axis], ylabel='Decision latency (ms)', xticks=values)
        panel.grid(alpha=.25)
    fig.suptitle(f"{display_name} on {rows[0]['gpu']} — {rows[0]['execution']} fixed replay")
    for suffix in ['png', 'pdf']:
        fig.savefig(args.directory / ('scaling.' + suffix), dpi=180)
    plt.close(fig)
    fig, panels = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for panel, (axis, values) in zip(panels, axes.items()):
        selected = sorted([r for r in rows if r['valid'] and (r['configuration'] == 'baseline'
                           or r['configuration'].startswith(axis + '-'))], key=lambda r: r[axis])
        panel.plot([r[axis] for r in selected], [r['peak_allocated_mib'] for r in selected], marker='o')
        panel.set(xlabel=labels[axis], ylabel='Peak allocated (MiB)', xticks=values)
        panel.grid(alpha=.25)
    fig.suptitle(f"{display_name} on {rows[0]['gpu']} — separate-pass maximum across blocks")
    for suffix in ['png', 'pdf']:
        fig.savefig(args.directory / ('memory.' + suffix), dpi=180)
    plt.close(fig)
    print(json.dumps(dict(configurations=len(rows), incomplete=incomplete)))


if __name__ == '__main__':
    main()
