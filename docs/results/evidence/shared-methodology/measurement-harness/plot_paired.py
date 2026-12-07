"""Plot within-process intervention comparisons from retained raw blocks."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def load_pair(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['arguments']['blocks'] < 3 or manifest['arguments']['repeats'] < 30:
        raise ValueError('Research figures require three process blocks and at least 30 pairs per block')
    reports = [json.loads(p.read_text()) for p in sorted(directory.glob('first_step-[0-9]*.json'))
               if '.trace' not in p.name]
    if len(reports) != manifest['arguments']['blocks']:
        raise ValueError(f'Incomplete blocks: {directory}')
    if any(r['status'] != 'complete' or not r['warmup']['converged'] or not r['replay_exact']
           or not r.get('sources_unchanged', True) for r in reports):
        raise ValueError(f'Measurement gate failed: {directory}')
    rows = []
    for report in reports:
        paired = report['paired']
        if any(len(paired[key]) != manifest['arguments']['repeats'] or
               any(not 0 < value < float('inf') for value in paired[key])
               for key in ['native_samples_ms', 'optimized_samples_ms']) or not paired['exact_actions']:
            raise ValueError('Invalid paired samples')
        checks = report['intervention']['validation']
        if len(checks) != 5 or not all(check['exact_action_and_state'] for check in checks):
            raise ValueError('Intervention parity failed')
        rows.append(dict(block=report['block'], native_ms=paired['native_median_ms'],
                         optimized_ms=paired['optimized_median_ms'],
                         speedup=paired['native_median_ms'] / paired['optimized_median_ms']))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, default=Path('results/research-progress.json'))
    parser.add_argument('--output', type=Path, default=Path('results/research-summary'))
    parser.add_argument('--device', choices=['a40', 'h200'], default='a40')
    parser.add_argument('--model', choices=['tdmpc2', 'dino'], default='tdmpc2')
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())[args.device][args.model]
    selected = [('N64, I3', 'paired' if args.device == 'a40' else 'paired_full')]
    if args.device == 'a40' and args.model == 'tdmpc2':
        selected += [('N1024, I3', 'graph_candidate'), ('N64, I6', 'graph_iteration')]
    data = [(label, registry[key], load_pair(Path(registry[key]))) for label, key in selected]
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f'{args.model}-{args.device}-paired'
    with (args.output / (stem + '.csv')).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['configuration', 'directory', 'block', 'native_ms', 'optimized_ms', 'speedup'])
        writer.writeheader()
        writer.writerows(dict(configuration=label, directory=directory, **row)
                         for label, directory, rows in data for row in rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, panel = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for offset, key, color, label in [(-.18, 'native_ms', '#64748b', 'Eager'),
                                      (.18, 'optimized_ms', '#1d4ed8', 'Graph replay' if args.model == 'tdmpc2' else 'Cached encoding')]:
        values = [[r[key] for r in rows] for _, _, rows in data]
        means = [statistics.mean(v) for v in values]
        panel.bar([i + offset for i in range(len(data))], means, width=.36, color=color, label=label,
                  yerr=[[m - min(v) for m, v in zip(means, values)],
                        [max(v) - m for m, v in zip(means, values)]], capsize=4)
    name = 'TD-MPC2' if args.model == 'tdmpc2' else 'DINO-WM'
    panel.set(xticks=list(range(len(data))), xticklabels=[label for label, _, _ in data],
              ylabel='Decision latency (ms)', title=f'{name} on {args.device.upper()} (H=5, FP32)')
    panel.legend()
    panel.grid(axis='y', alpha=.2)
    panel.set_axisbelow(True)
    fig.text(.01, -.02, 'Alternating eager/optimized pairs; bars: mean block median; whiskers: block range.', fontsize=9)
    for extension in ['png', 'pdf']:
        fig.savefig(args.output / (stem + '.' + extension), dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
