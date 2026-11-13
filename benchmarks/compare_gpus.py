"""Compare matched native workload points; retain host/platform confounds explicitly."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def blocks(directory):
    reports = [json.loads((directory / f'first_step-{i}.json').read_text()) for i in range(3)]
    for report in reports:
        assert report['status'] == 'complete' and report['warmup']['converged']
        assert report['replay_exact'] and report['sources_unchanged'] and report['strict_fp32']
        assert report['execution'] == 'eager'
        assert len(report['clean']['samples_ms']) >= 30
        assert all(math.isfinite(v) and v > 0 for v in report['clean']['samples_ms'])
    identity = ['model', 'parameters', 'workload', 'torch', 'cuda_runtime', 'checkpoint_sha256']
    for report in reports[1:]:
        assert all(report[key] == reports[0][key] for key in identity), 'Mismatched process blocks'
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['dino', 'tdmpc2'])
    parser.add_argument('--registry', type=Path, default=Path('results/research-progress.json'))
    parser.add_argument('--output', type=Path, default=Path('results/research-summary'))
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())
    a40, h200 = registry['a40'][args.model], registry['h200'][args.model]
    grid = Path(h200['grid' if args.model == 'dino' else 'extended_grid'])
    candidate = 16 if args.model == 'dino' else 1024
    selected = [('baseline', Path(a40['baseline']), grid / 'baseline'),
                (f'candidates-{candidate}', Path(a40['candidate_anchor']), grid / f'samples-{candidate}'),
                ('iterations-6', Path(a40['iteration_anchor']), grid / 'iterations-6')]
    rows = []
    for label, left, right in selected:
        native_a40, native_h200 = blocks(left), blocks(right)
        assert 'A40' in native_a40[0]['gpu'] and 'H200' in native_h200[0]['gpu']
        for key in ['model', 'parameters', 'workload', 'torch', 'cuda_runtime', 'checkpoint_sha256']:
            assert native_a40[0][key] == native_h200[0][key], f'Cross-device mismatch in {key}'
        row = dict(configuration=label, **{k: native_a40[0]['parameters'][k] for k in ['samples', 'horizon', 'iterations']})
        for device, reports, directory in [('a40', native_a40, left), ('h200', native_h200, right)]:
            medians = [r['clean']['median_ms'] for r in reports]
            row.update({device + '_mean_block_median_ms': statistics.mean(medians),
                        device + '_min_block_median_ms': min(medians), device + '_max_block_median_ms': max(medians),
                        device + '_calls_per_block': len(reports[0]['clean']['samples_ms']),
                        device + '_directory': str(directory)})
        row['a40_to_h200_ratio'] = row['a40_mean_block_median_ms'] / row['h200_mean_block_median_ms']
        rows.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.model + '-cross-gpu'
    (args.output / (stem + '.json')).write_text(json.dumps(dict(rows=rows,
        note='Matched model/checkpoint/workload/precision/software; host configuration and unlocked clocks differ. Ratios describe tested platforms, not GPU-only causal speedups.'), indent=2) + '\n')
    with (args.output / (stem + '.csv')).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, panel = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for device, shift, color in [('a40', -.18, '#64748b'), ('h200', .18, '#1d4ed8')]:
        means = [r[device + '_mean_block_median_ms'] for r in rows]
        panel.bar([i + shift for i in range(len(rows))], means, width=.36, color=color, label=device.upper(),
                  yerr=[[m - r[device + '_min_block_median_ms'] for m, r in zip(means, rows)],
                        [r[device + '_max_block_median_ms'] - m for m, r in zip(means, rows)]], capsize=4)
    name = 'DINO-WM' if args.model == 'dino' else 'TD-MPC2'
    panel.set(xticks=list(range(len(rows))), xticklabels=[f"N{r['samples']}, I{r['iterations']}" for r in rows],
              ylabel='Decision latency (ms)', title=f'{name} native planning (H=5, FP32)')
    panel.legend()
    panel.grid(axis='y', alpha=.2)
    panel.set_axisbelow(True)
    fig.text(.01, -.02, 'Three process blocks; whiskers: block median range. Host and clock differences remain.', fontsize=9)
    for suffix in ['png', 'pdf']:
        fig.savefig(args.output / (stem + '.' + suffix), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
