"""Retrospective measured-window drift and paired-order sensitivity; no gate relabeling."""
import argparse
import csv
import json
from pathlib import Path
import statistics

from host_stability import analyze
from plot_paired import load_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, default=Path('results/research-progress.json'))
    parser.add_argument('--output', type=Path, default=Path('results/research-summary'))
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    drift = analyze(Path(registry['h200']['tdmpc2']['diagnostic_grid']))
    pairs = []
    for device in ['a40', 'h200']:
        for model in ['dino', 'tdmpc2']:
            entry = registry[device][model]
            directory = Path(entry['paired' if device == 'a40' else 'paired_full'])
            load_pair(directory)  # Validate block count, numerical parity, and finite paired samples.
            for block in range(3):
                report = json.loads((directory / f'first_step-{block}.json').read_text())
                paired = report['paired']
                native, optimized = paired['native_samples_ms'], paired['optimized_samples_ms']
                ratios = [b / a for a, b in zip(native, optimized)]
                pairs.append(dict(device=device, model=model, block=block, directory=str(directory),
                    pairs=len(ratios), optimized_faster=sum(b < a for a, b in zip(native, optimized)),
                    median_pair_ratio=statistics.median(ratios),
                    native_first_median_ratio=statistics.median(ratios[::2]),
                    optimized_first_median_ratio=statistics.median(ratios[1::2])))
    result = dict(measured_drift=drift, paired_order=pairs,
        note='Post hoc sensitivity analysis. Calls are not independent experimental replicates; no p-values or population confidence intervals are inferred. Original warmup acceptance remains unchanged.')
    (args.output / 'robustness.json').write_text(json.dumps(result, indent=2) + '\n')
    with (args.output / 'paired-order-sensitivity.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, panel = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for row in drift['rows']:
        report = json.loads(Path(row['path']).read_text())
        panel.scatter(report['warmup']['median_relative_span'] * 100,
                      row['clean_windows']['median_relative_span'] * 100,
                      color='#1d4ed8' if row['warmup_converged'] else '#dc2626',
                      marker='o' if row['warmup_converged'] else 'x')
    panel.axvline(2, color='#64748b', linestyle='--')
    panel.axhline(2, color='#64748b', linestyle='--')
    panel.set(xlabel='Final warmup median span (%)', ylabel='Measured-window median span (%)',
              title='TD-MPC2 H200: warmup does not guarantee later stability')
    panel.grid(alpha=.2)
    fig.text(.01, -.04, '21 process blocks; three consecutive 100-call windows; red: failed original warmup.', fontsize=9)
    for suffix in ['png', 'pdf']:
        fig.savefig(args.output / ('measured-stability.' + suffix), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(dict(pair_blocks=len(pairs), total_pairs=sum(p['pairs'] for p in pairs),
                          optimized_faster=sum(p['optimized_faster'] for p in pairs))))


if __name__ == '__main__':
    main()
