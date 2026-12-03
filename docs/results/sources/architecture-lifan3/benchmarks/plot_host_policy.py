"""Plot every host-policy process descriptively, preserving failed gates."""
import argparse
import json
from pathlib import Path

from host_stability import CONFIGURATIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'host-analysis.json').read_text())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    configurations = [c[0] for c in CONFIGURATIONS]
    fig, panel = plt.subplots(figsize=(11, 4), constrained_layout=True)
    for policy, shift, color in [('original', -.12, '#64748b'), ('pinned_single', .12, '#1d4ed8')]:
        for index, configuration in enumerate(configurations):
            rows = [r for r in report['rows'] if r['policy'] == policy and r['configuration'] == configuration]
            for row in rows:
                panel.scatter(index + shift, row['median_ms'], color=color,
                              marker='o' if row['stable'] else 'x', zorder=3)
        panel.scatter([], [], color=color, label=policy.replace('_', ' '))
    panel.set(xticks=range(len(configurations)), xticklabels=configurations,
              ylabel='Process block median (ms)', title='H200 TD-MPC2 host control: all process outcomes')
    panel.tick_params(axis='x', labelsize=9)
    panel.grid(axis='y', alpha=.2)
    panel.legend()
    fig.text(.01, -.035, 'Circle: both gates passed; cross: a gate failed. Descriptive medians, not a validated stable scaling curve.', fontsize=9)
    for suffix in ['png', 'pdf']:
        fig.savefig(args.directory / ('host-policy.' + suffix), dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
