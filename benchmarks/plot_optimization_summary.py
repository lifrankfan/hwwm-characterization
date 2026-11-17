"""Plot both paired optimizations on one normalized axis for presentations."""
import argparse
import csv
from pathlib import Path
import statistics

GROUPS = [('tdmpc2', 'a40'), ('tdmpc2', 'h200'), ('dino', 'a40'), ('dino', 'h200')]
MODELS = {'tdmpc2': ('TD-MPC2', 'graph replay'), 'dino': ('DINO-WM', 'cached initial encoding')}
INK, SECONDARY, MUTED = '#0b0b0b', '#52514e', '#898781'
SURFACE, GRID, BASELINE = '#fcfcfb', '#e1e0d9', '#c3c2b7'
NATIVE, OPTIMIZED = '#c3c2b7', '#2a78d6'


def load_baseline(directory, model, device):
    path = directory / f'{model}-{device}-paired.csv'
    with path.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row['configuration'] == 'N64, I3']
    if len(rows) != 3:
        raise ValueError(f'Expected three baseline blocks: {path}')
    native = [float(row['native_ms']) for row in rows]
    optimized = [float(row['optimized_ms']) for row in rows]
    if any(not 0 < value < float('inf') for value in native + optimized):
        raise ValueError(f'Invalid paired medians: {path}')
    shares = [100 * o / n for n, o in zip(native, optimized)]
    native_ms, optimized_ms = statistics.mean(native), statistics.mean(optimized)
    return dict(model=model, device=device, native_ms=native_ms, optimized_ms=optimized_ms,
                remaining_pct=100 * optimized_ms / native_ms,
                block_min_pct=min(shares), block_max_pct=max(shares))


def format_ms(value):
    return f'{value:,.0f} ms' if value >= 100 else f'{value:.1f} ms'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results/research-summary'))
    parser.add_argument('--output', type=Path, default=Path('results/research-summary'))
    args = parser.parse_args()
    data = [load_baseline(args.input, model, device) for model, device in GROUPS]
    args.output.mkdir(parents=True, exist_ok=True)
    stem = 'optimization-summary'
    with (args.output / (stem + '.csv')).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 14, 'svg.fonttype': 'none'})
    fig, panel = plt.subplots(figsize=(12, 6.75), facecolor=SURFACE)
    fig.subplots_adjust(left=.085, right=.97, top=.71, bottom=.2)
    panel.set_facecolor(SURFACE)
    centers, width, gap = [0, 1, 2.6, 3.6], .4, .015
    for center, row in zip(centers, data):
        left, right = center - width / 2 - gap, center + width / 2 + gap
        panel.bar(left, 100, width=width, color=NATIVE, zorder=2)
        panel.bar(right, row['remaining_pct'], width=width, color=OPTIMIZED, zorder=2)
        panel.vlines(right, row['block_min_pct'], row['block_max_pct'], color=INK, linewidth=1.5, zorder=3)
        panel.text(left, 96, format_ms(row['native_ms']), ha='center', va='top', color=INK, fontsize=13)
        panel.text(right, row['block_min_pct'] - 4, format_ms(row['optimized_ms']), ha='center', va='top',
                   color='#ffffff', fontsize=13)
        panel.text(right, max(row['remaining_pct'], row['block_max_pct']) + 2,
                   f"\u2212{100 - row['remaining_pct']:.0f}%", ha='center', va='bottom',
                   color=INK, fontsize=20, fontweight='bold')
    panel.set_xticks(centers, [row['device'].upper() for row in data], fontsize=15, color=INK)
    for model, position in [('tdmpc2', .5), ('dino', 3.1)]:
        name, change = MODELS[model]
        panel.text(position, -15, name, ha='center', va='top', color=INK, fontsize=17, fontweight='bold')
        panel.text(position, -23, f'native vs. {change}', ha='center', va='top', color=SECONDARY, fontsize=13)
    panel.set_xlim(-.6, 4.2)
    panel.set_ylim(0, 112)
    panel.set_yticks([0, 25, 50, 75, 100], ['0', '25', '50', '75', '100%'], color=MUTED)
    panel.set_ylabel('Decision latency, native = 100%', color=SECONDARY)
    panel.grid(axis='y', color=GRID, linewidth=1)
    panel.set_axisbelow(True)
    panel.tick_params(length=0)
    for side, spine in panel.spines.items():
        spine.set_visible(side == 'bottom')
        spine.set_color(BASELINE)
    fig.text(.03, .965, 'Graph replay cuts TD-MPC2 decision latency by 71\u201380%;\n'
             'encoder caching cuts DINO-WM decision latency by only 11\u201313%',
             fontsize=17, fontweight='bold', color=INK, va='top')
    fig.text(.03, .835, '64 candidates, horizon 5, 3 planning iterations, FP32',
             fontsize=14, color=SECONDARY, va='top')
    handles = [plt.Rectangle((0, 0), 1, 1, color=NATIVE), plt.Rectangle((0, 0), 1, 1, color=OPTIMIZED)]
    fig.legend(handles, ['Native', 'Optimized'], loc='upper left', bbox_to_anchor=(.022, .8), ncol=2,
               frameon=False, fontsize=14, labelcolor=INK, handlelength=1, handleheight=1, columnspacing=1.6)
    fig.text(.03, .03, 'Bars: mean of three process-block medians, 30 alternating native/optimized pairs each; '
             'whiskers: block range. Latencies are not a model ranking.', fontsize=11, color=MUTED)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(args.output / (stem + '.' + extension), dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == '__main__':
    main()
