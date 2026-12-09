"""Poster chart 5: optimization speedups as percent latency reduction.
Data: docs/results/interventions.csv on origin/tdmpc2-profiling-mjbove2 (architecture-lifan3 rows = F1, F3
in sources/architecture-lifan3/docs/gpu-study-results.md). Run from this folder: python3 make_optimization_speedups.py
"""
import csv, io, os, subprocess
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REF = 'origin/tdmpc2-profiling-mjbove2:docs/results/interventions.csv'
raw = subprocess.run(['git', 'show', REF], capture_output=True, text=True, check=True).stdout
rows = {r['dataset_id']: r for r in csv.DictReader(io.StringIO(raw))}
PICK = [  # (dataset_id, group, gpu)
    ('arch-td-a40-baseline',   0, 'A40'), ('arch-td-h200-baseline',   0, 'H200'),
    ('arch-dino-a40-baseline', 1, 'A40'), ('arch-dino-h200-baseline', 1, 'H200')]
GROUPS = ['TD-MPC2\nCUDA graph replay', 'DINO-WM\nwithin-decision encoder reuse']
# model colours: violet DINO-WM, green TD-MPC2 (poster-wide); H200 = lighter step
COL = {(0, 'A40'): '#008a17', (0, 'H200'): '#80c88b', (1, 'A40'): '#6a4ce2', (1, 'H200'): '#b5a6f1'}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                     'hatch.linewidth': 0.8})
fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=200)
W, GAP = 0.36, 0.04
out = []
for did, g, gpu in PICK:
    r = rows[did]
    base, opt = float(r['baseline_ms']), float(r['optimized_ms'])
    red = float(r['reduction_pct'])  # reported value (from unrounded medians); rounded ms differ by <0.05 pt
    x = g + (-1 if gpu == 'A40' else 1) * (W + GAP) / 2
    ax.bar(x, red, width=W, color=COL[(g, gpu)], edgecolor='white', linewidth=1.0, zorder=3)
    ax.text(x, red + 1.6, f'{red:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold', color='#191919')
    ax.text(x, red + 8.2, f'{base / opt:.2f}× faster', ha='center', va='bottom', fontsize=8.5, color='#444444')
    ax.text(x, -2.5, gpu, ha='center', va='top', fontsize=9.5, fontweight='bold', color='#191919')
    fmt = (lambda v: f'{v:.2f}') if base < 100 else (lambda v: f'{v:,.0f}')
    ax.text(x, -8.8, f'{fmt(base)}→{fmt(opt)} ms', ha='center', va='top', fontsize=8, color='#444444')
    out.append([r['model'], r['intervention'], r['task'], gpu, base, opt, round(red, 2), round(base / opt, 3),
                r['candidates'], r['iterations'], r['horizon'], r['processes'], r['pairs'], did])

# callout on TD-MPC2 A40
xa = -(W + GAP) / 2
ax.annotate('1,147 kernel launches\n→ 1 graph launch (+2)', xy=(xa + W / 2 - 0.01, 80.5), xytext=(0.56, 91),
            fontsize=9.5, fontweight='bold', color='#191919', ha='left', va='center',
            arrowprops=dict(arrowstyle='-|>', color='#555555', lw=1.0, shrinkA=2, shrinkB=2,
                            connectionstyle='arc3,rad=0.12'),
            bbox=dict(boxstyle='round,pad=0.35', fc='#eaf6ec', ec='#008a17', lw=0.9))

ax.set_xticks([0, 1]); ax.set_xticklabels(GROUPS, fontsize=10.5, fontweight='bold')
ax.tick_params(axis='x', length=0, pad=34)
ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 100)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel('Decision latency reduction vs. eager (%)', fontsize=10)
ax.tick_params(axis='y', labelsize=9)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.0f}%'))
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.spines['left'].set_color('#888888'); ax.spines['bottom'].set_color('#888888')
ax.grid(axis='y', color='#dddddd', linewidth=0.6, zorder=0); ax.set_axisbelow(True)
fig.text(0.01, 0.005, 'Paired medians, 3 processes × 30 alternating pairs; outputs bit-identical to eager. '
         '64 candidates, 3 iterations, horizon 5, FP32.', fontsize=7, color='#666666', ha='left', va='bottom')
plt.tight_layout(rect=(0, 0.03, 1, 1))
for ext in ('svg', 'pdf'): fig.savefig(f'optimization_speedups.{ext}', bbox_inches='tight')
fig.savefig('optimization_speedups.png', bbox_inches='tight', dpi=600)
with open('optimization_speedups_data.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['model', 'intervention', 'task', 'gpu', 'baseline_ms', 'optimized_ms', 'reduction_pct', 'speedup_x',
                'candidates', 'iterations', 'horizon', 'processes', 'pairs_per_process', 'dataset_id'])
    w.writerows(out)
for o in out: print(o)
