"""Peak GPU memory vs number of planning candidates N (log-log).
Data: docs/results/memory.csv on origin/tdmpc2-profiling-mjbove2 (read via git show).
Run from repo root:  python3 figures/poster_charts/make_memory_chart.py figures/poster_charts
"""
import csv, io, subprocess, sys, statistics, math
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
REF = 'origin/tdmpc2-profiling-mjbove2:docs/results/memory.csv'
rows = list(csv.DictReader(io.StringIO(subprocess.check_output(['git', 'show', REF], text=True))))
GiB = 2**30
A40_CAP = 48  # GiB (A40: 48 GB GDDR6)

def pick(prefix, first_only=False):
    """Peak allocated per N for dataset ids starting with prefix. Repeats are identical except
    'comparison' (N=64), which logs two values per run; we use the first (the sweep's own baseline)."""
    by = {}
    for r in rows:
        if r['dataset_id'].startswith(prefix):
            by.setdefault(int(r['candidates']), []).append(float(r['peak_allocated_bytes']))
    return by

tyler = {}
for tag in ('candidates16', 'comparison', 'candidates256'):
    for n, v in pick('tyler-a40-nov17-' + tag).items():
        tyler[n] = v[0] if tag == 'comparison' else statistics.median(v)
arch = {n: v[0] for n, v in pick('arch-dino-h200-grid-n').items() if n in (16, 64, 256)}
arch = {n: [float(r['peak_allocated_bytes']) for r in rows if r['dataset_id'] == f'arch-dino-h200-grid-n{n}-i3-h5'][0] for n in (16, 64, 256)}
td = {n: statistics.median(v) for n, v in pick('td-reach-a40-n').items()}

SERIES = [
    ('DINO-WM · A40 · Reach (H=3)', tyler, '#6a4ce2', 'o', '-'),
    ('DINO-WM · H200 · PushT (H=5)', arch, '#6a4ce2', 's', (0, (4, 2))),
    ('TD-MPC2 · A40 · Reach (H=3)', td, '#008a17', 'D', '-'),
]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none', 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(15, 9))
table = []
for label, d, c, m, ls in SERIES:
    ns = sorted(d); ys = [d[n] / GiB for n in ns]
    hollow = ls != '-'
    ax.plot(ns, ys, color=c, marker=m, ls=ls, lw=4, ms=16 if hollow else 14, mfc='white' if hollow else c, mew=3,
            label=label, zorder=4 if hollow else 3)
    for n, y in zip(ns, ys):
        table.append([label, n, round(d[n]), round(y, 4)])

# power-law fit to DINO-WM A40 and extrapolation to capacity
ns = sorted(tyler); lx = [math.log(n) for n in ns]; ly = [math.log(tyler[n] / GiB) for n in ns]
k = (ly[-1] - ly[0]) / (lx[-1] - lx[0]); b = ly[-1] - k * lx[-1]
n_cap = math.exp((math.log(A40_CAP) - b) / k)
xs = [256, n_cap]
ax.plot(xs, [math.exp(b) * x**k for x in xs], color='#6a4ce2', ls=':', lw=3.5, zorder=2)
ax.plot([n_cap], [A40_CAP], marker='X', ms=22, color='#c0392b', mec='white', mew=1.5, zorder=5)
ax.text(n_cap * 1.04, A40_CAP * 0.62, f'Out of memory at\nN ≈ {round(n_cap, -1):.0f} (extrapolated)',
        ha='center', va='top', fontsize=18, color='#191919', fontweight='bold')
td_ns = sorted(td); slope_td = math.log(td[td_ns[-1]] / td[td_ns[0]]) / math.log(td_ns[-1] / td_ns[0])
ax.text(1024, td[1024] / GiB * 1.5, f'99 MB at N = 1024\nslope ≈ {slope_td:.2f}', ha='center', va='bottom', fontsize=18, color='#006b12')
ax.text(34, 1.25, f'slope ≈ {k:.2f}\n(≈ linear in N)', ha='left', va='top', fontsize=18, color='#4a32b0')
ratio = tyler[256] / td[256]
ax.annotate('', xy=(256, td[256] / GiB * 1.12), xytext=(256, tyler[256] / GiB * 0.88),
            arrowprops=dict(arrowstyle='<|-|>', color='#666', lw=2, mutation_scale=22))
ax.text(240, math.sqrt(td[256] * tyler[256]) / GiB, f'~{round(ratio,-1):.0f}× less\nmemory at\nN = 256', ha='right', va='center',
        fontsize=19, color='#333', fontweight='bold')

ax.axhline(A40_CAP, color='#c0392b', lw=3, ls='--', zorder=1)
ax.text(13, A40_CAP * 1.1, 'A40 capacity (48 GB)', color='#c0392b', fontsize=19, fontweight='bold', va='bottom', ha='left')
ax.set_xscale('log', base=2); ax.set_yscale('log')
ax.xaxis.set_major_locator(FixedLocator([16, 32, 64, 128, 256, 512, 1024])); ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(['16', '32', '64', '128', '256', '512', '1024'])
yt = [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_minor_locator(NullLocator())
ax.set_yticklabels([f'{v*1000:g} MB' if v < 1 else f'{v:g} GB' for v in yt])
ax.set_xlim(12, 1400); ax.set_ylim(0.03, 110)
ax.set_xlabel('Number of planning candidates N  (log scale)', fontsize=21, labelpad=10)
ax.set_ylabel('Peak GPU memory allocated  (log scale)', fontsize=21, labelpad=10)
ax.tick_params(labelsize=19, length=6, width=1.2)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
for sp in ('left', 'bottom'): ax.spines[sp].set_linewidth(1.2)
ax.grid(color='#e3e3e3', lw=1.0); ax.set_axisbelow(True)
ax.legend(fontsize=18, loc='upper left', bbox_to_anchor=(0.0, 0.86), frameon=False, handlelength=3.0, labelspacing=0.6)
fig.text(0.01, -0.02, 'FP32, TF32 off; PyTorch peak allocated bytes per planning decision. DINO-WM I=3; TD-MPC2 I=6. '
         'A40 and H200 DINO-WM curves overlap (<3% apart).', fontsize=13, color='#666', ha='left', va='top')
plt.tight_layout()
for ext in ('png', 'svg', 'pdf'):
    fig.savefig(f'{OUT}/peak_memory_vs_candidates.{ext}', bbox_inches='tight', dpi=300 if ext == 'png' else None)
with open(f'{OUT}/peak_memory_vs_candidates_data.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['series', 'candidates', 'peak_allocated_bytes', 'peak_allocated_GiB']); w.writerows(table)
print('dino slope', k, 'n_cap', n_cap, 'td slope', slope_td, 'ratio256', ratio)
for t in table: print(t)
