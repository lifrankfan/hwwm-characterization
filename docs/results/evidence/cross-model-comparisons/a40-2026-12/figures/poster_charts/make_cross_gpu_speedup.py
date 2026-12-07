"""Cross-GPU speedup chart (poster). Data: docs/results/overview.csv on origin/tdmpc2-profiling-mjbove2."""
import csv, io, subprocess, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REF = 'origin/tdmpc2-profiling-mjbove2:docs/results/overview.csv'
OUT = os.path.dirname(os.path.abspath(__file__))
repo = os.path.abspath(os.path.join(OUT, '..', '..'))
rows = {r['dataset_id']: r for r in csv.DictReader(io.StringIO(
    subprocess.check_output(['git', 'show', REF], cwd=repo, text=True)))}
lat = lambda k: float(rows[k]['latency_ms'])

INK, GRAY, GRID = '#1F2328', '#666B73', '#E3E5E8'
C = {'DINO-WM': '#6a4ce2', 'TD-MPC2': '#008a17'}  # violet/green: blue/orange are stage colors in sibling charts

# (model, label, slow_id, fast_id)
left = [
 ('DINO-WM', 'N=64\nI=3\n(baseline)', 'arch-dino-a40-baseline', 'arch-dino-h200-baseline'),
 ('DINO-WM', 'N=16\nI=3', 'arch-dino-a40-grid-n16-i3-h5', 'arch-dino-h200-grid-n16-i3-h5'),
 ('DINO-WM', 'N=64\nI=6', 'arch-dino-a40-grid-n64-i6-h5', 'arch-dino-h200-grid-n64-i6-h5'),
 ('TD-MPC2', 'N=64\nI=3\n(baseline)', 'arch-td-a40-baseline', 'arch-td-h200-baseline'),
 ('TD-MPC2', 'N=1024\nI=3', 'arch-td-a40-grid-n1024-i3-h5', 'arch-td-h200-grid-n1024-i3-h5'),
 ('TD-MPC2', 'N=64\nI=6', 'arch-td-a40-grid-n64-i6-h5', 'arch-td-h200-grid-n64-i6-h5'),
]
right = [('DINO-WM', lab, f'tyler-a40-nov17-{s}', f'tyler-a100-nov16-{s}') for lab, s in [
 ('N=16\nI=3', 'candidates16'), ('N=64\nI=3', 'comparison'), ('N=256\nI=3', 'candidates256'),
 ('N=64\nI=1', 'iterations1'), ('N=64\nI=6', 'iterations6'), ('N=300\nI=10\nH=5 native', 'native')]]
right += [('TD-MPC2', lab, f'cyz4-cheetah-a40-{s}', f'cyz4-cheetah-a100-{s}') for lab, s in [
 ('N=256\nI=6', 'n256-i6-h3'), ('N=512\nI=6', 'n512-i6-h3'), ('N=1024\nI=6', 'n1024-i6-h3'),
 ('N=512\nI=3', 'n512-i3-h3'), ('N=512\nI=12', 'n512-i12-h3')]]

with open(os.path.join(OUT, 'cross_gpu_speedup_data.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['comparison', 'model', 'task', 'config', 'slow_gpu', 'slow_latency_ms', 'fast_gpu', 'fast_latency_ms', 'speedup', 'slow_id', 'fast_id'])
    for name, s in [('H200 vs A40', left), ('A100 vs A40', right)]:
        for m, lab, a, b in s:
            w.writerow([name, m, rows[a]['task'], lab.replace('\n', ' '), rows[a]['gpu'], lat(a), rows[b]['gpu'], lat(b), round(lat(a)/lat(b), 3), a, b])

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 20, 'axes.edgecolor': GRAY,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': GRAY, 'svg.fonttype': 'none'})
fig, axes = plt.subplots(1, 2, figsize=(26, 9), sharey=True, gridspec_kw={'width_ratios': [6.6, 11.6], 'wspace': 0.05})
YMAX = 4.2

def panel(ax, series, title, gap_after=None):
    x, pos = 0.0, []
    for i, s in enumerate(series):
        pos.append(x); x += 1.0
        if gap_after is not None and i == gap_after: x += 0.6
    for p, (m, lab, a, b) in zip(pos, series):
        v = lat(a) / lat(b)
        ax.bar(p, v, width=0.78, color=C[m], edgecolor='white', linewidth=2, zorder=3)
        ax.text(p, v + 0.06, f'{v:.2f}×', ha='center', va='bottom', fontsize=20, fontweight='bold', color=INK, zorder=4)
    ax.set_xticks(pos); ax.set_xticklabels([s[1] for s in series], fontsize=17, linespacing=1.2)
    ax.axhline(1.0, color=INK, lw=1.8, ls=(0, (5, 4)), zorder=2)
    ax.set_ylim(0, YMAX); ax.set_xlim(pos[0] - 0.6, pos[-1] + 0.6)
    ax.yaxis.grid(True, color=GRID, lw=1.2, zorder=0); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_title(title, fontsize=23, fontweight='bold', color=INK, pad=16, loc='left')
    return pos

pl = panel(axes[0], left, '(a) H200 over A40', gap_after=2)
axes[0].text((pl[0]+pl[2])/2, YMAX-0.12, 'DINO-WM · PushT', ha='center', va='top', fontsize=17, color=GRAY)
axes[0].text((pl[3]+pl[5])/2, YMAX-0.12, 'TD-MPC2 · cheetah-run', ha='center', va='top', fontsize=17, color=GRAY)
pr = panel(axes[1], right, '(b) A100 over A40', gap_after=5)
axes[1].text((pr[0]+pr[5])/2, YMAX-0.12, 'DINO-WM · Reach-v3', ha='center', va='top', fontsize=17, color=GRAY)
axes[1].text((pr[6]+pr[-1])/2, YMAX-0.12, 'TD-MPC2 · cheetah-run', ha='center', va='top', fontsize=17, color=GRAY)
axes[0].set_ylabel('Speedup  (A40 latency ÷ other GPU latency)', fontsize=20)
axes[1].tick_params(axis='y', left=False)
fig.legend(handles=[Patch(color=C['DINO-WM'], label='DINO-WM'), Patch(color=C['TD-MPC2'], label='TD-MPC2')],
           loc='upper right', bbox_to_anchor=(0.985, 1.0), ncol=2, frameon=False, fontsize=19)
fig.text(0.055, 0.015, 'Per-decision planning latency, FP32 (TF32 off), mean of 3 process medians. H = 5 in (a), H = 3 in (b) unless noted. (b) TD-MPC2: cyz4 cheetah-run runs. '
         'N = candidates, I = CEM/MPPI iterations.', fontsize=13, color=GRAY, ha='left', va='bottom')
fig.subplots_adjust(left=0.055, right=0.99, top=0.88, bottom=0.19)
for ext in ('svg', 'pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'cross_gpu_speedup.{ext}'), dpi=300 if ext == 'png' else None)
print(open(os.path.join(OUT, 'cross_gpu_speedup_data.csv')).read())
