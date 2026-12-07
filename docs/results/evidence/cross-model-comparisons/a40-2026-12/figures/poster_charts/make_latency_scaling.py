"""Chart 2: planner latency vs. CEM knobs (N candidates, I iterations, H horizon).

Source: docs/results/overview.csv on origin/tdmpc2-profiling-mjbove2
(analysis_scope=primary for A40/H200; A100 rows are the reference set also listed
in A100_REFERENCE.md). Run from the repo root:
    python3 figures/poster_charts/make_latency_scaling.py figures/poster_charts
"""
import csv, io, subprocess, sys, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
REF = 'origin/tdmpc2-profiling-mjbove2:docs/results/overview.csv'
rows = {r['dataset_id']: r for r in csv.DictReader(io.StringIO(
    subprocess.check_output(['git', 'show', REF], text=True)))}

def pts(ids, knob):
    out = []
    for i in ids:
        r = rows[i]
        out.append((int(r[knob]), float(r['latency_ms']), r))
    return sorted(out)

# One line per (model, GPU). Each line sweeps one knob with the others held fixed.
# key: (model, gpu) -> {knob: [dataset ids]}
SERIES = [
    # model, gpu, task, fixed-knob note, {knob: ids}
    ('DINO-WM', 'H200', 'PushT', {
        'candidates': ['arch-dino-h200-grid-n16-i3-h5', 'arch-dino-h200-grid-n64-i3-h5', 'arch-dino-h200-grid-n256-i3-h5'],
        'iterations': ['arch-dino-h200-grid-n64-i1-h5', 'arch-dino-h200-grid-n64-i3-h5', 'arch-dino-h200-grid-n64-i6-h5'],
        'horizon':    ['arch-dino-h200-grid-n64-i3-h3', 'arch-dino-h200-grid-n64-i3-h5', 'arch-dino-h200-grid-n64-i3-h7']}),
    ('DINO-WM', 'A40', 'Reach-v3', {
        'candidates': ['tyler-a40-nov17-candidates16', 'tyler-a40-nov17-comparison', 'tyler-a40-nov17-candidates256'],
        'iterations': ['tyler-a40-nov17-iterations1', 'tyler-a40-nov17-comparison', 'tyler-a40-nov17-iterations6']}),
    ('DINO-WM', 'A100', 'Reach-v3', {
        'candidates': ['tyler-a100-nov16-candidates16', 'tyler-a100-nov16-comparison', 'tyler-a100-nov16-candidates256'],
        'iterations': ['tyler-a100-nov16-iterations1', 'tyler-a100-nov16-comparison', 'tyler-a100-nov16-iterations6']}),
    ('TD-MPC2', 'H200', 'cheetah-run', {
        'candidates': ['arch-td-h200-grid-n64-i3-h5', 'arch-td-h200-grid-n256-i3-h5', 'arch-td-h200-grid-n1024-i3-h5'],
        'iterations': ['arch-td-h200-grid-n64-i3-h5', 'arch-td-h200-grid-n64-i6-h5'],
        'horizon':    ['arch-td-h200-grid-n64-i3-h3', 'arch-td-h200-grid-n64-i3-h5', 'arch-td-h200-grid-n64-i3-h7']}),
    ('TD-MPC2', 'A40', 'cheetah-run', {
        'candidates': ['cyz4-cheetah-a40-n256-i6-h3', 'cyz4-cheetah-a40-n512-i6-h3', 'cyz4-cheetah-a40-n1024-i6-h3'],
        'iterations': ['cyz4-cheetah-a40-n512-i3-h3', 'cyz4-cheetah-a40-n512-i6-h3', 'cyz4-cheetah-a40-n512-i12-h3']}),
    ('TD-MPC2', 'A100', 'cheetah-run', {
        'candidates': ['cyz4-cheetah-a100-n256-i6-h3', 'cyz4-cheetah-a100-n512-i6-h3', 'cyz4-cheetah-a100-n1024-i6-h3'],
        'iterations': ['cyz4-cheetah-a100-n512-i3-h3', 'cyz4-cheetah-a100-n512-i6-h3', 'cyz4-cheetah-a100-n512-i12-h3']}),
]

# Color = model (poster-wide: violet DINO-WM, green TD-MPC2); GPU = line style + marker.
MODEL_COL = {'DINO-WM': '#7b52c9', 'TD-MPC2': '#1a9a62'}
GPU_STYLE = {  # linestyle, marker, linewidth, markersize, alpha
    'H200': ('-', 'o', 2.4, 8.5, 1.0),
    'A40':  ((0, (5, 2)), 's', 2.0, 7.5, 1.0),
    'A100': ((0, (1.2, 1.8)), 'D', 1.5, 6.0, 0.6)}
def style(model, gpu):
    ls, mk, lw, ms, al = GPU_STYLE[gpu]
    caveat = (model, gpu) == ('TD-MPC2', 'H200')
    c = MODEL_COL[model]
    return dict(color=c, ls=ls, marker=mk, lw=lw, ms=ms, alpha=al, mec=c, mew=1.7,
                mfc='white' if caveat else c)
PANELS = [('candidates', 'N  (candidates per iteration)', [16, 64, 256, 1024]),
          ('iterations', 'I  (CEM iterations)', [1, 3, 6, 12]),
          ('horizon', 'H  (planning horizon)', [3, 5, 7])]

plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none', 'pdf.fonttype': 42})
fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.8), dpi=300, sharey=True,
                         gridspec_kw={'width_ratios': [1.25, 1.0, 0.8], 'wspace': 0.08})
table = []
for ax, (knob, xlabel, ticks) in zip(axes, PANELS):
    for model, gpu, task, sweeps in SERIES:
        if knob not in sweeps:
            continue
        p = pts(sweeps[knob], knob)
        xs, ys = [a for a, _, _ in p], [b for _, b, _ in p]
        caveat = (model, gpu) == ('TD-MPC2', 'H200')
        ref = gpu == 'A100'
        ax.plot(xs, ys, zorder=2 if ref else 3, **style(model, gpu))
        for x, y, r in p:
            table.append([knob, model, gpu, task, r['candidates'], r['iterations'], r['horizon'],
                          round(y, 3), r['analysis_scope'], r['status'], r['dataset_id']])
        # ratio annotation at the end of each primary line (end/start latency)
        if not ref and len(xs) > 1:
            ratio = ys[-1] / ys[0]
            ax.annotate(f'{ratio:.1f}×', (xs[-1], ys[-1]), xytext=(7, 0), textcoords='offset points',
                        va='center', ha='left', fontsize=9.5, color='#333333', fontweight='bold')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{int(v)}'))
    lo, hi = ticks[0], ticks[-1]
    ax.set_xlim(lo / 1.35, hi * 1.75)
    ax.set_xlabel(xlabel, fontsize=11.5)
    ax.tick_params(labelsize=10.5)
    ax.grid(which='major', color='#e3e3e3', lw=0.7)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    # proportional-scaling guide (slope 1 on log-log) anchored at the DINO-WM H200 first point
    anchor = pts(SERIES[0][3][knob], knob)[0]
    gx = [lo, hi]
    gy = [anchor[1] * 0.42 * g / anchor[0] for g in gx]
    ax.plot(gx, gy, color='#b5b5b5', lw=1.0, ls=(0, (6, 3)), zorder=1)
    ax.text(gx[-1], gy[-1] * 0.78, '∝ knob', fontsize=8.5, color='#8a8a8a', ha='right', va='top', style='italic')

axes[0].set_ylabel('Planner decision latency (ms, log)', fontsize=11.5)
axes[0].set_ylim(5, 2.2e4)
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
for a, t in zip(axes, ['(a) Candidates N', '(b) Iterations I', '(c) Horizon H']):
    a.set_title(t, fontsize=12, fontweight='bold', loc='left')

# model cluster labels
axes[0].text(18, 4000, 'DINO-WM', fontsize=11, fontweight='bold', color='#333333')
axes[0].text(18, 33, 'TD-MPC2', fontsize=11, fontweight='bold', color='#333333')
axes[2].text(3.0, 90, 'H200 only:\nno A40/A100\nhorizon sweep', fontsize=9, color='#555555', va='top',
             bbox=dict(boxstyle='round,pad=0.35', fc='#f6f6f6', ec='#cccccc', lw=0.7))

# legend: one entry per (model, GPU), labeled by task
handles = []
for model, gpu, task, _ in SERIES:
    caveat = (model, gpu) == ('TD-MPC2', 'H200')
    ref = gpu == 'A100'
    lab = f'{model} · {gpu} · {task}' + (' (ref.)' if ref else '') + (' †' if caveat else '')
    handles.append(Line2D([], [], label=lab, **style(model, gpu)))
fig.legend(handles=handles, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 0.825), frameon=False,
           fontsize=10, handlelength=2.6, columnspacing=1.6)

fig.text(0.075, 0.015,
         'Fixed knobs per line — DINO-WM H200 PushT: N64 · I3 · H5;  DINO-WM A40/A100 Reach-v3: N64 · I3 · H3;  '
         'TD-MPC2 H200 cheetah-run: N64 · I3 · H5;  TD-MPC2 A40/A100 cheetah-run: N512 · I6 · H3.  '
         '\n† Hollow markers: H200 TD-MPC2 grid is report-derived; later runs flagged stationarity failures, so treat it as descriptive, '
         'not a validated scaling curve.\nH200 rows are report-derived; A40 DINO-WM Reach-v3 and TD-MPC2 rows are measured '
         '(mean of 3 process medians); A100 = reference set (TD-MPC2 A100 nearly overlaps A40).  Bold labels = last / first latency.',
         fontsize=8.3, color='#555555', va='bottom', ha='left', linespacing=1.45)
fig.subplots_adjust(left=0.075, right=0.985, top=0.75, bottom=0.2)

os.makedirs(OUT, exist_ok=True)
for ext in ('svg', 'pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'latency_scaling.{ext}'), dpi=300)
with open(os.path.join(OUT, 'latency_scaling_data.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['swept_knob', 'model', 'gpu', 'task', 'N', 'I', 'H', 'latency_ms', 'analysis_scope', 'status', 'dataset_id'])
    w.writerows(table)
print('ok', len(table))
