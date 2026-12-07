"""GPU-time breakdown, compute-side vs memory-side, from measured Nsight Compute counters.

DINO-WM PushT: A40, N64 I3 H3, top-k 30, strict FP32 (job 24884572, 2,088 kernels).
DINO-WM Reach-v3: A40, N64 E8 I3 H3, strict FP32 (job 24885283, 2,120 kernels). Every kernel of one
  decision was replayed by ncu (2,088/2,088) and joined to the nsys native timeline; weight =
  native kernel time, side = kernel AI (scalar FP32 FLOP / DRAM byte) vs the A40 ridge.
TD-MPC2 Reach-v2: A40, N512 I6 H3 (Michael's ncu + nsys, mjbove2), carried over from the previous
  chart's data CSV. TD-MPC2 Cheetah-run: A40, N512 I6 H3 (cyz4 completion run, job 24128697),
  computed here from counter_kernels.csv + stage_launch_mapping.csv with the same mapping/ridge.
Usage: python make_chart_v2.py <pusht kernels.csv> <reach kernels.csv> <previous data.csv>
                               <cheetah counter_kernels.csv> <cheetah stage_launch_mapping.csv> <outdir>
"""
import csv, collections, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from matplotlib.patches import Patch
PUSHT, REACH, OLD, CH_K, CH_M, OUT = sys.argv[1:7]
RIDGE = 22211182121682.77 / 561717096737.3928  # 39.54 FLOP/B, Michael's A40 strict-FP32 roofs
STAGES = ['Encoder', 'Dynamics / predictor', 'Reward + value heads', 'Policy prior', 'Planner overhead']
COL = {'Encoder': '#257de0', 'Dynamics / predictor': '#f47230', 'Reward + value heads': '#00b894',
       'Policy prior': '#f2a600', 'Planner overhead': '#ee7fac'}

def dino_stage(s):
    s = s or ''
    if s in ('goal_encode', 'wm/initial_encode',                                   # PushT names
             'encode_goal', 'encode_observation', 'encode_proprioception'): return 'Encoder'  # Reach names
    if s.startswith(('wm/predict_', 'wm/action_replace_concat_', 'wm/final_concat')): return 'Dynamics / predictor'
    if s in ('predict_window', 'encode_actions', 'candidate_rollout'): return 'Dynamics / predictor'
    return 'Planner overhead'  # CEM sampling, objective/scoring, sort/top-k, distribution update

def dino(path):
    d = collections.defaultdict(float)
    for r in csv.DictReader(open(path)):
        if r['side'] not in ('compute', 'memory'): raise ValueError('unclassified kernel ' + r['ncu_id'])
        d[(dino_stage(r['stage']), 'C' if r['side'] == 'compute' else 'M')] += float(r['native_s']) * 1e3
    return d

dn, dr = dino(PUSHT), dino(REACH)
td = collections.defaultdict(float)
for r in csv.DictReader(open(OLD)):
    if r['model'].startswith('TD-MPC2'):
        td[(r['stage'], 'C' if r['bound'] == 'compute' else 'M')] += float(r['gpu_time_ms_per_decision'])

TDMAP = {'encode': 'Encoder', 'rollout_dynamics': 'Dynamics / predictor', 'prior_dynamics': 'Dynamics / predictor',
         'rollout_reward': 'Reward + value heads', 'reward_decode': 'Reward + value heads', 'terminal_q': 'Reward + value heads',
         'prior_policy': 'Policy prior', 'terminal_policy': 'Policy prior'}  # same mapping as make_chart.py

def tdmpc2(kpath, mpath, n='512'):
    K = {(r['leaf_stage_id'], r['ordinal'], r['kernel_mangled'], r['grid'], r['block']): r
         for r in csv.DictReader(open(kpath)) if r['device'] == 'a40' and r['num_samples'] == n}
    M = [r for r in csv.DictReader(open(mpath)) if r['device'] == 'a40' and r['num_samples'] == n]
    calls = len({r['call_id'] for r in M}); d = collections.defaultdict(float)
    for r in M:
        c = K[(r['leaf_stage_id'], r['ordinal'], r['kernel_mangled'], r['grid'], r['block'])]
        cls = 'C' if c['AI'] and float(c['AI']) >= RIDGE else 'M'
        d[(TDMAP.get(r['leaf_stage_id'], 'Planner overhead'), cls)] += int(r['duration_ns']) / calls / 1e6
    return d

tc = tdmpc2(CH_K, CH_M)
rows = [('DINO-WM · PushT', 'N64 · I3 · H3', dn), ('DINO-WM · Reach-v3', 'N64 · I3 · H3', dr),
        ('TD-MPC2 · Reach-v2', 'N512 · I6 · H3', td), ('TD-MPC2 · Cheetah-run', 'N512 · I6 · H3', tc)]
table = []
fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=200)
plt.rcParams['hatch.linewidth'] = 0.8
for y, (name, dims, d) in enumerate(rows):
    tot = sum(d.values()); left = 0
    for cls in ('C', 'M'):
        start = left
        for s in STAGES:
            v = d.get((s, cls), 0) / tot * 100
            table.append([name + ' (' + dims + ')', s, 'compute' if cls == 'C' else 'memory', round(d.get((s, cls), 0), 4), round(v, 2)])
            if v <= 0: continue
            ax.barh(y, v, left=left, height=0.55, color=COL[s], edgecolor='#333333' if cls == 'M' else 'white',
                    linewidth=0.6 if cls == 'M' else 1.0, hatch='////' if cls == 'M' else None)
            if v >= 4:
                ax.text(left + v / 2, y, f'{v:.1f}', ha='center', va='center', fontsize=8.5, fontweight='bold',
                        color='white' if (s == 'Encoder' and cls == 'C') else '#191919',
                        bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.75) if cls == 'M' else None)
            left += v
        if left > start:
            ax.text((start + left) / 2, y + 0.42, ('Comp: ' if cls == 'C' else 'Mem: ') + f'{left - start:.1f}%',
                    ha='center', va='center', fontsize=8, color='#444444')
ax.set_yticks(range(len(rows))); ax.set_yticklabels([''] * len(rows))
lab = blended_transform_factory(ax.transAxes, ax.transData)
for y, (name, dims, _) in enumerate(rows):
    ax.text(-0.015, y - 0.09, name, transform=lab, ha='right', va='center', fontsize=9, fontweight='bold')
    ax.text(-0.015, y + 0.17, dims, transform=lab, ha='right', va='center', fontsize=8, color='#444444')
ax.set_title('GPU time by stage: compute- vs memory-side on NVIDIA A40 (strict FP32)', fontsize=10, fontweight='bold', pad=34)
ax.set_ylim(len(rows) - 0.25, -0.55); ax.set_xlim(0, 100)
ax.set_xlabel('Fraction of total GPU kernel time (%)', fontsize=9)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.grid(axis='x', color='#dddddd', linewidth=0.6); ax.set_axisbelow(True)
h = [Patch(facecolor=COL[s], label=s) for s in STAGES] + [
    Patch(facecolor='white', edgecolor='#333', label=f'Compute-side (AI ≥ {RIDGE:.1f})'),
    Patch(facecolor='white', edgecolor='#333', hatch='////', label=f'Memory-side (AI < {RIDGE:.1f})')]
ax.legend(handles=h, ncol=4, fontsize=7.0, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False,
          handlelength=1.6, columnspacing=0.9)
fig.text(0.01, -0.02, 'N = candidates, I = CEM iterations, H = horizon. Nsight Compute per-kernel arithmetic intensity vs the A40 ridge, '
         'weighted by native kernel time;\nevery kernel of one decision for DINO-WM, every kernel matched to counters for TD-MPC2.', fontsize=6.3, color='#555555')
plt.tight_layout()
fig.savefig(OUT + '/gpu_time_breakdown.png', bbox_inches='tight'); fig.savefig(OUT + '/gpu_time_breakdown.svg', bbox_inches='tight')
with open(OUT + '/gpu_time_breakdown_data.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['model', 'stage', 'bound', 'gpu_time_ms_per_decision', 'pct_of_total']); w.writerows(table)
for name, dims, d in rows:
    print(name, dims, 'total ms', round(sum(d.values()), 2), {f'{s}|{c}': round(v, 3) for (s, c), v in sorted(d.items())})
