"""Kernel-category GPU-time breakdown + measured roofline, DINO-WM vs TD-MPC2 on one A40.

Every number comes from Nsight Compute counters joined to Nsight Systems native kernel times:
  DINO-WM PushT     N64 I3 H3, topk30, strict FP32   job 24884572  (all 2,088 kernels of one decision)
  DINO-WM Reach-v3  N64 E8 I3 H3, strict FP32        job 24885283  (all 2,120 kernels of one decision)
  TD-MPC2 Reach-v2  N512 I6 H3, strict FP32          mjbove2 2026-10-18-completion (3 decisions, every kernel matched)
  TD-MPC2 Cheetah   N512 I6 H3, strict FP32          cyz4 2026-11-18 completion, job 24128697 (same)
Time weight = native nsys kernel duration. FLOPs = fadd+fmul+2*ffma (scalar FP32), bytes = DRAM read+write,
throughput = FLOPs / ncu cold-cache replay time. Categories are assigned from the kernel symbol name only.
Usage: python make_kernel_mix_roofline.py <dino_pusht kernels.csv> <dino_reach kernels.csv>
         <td_reach counter_kernels.csv> <td_reach stage_launch_mapping.csv>
         <td_cheetah counter_kernels.csv> <td_cheetah stage_launch_mapping.csv> <outdir>
"""
import collections, csv, re, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

P_PUSHT, P_REACH, TR_K, TR_M, TC_K, TC_M, OUT = sys.argv[1:8]
PEAK, BW = 22211182121682.77, 561717096737.3928   # A40 strict FP32 roofs (Michael's roofs.csv)
RIDGE = PEAK / BW
CATS = ['GEMM', 'Conv', 'Attention/Flash', 'Normalization', 'Elementwise/Activation', 'Reduction/Softmax', 'Other']
CCOL = {'GEMM': '#9aaee0', 'Conv': '#b5c77a', 'Attention/Flash': '#e3a091', 'Normalization': '#e9cd7c',
        'Elementwise/Activation': '#9fd3d1', 'Reduction/Softmax': '#a37fd6', 'Other': '#a9a9a9'}

def category(name):
    n = name.lower()
    if 'conv' in n: return 'Conv'                                    # cudnn/implicit/precomputed convolve
    if re.search(r'flash|fmha|attention|sdpa', n): return 'Attention/Flash'
    if re.search(r'gemm|gemv|splitkreduce', n): return 'GEMM'        # sgemm, gemvx, cuBLAS split-K reduce
    if re.search(r'layer_norm|batch_norm|group_norm|rms_?norm', n): return 'Normalization'
    if re.search(r'softmax|reduce_kernel|topk|sort|cub', n): return 'Reduction/Softmax'
    if re.search(r'elementwise|catarray|copy|fill|gelu|mish|silu|distribution|rangefactor|index', n):
        return 'Elementwise/Activation'
    return 'Other'                                                   # e.g. bicubic/bilinear upsample

# ---------------------------------------------------------------- load
def dino(path):
    def stage(s):
        if s in ('goal_encode', 'wm/initial_encode', 'encode_goal', 'encode_observation', 'encode_proprioception'):
            return 'Encoder'
        if s.startswith(('wm/predict_', 'wm/action_replace_concat_', 'wm/final_concat')) or \
           s in ('predict_window', 'encode_actions', 'candidate_rollout'):
            return 'Predictor'
        return 'Planner'
    out = []
    for r in csv.DictReader(open(path)):
        out.append(dict(name=r['kernel'], stage=stage(r['stage'] or ''), t=float(r['native_s']),
                        flops=float(r['flops']), bytes=float(r['dram_bytes']), replay=float(r['replay_s'])))
    return out

TDMAP = {'encode': 'Encoder', 'rollout_dynamics': 'Dynamics', 'prior_dynamics': 'Dynamics',
         'rollout_reward': 'Reward + Q', 'reward_decode': 'Reward + Q', 'terminal_q': 'Reward + Q',
         'prior_policy': 'Policy prior', 'terminal_policy': 'Policy prior'}

def tdmpc2(kpath, mpath, n='512'):
    K = {(r['leaf_stage_id'], r['ordinal'], r['kernel_mangled'], r['grid'], r['block']): r
         for r in csv.DictReader(open(kpath)) if r['device'] == 'a40' and r['num_samples'] == n}
    M = [r for r in csv.DictReader(open(mpath)) if r['device'] == 'a40' and r['num_samples'] == n]
    calls = len({r['call_id'] for r in M})
    out = []
    for r in M:  # every native kernel launch, joined to its counter representative (fails loudly if missing)
        c = K[(r['leaf_stage_id'], r['ordinal'], r['kernel_mangled'], r['grid'], r['block'])]
        out.append(dict(name=r['kernel_mangled'] or r['kernel_name'], stage=TDMAP.get(r['leaf_stage_id'], 'Planner'),
                        t=int(r['duration_ns']) * 1e-9 / calls, flops=float(c['scalar_fp32_flops']) / calls,
                        bytes=float(c['dram_total_bytes']) / calls, replay=float(c['duration_s']) / calls))  # per decision
    return out

W = [('DINO-WM · PushT', 'N64 · I3 · H3', dino(P_PUSHT), ['Encoder', 'Predictor', 'Planner']),
     ('DINO-WM · Reach-v3', 'N64 · I3 · H3', dino(P_REACH), ['Encoder', 'Predictor', 'Planner']),
     ('TD-MPC2 · Reach-v2', 'N512 · I6 · H3', tdmpc2(TR_K, TR_M), ['Encoder', 'Dynamics', 'Reward + Q', 'Policy prior', 'Planner']),
     ('TD-MPC2 · Cheetah-run', 'N512 · I6 · H3', tdmpc2(TC_K, TC_M), ['Encoder', 'Dynamics', 'Reward + Q', 'Policy prior', 'Planner'])]
for _, _, ks, _ in W:
    for k in ks: k['cat'] = category(k['name']); k['side'] = 'C' if k['bytes'] > 0 and k['flops'] / k['bytes'] >= RIDGE else 'M'

def fmt_share(v):
    return '<0.1%' if v < 0.1 else f'{v:.1f}%'

# ---------------------------------------------------------------- figure 1: kernel mix
table = []
fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), dpi=200)
for ax, (title, dims, ks, stages) in zip(axes.flat, W):
    total = sum(k['t'] for k in ks)
    rows = [('Total', ks)] + [(s, [k for k in ks if k['stage'] == s]) for s in stages]
    for y, (label, sub) in enumerate(rows):
        T = sum(k['t'] for k in sub); left = 0
        share = 100 * T / total
        for c in CATS:
            v = 100 * sum(k['t'] for k in sub if k['cat'] == c) / T if T else 0
            table.append([title, dims, label, round(share, 3), c, round(v, 2)])
            if v <= 0: continue
            ax.barh(y, v, left=left, color=CCOL[c], height=0.72, edgecolor='white', linewidth=0.4)
            if v >= 10: ax.text(left + v / 2, y, f'{v:.0f}%', ha='center', va='center', fontsize=7.5, fontweight='bold')
            left += v
        comp = 100 * sum(k['t'] for k in sub if k['side'] == 'C') / T if T else 0
        ax.text(101.5, y, f'{comp:.0f}%', va='center', fontsize=7, color='#333')
        table[-1].append(None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] if r[0] == 'Total' else f"{r[0]} ({fmt_share(100*sum(k['t'] for k in r[1])/total)})" for r in rows], fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_title(f'{title}\n', fontsize=10, fontweight='bold', pad=2)
    ax.text(0.5, 1.02, f'{dims}  ·  {total*1e3:,.1f} ms GPU kernel time / decision', transform=ax.transAxes, ha='center', fontsize=7.5, color='#444')
    ax.text(101.5, -0.75, 'comp-\nside', fontsize=6, color='#333', va='bottom')
    ax.set_xlabel('GPU time (%)', fontsize=8); ax.tick_params(axis='x', labelsize=7.5)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
fig.legend(handles=[Patch(facecolor=CCOL[c], label=c) for c in CATS], ncol=4, loc='upper center', fontsize=8, frameon=True,
           bbox_to_anchor=(0.5, 1.03))
fig.suptitle('Kernel-category GPU time per stage, NVIDIA A40 (strict FP32)', y=1.075, fontsize=11, fontweight='bold')
fig.text(0.01, -0.035, 'Measured: Nsight Systems native kernel time per decision; category from kernel symbol name. '
         'Stage share of total in parentheses. Right column: % of stage time in kernels with AI ≥ 39.5 FLOP/B (A40 ridge).\n'
         'No fused/flash attention kernels were dispatched: DINO-WM attention runs as SGEMM + softmax kernels '
         '(counted under GEMM and Reduction/Softmax). "Other" is image resize (bicubic/bilinear upsample).', fontsize=6.5, color='#555')
plt.tight_layout(h_pad=2.2, w_pad=3)
fig.savefig(OUT + '/kernel_mix_a40.png', bbox_inches='tight'); fig.savefig(OUT + '/kernel_mix_a40.svg', bbox_inches='tight')
with open(OUT + '/kernel_mix_a40_data.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['workload', 'settings', 'row', 'row_share_of_total_pct', 'category', 'pct_of_row_time'])
    w.writerows([r[:6] for r in table])

# ---------------------------------------------------------------- figure 2: roofline
SPEC_PEAK, SPEC_BW = 37.4e12, 696e9   # NVIDIA A40 datasheet: FP32 37.4 TFLOP/s, GDDR6 696 GB/s
SMARK = {'Encoder': 'o', 'Predictor': 's', 'Dynamics': 's', 'Reward + Q': 'D', 'Policy prior': '^', 'Planner': 'v'}
fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.4), dpi=200, sharex=True, sharey=True)
ai = np.logspace(-3, 3, 400)
rows2 = []; above = []
for ax, (title, dims, ks, stages) in zip(axes.flat, W):
    ax.plot(ai, np.minimum(PEAK, ai * BW) / 1e12, color='#222', lw=1.4)
    ax.plot(ai, np.minimum(SPEC_PEAK, ai * SPEC_BW) / 1e12, color='#222', lw=0.9, ls='--')
    ax.axvline(RIDGE, color='#888', ls=':', lw=0.9)
    ax.text(RIDGE * 1.1, 1.3e-3, f'ridge {RIDGE:.1f}', fontsize=6.5, color='#666', rotation=90, va='bottom')
    ax.text(250, PEAK / 1e12 * 0.72, f'{PEAK/1e12:.1f}', fontsize=6.5, color='#222', ha='center')
    ax.text(250, SPEC_PEAK / 1e12 * 1.12, f'{SPEC_PEAK/1e12:.1f}', fontsize=6.5, color='#222', ha='center')
    agg = collections.defaultdict(lambda: [0., 0., 0., 0.])
    tot = sum(k['t'] for k in ks); nz = 0.
    for k in ks:
        if k['flops'] <= 0 or k['bytes'] <= 0: nz += k['t']; continue   # cannot sit on a log-log roofline
        a = agg[(k['name'], k['stage'], k['cat'], round(k['flops']), round(k['bytes']))]
        a[0] += k['t']; a[1] += k['flops']; a[2] += k['bytes']; a[3] += k['replay']
    over_m = over_s = 0.
    for (name, st, cat, _, _), (t, f, b, rp) in agg.items():
        x, y = f / b, f / rp
        ax.scatter(x, y / 1e12, s=4 + 500 * t / tot, color=CCOL[cat], alpha=0.6, edgecolors='none')
        if y > min(PEAK, x * BW) * 1.02: over_m += t
        if y > min(SPEC_PEAK, x * SPEC_BW) * 1.02: over_s += t; above.append((title, name[:60], x, y / 1e12))
    for st in stages:
        sub = [k for k in ks if k['stage'] == st]
        F = sum(k['flops'] for k in sub); B = sum(k['bytes'] for k in sub); R = sum(k['replay'] for k in sub)
        T = sum(k['t'] for k in sub)
        if F <= 0 or B <= 0: continue
        if T / tot >= 0.005:
            ax.scatter(F / B, F / R / 1e12, s=110, marker=SMARK[st], facecolor='none', edgecolors='#000', linewidths=1.7, zorder=5)
        rows2.append([title, dims, st, round(100 * T / tot, 3), F / B, F / R / 1e12,
                      100 * (F / R) / min(PEAK, F / B * BW), 100 * (F / R) / min(SPEC_PEAK, F / B * SPEC_BW)])
    ax.text(0.02, 0.97, f'zero-FLOP kernels (not plotted): {100*nz/tot:.1f}% of time\n'
            f'above measured roof: {100*over_m/tot:.1f}% · above datasheet roof: {100*over_s/tot:.1f}%',
            transform=ax.transAxes, fontsize=6.5, va='top', color='#444')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1e-3, 1e3); ax.set_ylim(1e-3, 60)
    ax.set_title(f'{title}   ({dims})', fontsize=9, fontweight='bold')
    ax.grid(which='major', color='#eee', lw=0.6); ax.tick_params(labelsize=7.5)
for ax in axes[1]: ax.set_xlabel('Arithmetic intensity (scalar FP32 FLOP / DRAM byte)', fontsize=8)
for ax in axes[:, 0]: ax.set_ylabel('Achieved TFLOP/s (ncu replay)', fontsize=8)
fig.legend(handles=[Patch(facecolor=CCOL[c], label=c) for c in CATS if c not in ('Conv', 'Attention/Flash')] +
           [plt.Line2D([], [], marker=m, ls='', mfc='none', mec='#000', ms=7, label=s + ' (stage)') for s, m in
            [('Encoder', 'o'), ('Predictor / Dynamics', 's'), ('Reward + Q', 'D'), ('Policy prior', '^'), ('Planner', 'v')]] +
           [plt.Line2D([], [], color='#222', lw=1.4, label=f'Measured roof ({PEAK/1e12:.1f} TFLOP/s, {BW/1e9:.0f} GB/s)'),
            plt.Line2D([], [], color='#222', lw=0.9, ls='--', label='A40 datasheet roof (37.4 TFLOP/s, 696 GB/s)')],
           ncol=4, loc='upper center', fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.suptitle('Measured roofline per kernel and per stage, NVIDIA A40 (strict FP32)', y=1.09, fontsize=11, fontweight='bold')
fig.text(0.01, -0.03, 'Dots: unique kernels, area proportional to native kernel time. Outlined markers: stage aggregates '
         '(total FLOP / total DRAM bytes, total FLOP / total replay time); stages under 0.5% of time not drawn.\n'
         'Nsight Compute with --cache-control all (cold L2) and --clock-control none. Solid roof = the measured strict-FP32 SGEMM '
         'and stream-copy calibration used for the 39.5 FLOP/B ridge; dashed = datasheet.', fontsize=6.5, color='#555')
plt.tight_layout()
fig.savefig(OUT + '/roofline_a40.png', bbox_inches='tight'); fig.savefig(OUT + '/roofline_a40.svg', bbox_inches='tight')
with open(OUT + '/roofline_a40_stage_points.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['workload', 'settings', 'stage', 'share_of_kernel_time_pct', 'AI_flop_per_byte', 'TFLOPs_replay',
                                   'pct_of_measured_roof', 'pct_of_datasheet_roof'])
    w.writerows(rows2)
for r in rows2: print(r[0], r[2], f'share {r[3]:.2f}%  AI {r[4]:.1f}  {r[5]:.2f} TFLOP/s  measured-roof {r[6]:.0f}%  datasheet-roof {r[7]:.0f}%')
print('kernels above datasheet roof:', len(above)); [print('  ', a) for a in above[:10]]
for title, dims, ks, _ in W:
    T = sum(k['t'] for k in ks)
    print(title, {c: round(100 * sum(k['t'] for k in ks if k['cat'] == c) / T, 1) for c in CATS})
