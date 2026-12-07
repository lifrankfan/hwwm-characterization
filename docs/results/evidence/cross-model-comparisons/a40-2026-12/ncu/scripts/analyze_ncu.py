#!/usr/bin/env python3
"""Time-weighted per-stage roofline classification for DINO-WM Reach-v3 on A40.

Method follows Michael's TD-MPC2 completion analysis (tdmpc2-profiling-mjbove2):
  * scalar FP32 FLOPs = fadd + fmul + 2*ffma   (TF32 disabled, so SGEMM is scalar)
  * DRAM bytes        = dram__bytes_read + dram__bytes_write (cold-cache kernel replay)
  * roofs: A40 strict FP32, 22.21 TFLOP/s and 561.7 GB/s -> ridge 39.54 FLOP/B
  * a kernel is compute-side if AI >= ridge, memory-side if AI < ridge
Differences: every kernel in the profiled range is counted (no representatives),
and the time weight is each kernel's *native* duration from the matching nsys pass.

Stdlib only. Inputs: ncu raw CSV (--page raw --csv --print-units base
--print-kernel-base mangled) and the nsys SQLite export of the same decision.
"""
import argparse
import csv
import json
import re
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

A40_COMPUTE = 22211182121682.77  # FLOP/s, mjbove2 roofs.csv (a40, strict_fp32)
A40_BW = 561717096737.3928       # byte/s
GROUP = {  # poster colours. Reach-v3 (Tyler's Regions) and PushT (Varun's staged_plan) names.
    'encode_goal': 'Encode', 'encode_observation': 'Encode', 'encode_proprioception': 'Encode',
    'predict_window': 'Rollout / prediction', 'encode_actions': 'Rollout / prediction',
    'candidate_rollout': 'Rollout / prediction',
    'goal_encode': 'Encode', 'wm/initial_encode': 'Encode',
    'wm/predict_final': 'Rollout / prediction', 'wm/final_concat_separate': 'Rollout / prediction',
    'world_model_rollout': 'Rollout / prediction',
}
GROUP_PREFIX = {'wm/predict_step_': 'Rollout / prediction', 'wm/action_replace_concat_': 'Rollout / prediction'}
LABEL = re.compile(r'([a-z_]+)/iteration=(-?\d+)/step=(-?\d+)')
PUSHT_ITER = re.compile(r'cem_iteration_(\d+)')
SKIP = {'end_to_end'}  # outermost wrapper, never the innermost stage of interest
UNIT = {'': 1., 'ns': 1e-9, 'nsecond': 1e-9, 'usecond': 1e-6, 'us': 1e-6, 'msecond': 1e-3, 'ms': 1e-3,
        'second': 1., 's': 1., 'byte': 1., 'Kbyte': 1e3, 'Mbyte': 1e6, 'Gbyte': 1e9,
        'inst': 1., 'Kinst': 1e3, 'Minst': 1e6, 'Ginst': 1e9, 'warp': 1., '%': 1., 'register/thread': 1.}


def group_of(stage):
    if stage in GROUP:
        return GROUP[stage]
    for prefix, g in GROUP_PREFIX.items():
        if stage and stage.startswith(prefix):
            return g
    return 'Other' if stage else 'Unattributed'


def parse_label(text):
    """-> (stage, iteration, step, is_iteration_marker)"""
    m = LABEL.fullmatch(text)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3)), False
    m = PUSHT_ITER.fullmatch(text)
    if m:
        return None, int(m.group(1)), None, True
    return text, None, None, False


# ---------------------------------------------------------------- ncu
def read_ncu(path):
    lines = Path(path).read_text(errors='replace').splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith('"ID"')), None)
    if start is None:
        raise ValueError(f'No ncu raw header in {path}')
    reader = csv.DictReader(lines[start:])
    units = next(reader)
    if units.get('ID'):  # no units row (older --print-units default): treat row as data
        rows = [units]
        units = {}
    else:
        rows = []
    rows += list(reader)

    def val(r, key):
        raw = (r.get(key) or '').replace(',', '').strip()
        if raw in ('', 'n/a', 'nan'):
            return None
        u = (units.get(key) or '').strip()
        if u not in UNIT:
            raise ValueError(f'Unrecognised unit {u!r} for {key}')
        return float(raw) * UNIT[u]

    out = []
    for r in rows:
        if not r.get('Kernel Name'):
            continue
        fa, fm, ff = (val(r, f'smsp__sass_thread_inst_executed_op_{o}_pred_on.sum') for o in ('fadd', 'fmul', 'ffma'))
        rb, wb = val(r, 'dram__bytes_read.sum'), val(r, 'dram__bytes_write.sum')
        nvtx = ' '.join(v for k, v in r.items() if k and k.startswith('thread Domain') and v)
        labels = LABEL.findall(nvtx)
        if not labels:  # PushT: take the innermost known stage name in the push/pop stack text
            names = [n for n in re.split(r'[:|]', nvtx) if n and (n in GROUP or n.startswith(('wm/', 'cem/', 'goal_', 'transfer/', 'action_select')))]
            its = PUSHT_ITER.findall(nvtx)
            labels = [(names[-1], its[-1] if its else '-1', '-1')] if names else []
        out.append(dict(
            ncu_id=int(r['ID']), kernel=r['Kernel Name'], grid=r.get('Grid Size', ''), block=r.get('Block Size', ''),
            replay_s=val(r, 'gpu__time_duration.sum'),
            flops=None if None in (fa, fm, ff) else fa + fm + 2 * ff,
            dram_bytes=None if None in (rb, wb) else rb + wb,
            l2_bytes=val(r, 'lts__t_bytes.sum'), l2_hit_pct=val(r, 'lts__t_sector_hit_rate.pct'),
            sm_pct=val(r, 'sm__throughput.avg.pct_of_peak_sustained_elapsed'),
            dram_pct=val(r, 'dram__throughput.avg.pct_of_peak_sustained_elapsed'),
            occupancy_pct=val(r, 'sm__warps_active.avg.pct_of_peak_sustained_active'),
            ncu_stage=labels[-1][0] if labels else None,
            ncu_iteration=int(labels[-1][1]) if labels else None))
    out.sort(key=lambda k: k['ncu_id'])
    return out


# ---------------------------------------------------------------- nsys
def read_nsys(path):
    c = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    c.row_factory = sqlite3.Row
    tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    strings = {r['id']: r['value'] for r in c.execute('select id,value from StringIds')} if 'StringIds' in tables else {}
    kcols = {r[1] for r in c.execute('pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)')}
    name_col = 'mangledName' if 'mangledName' in kcols else 'demangledName'
    launches = {r['correlationId']: (r['start'], r['globalTid'])
                for r in c.execute('select correlationId,start,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME')}
    ranges = defaultdict(list)  # tid -> [(start,end,label)]
    if 'NVTX_EVENTS' in tables:
        ncols = {r[1] for r in c.execute('pragma table_info(NVTX_EVENTS)')}
        q = 'select start,end,globalTid,text' + (',textId' if 'textId' in ncols else '') + ' from NVTX_EVENTS where end is not null'
        for r in c.execute(q):
            text = r['text'] or (strings.get(r['textId']) if 'textId' in ncols else None) or ''
            if text:
                stage, it, step, marker = parse_label(text)
                ranges[r['globalTid']].append((r['start'], r['end'], stage, it, step, marker))
    for v in ranges.values():
        v.sort()
    kernels = []
    for r in c.execute(f'select start,end,correlationId,{name_col} as name,demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ '
                       'from CUPTI_ACTIVITY_KIND_KERNEL order by start'):
        name = r['name']
        name = strings.get(name, name) if isinstance(name, int) else name
        dem = r['demangledName']
        dem = strings.get(dem, dem) if isinstance(dem, int) else dem
        t, tid = launches.get(r['correlationId'], (r['start'], None))
        stage = it = step = None
        cand = ranges.get(tid, [])
        hi = bisect_right(cand, (t, float('inf')))
        best = None
        for s, e, lab, i, st, marker in cand[:hi]:
            if not s <= t <= e:
                continue
            if marker:  # PushT cem_iteration_<i> wrapper only carries the iteration
                it = i
            elif lab not in SKIP and (best is None or s >= best[0]):  # innermost stage range
                best = (s, lab, i, st)
        if best:
            _, stage, i, step = best
            it = i if i is not None else it
        kernels.append(dict(native_s=(r['end'] - r['start']) * 1e-9, nsys_kernel=name, nsys_demangled=dem,
                            grid=f"({r['gridX']}, {r['gridY']}, {r['gridZ']})",
                            block=f"({r['blockX']}, {r['blockY']}, {r['blockZ']})",
                            stage=stage, iteration=it, step=step))
    c.close()
    return kernels


# ---------------------------------------------------------------- join + classify
def join(ncu, nsys):
    """Ordinal join; both passes run the identical deterministic decision."""
    n = min(len(ncu), len(nsys))
    mism = sum(1 for a, b in zip(ncu, nsys) if a['kernel'] != b['nsys_kernel'] and a['kernel'] != b['nsys_demangled'])
    ok = len(ncu) == len(nsys) and mism <= 0.01 * max(n, 1)
    rows = []
    if ok:
        for a, b in zip(ncu, nsys):
            rows.append(dict(a, **{k: b[k] for k in ('native_s', 'stage', 'iteration', 'step')},
                             name_match=a['kernel'] in (b['nsys_kernel'], b['nsys_demangled'])))
        method = 'ordinal join to nsys; native duration weights; nsys NVTX stage nesting'
    else:
        for a in ncu:
            rows.append(dict(a, native_s=None, stage=a['ncu_stage'], iteration=a['ncu_iteration'], step=None,
                             name_match=None))
        method = 'FALLBACK: ncu NVTX stages, replay duration weights (nsys sequence did not align)'
    return rows, dict(ncu_kernels=len(ncu), nsys_kernels=len(nsys), name_mismatches=mism, aligned=ok, method=method)


def side(k, ridge):
    f, b = k['flops'], k['dram_bytes']
    if f is None or b is None or (f == 0 and b == 0):
        return 'unclassified'
    if b == 0:
        return 'compute'
    return 'compute' if f / b >= ridge else 'memory'


def summarise(rows, key, weight_of, ridge, mixed):
    agg = defaultdict(lambda: defaultdict(float))
    for k in rows:
        g = agg[key(k)]
        w = weight_of(k)
        t = (k['native_s'] if k['native_s'] is not None else k['replay_s'] or 0.) * w
        g['time_s'] += t
        g[side(k, ridge) + '_s'] += t
        g['kernels'] += w
        if k['flops'] is not None and k['dram_bytes'] is not None:
            g['flops'] += k['flops'] * w
            g['bytes'] += k['dram_bytes'] * w
            g['replay_s'] += (k['replay_s'] or 0.) * w
            g['counted_s'] += t
    total = sum(g['time_s'] for g in agg.values()) or 1.
    out = []
    for name, g in sorted(agg.items(), key=lambda x: -x[1]['time_s']):
        T = g['time_s'] or 1.
        ai = g['flops'] / g['bytes'] if g['bytes'] else None
        rate = g['flops'] / g['replay_s'] if g['replay_s'] else None
        roof = min(A40_COMPUTE, ai * A40_BW) if ai is not None else None
        c, m = g['compute_s'] / T, g['memory_s'] / T
        label = 'compute-side' if c >= mixed else 'memory-side' if m >= mixed else 'mixed'
        out.append(dict(
            name=name, kernel_time_ms=g['time_s'] * 1e3, share_of_profiled_kernel_time_pct=100 * g['time_s'] / total,
            compute_side_time_pct=100 * c, memory_side_time_pct=100 * m, unclassified_time_pct=100 * g['unclassified_s'] / T,
            time_weighted_class=label, counter_time_coverage_pct=100 * g['counted_s'] / T,
            aggregate_AI_flop_per_byte=ai, aggregate_side='compute-side' if ai is not None and ai >= ridge else 'memory-side' if ai is not None else None,
            replay_TFLOPs=rate / 1e12 if rate else None,
            DRAM_GBps=g['bytes'] / g['replay_s'] / 1e9 if g['replay_s'] else None,
            applicable_roof_pct=100 * rate / roof if rate and roof else None, kernels=round(g['kernels'], 2)))
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ncu-csv', type=Path, required=True)
    p.add_argument('--nsys-sqlite', type=Path)
    p.add_argument('--iterations', type=int, required=True, help='CEM iterations in the real decision')
    p.add_argument('--profile-iterations', type=int, default=0, help='0 = whole decision profiled')
    p.add_argument('--mixed-threshold', type=float, default=0.75, help='side needs >= this time share, else mixed')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    ridge = A40_COMPUTE / A40_BW
    ncu = read_ncu(a.ncu_csv)
    nsys = read_nsys(a.nsys_sqlite) if a.nsys_sqlite and a.nsys_sqlite.exists() else []
    rows, join_info = join(ncu, nsys)
    for k in rows:
        k['group'] = group_of(k['stage'])
        k['AI'] = k['flops'] / k['dram_bytes'] if k['flops'] is not None and k['dram_bytes'] else None
        k['side'] = side(k, ridge)
    profiled = a.profile_iterations or a.iterations
    scale = a.iterations / profiled  # CEM iterations are shape-identical
    weight = (lambda k: scale if (k['iteration'] is not None and k['iteration'] >= 0) else 1.)
    a.output.mkdir(parents=True, exist_ok=True)
    write_csv(a.output / 'kernels.csv', rows)
    groups = summarise(rows, lambda k: k['group'], weight, ridge, a.mixed_threshold)
    stages = summarise(rows, lambda k: k['stage'] or 'unattributed', weight, ridge, a.mixed_threshold)
    per_iter = summarise(rows, lambda k: f"{k['group']} | iteration {k['iteration']}", lambda k: 1., ridge, a.mixed_threshold)
    write_csv(a.output / 'group_roofline.csv', groups)
    write_csv(a.output / 'stage_roofline.csv', stages)
    write_csv(a.output / 'iteration_consistency.csv', per_iter)
    summary = dict(roofs=dict(compute_flop_s=A40_COMPUTE, bandwidth_byte_s=A40_BW, ridge_flop_per_byte=ridge,
                              source='tdmpc2-profiling-mjbove2 experiments/.../2026-10-18-completion/roofs.csv (a40,strict_fp32)'),
                   join=join_info, iterations=a.iterations, profiled_iterations=profiled, iteration_weight=scale,
                   mixed_threshold=a.mixed_threshold, groups=groups,
                   caveats=['FLOPs count FADD/FMUL/FFMA only; MUFU (exp in softmax), integer and tensor-core ops excluded',
                            'DRAM bytes and replay time are cold-cache kernel replay (--cache-control all), like the TD-MPC2 bars',
                            'Classification is position relative to the ridge, not proof of saturation'])
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(join_info, indent=2))
    print(f"{'group':24s} {'share%':>7s} {'comp%':>6s} {'mem%':>6s} {'uncl%':>6s} {'class':>13s} {'AI':>7s} {'TFLOP/s':>8s} {'roof%':>6s}")
    for g in groups:
        f = lambda v, fmt: format(v, fmt) if v is not None else '-'
        print(f"{g['name']:24s} {g['share_of_profiled_kernel_time_pct']:7.1f} {g['compute_side_time_pct']:6.1f} "
              f"{g['memory_side_time_pct']:6.1f} {g['unclassified_time_pct']:6.1f} {g['time_weighted_class']:>13s} "
              f"{f(g['aggregate_AI_flop_per_byte'], '7.1f')} {f(g['replay_TFLOPs'], '8.2f')} {f(g['applicable_roof_pct'], '6.1f')}")


if __name__ == '__main__':
    main()
