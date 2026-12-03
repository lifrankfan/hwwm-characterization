"""Convert Nsight wide CSV units and summarize bounded scalar FP32/DRAM replays."""
import argparse
import csv
import json
import math
from pathlib import Path


DURATION = 'gpu__time_duration.sum'
READ = 'dram__bytes_read.sum'
WRITE = 'dram__bytes_write.sum'
PREFIX = 'smsp__sass_thread_inst_executed_op_'
INSTRUCTIONS = [PREFIX + name + '_pred_on.sum' for name in ['fadd', 'fmul', 'ffma']]
OCCUPANCY = 'sm__warps_active.avg.pct_of_peak_sustained_active'
HIT = 'lts__t_sector_hit_rate.pct'


def base_value(text, unit):
    scale = {'ns': 1e-9, 'us': 1e-6, 'ms': 1e-3, 's': 1,
             'byte': 1, 'Kbyte': 1e3, 'Mbyte': 1e6, 'Gbyte': 1e9,
             'inst': 1, 'Kinst': 1e3, 'Minst': 1e6, 'Ginst': 1e9, '%': 1}
    if unit not in scale:
        raise ValueError(f'Unrecognized metric unit {unit!r}')
    value = float(text.replace(',', '')) * scale[unit]
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'Invalid metric value {text!r}')
    return value


def read_kernels(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or rows[0]['ID']:
        raise ValueError('Expected wide Nsight CSV with a leading metric-unit row')
    units, rows = rows[0], rows[1:]
    results = []
    for row in rows:
        metrics = {name: base_value(row[name], units[name]) for name in
                   [DURATION, READ, WRITE, *INSTRUCTIONS, OCCUPANCY, HIT]}
        seconds = metrics[DURATION]
        if seconds <= 0:
            raise ValueError('Nonpositive kernel duration')
        flops = metrics[INSTRUCTIONS[0]] + metrics[INSTRUCTIONS[1]] + 2 * metrics[INSTRUCTIONS[2]]
        traffic = metrics[READ] + metrics[WRITE]
        results.append(dict(id=row['ID'], name=row['Kernel Name'], seconds=seconds,
            scalar_fp32_flops=flops, dram_bytes=traffic,
            scalar_tflops=flops / seconds / 1e12, dram_gbs=traffic / seconds / 1e9,
            flop_per_dram_byte=flops / traffic if traffic else None,
            achieved_occupancy_pct=metrics[OCCUPANCY], l2_hit_pct=metrics[HIT]))
    if not results or len({r['id'] for r in results}) != len(results):
        raise ValueError('Missing or duplicated kernel IDs')
    return results


def analyze(directory):
    fixture = json.loads((directory / 'fixture.json').read_text())
    if not fixture.get('finite'):
        raise ValueError('Fixture did not complete finite-output validation')
    kernels = read_kernels(directory / 'counters.csv')
    seconds = sum(k['seconds'] for k in kernels)
    flops = sum(k['scalar_fp32_flops'] for k in kernels)
    traffic = sum(k['dram_bytes'] for k in kernels)
    report = dict(model=fixture['model'], stage=fixture['stage'], gpu=fixture['gpu'],
        kernel_count=len(kernels), replay_summed_kernel_ms=seconds * 1000,
        scalar_fp32_flops=flops, dram_bytes=traffic,
        scalar_tflops=flops / seconds / 1e12, dram_gbs=traffic / seconds / 1e9,
        flop_per_dram_byte=flops / traffic if traffic else None,
        duration_weighted_occupancy_pct=sum(k['achieved_occupancy_pct'] * k['seconds'] for k in kernels) / seconds,
        calibration=fixture['calibration'], kernels=kernels,
        note='One early native invocation, replayed with cold-cache control and unlocked clocks. Scalar FADD+FMUL+2*FFMA excludes special/integer/tensor instructions. Kernel rates exclude host gaps. Calibration is an empirical reference, not proof of a binding resource ceiling.')
    (directory / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    with (directory / 'kernels.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(kernels[0]))
        writer.writeheader()
        writer.writerows(kernels)
    return {k: v for k, v in report.items() if k not in ['kernels', 'calibration']}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    print(json.dumps(analyze(args.directory), indent=2))
