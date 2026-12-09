"""GPU energy per decision, native vs. optimized, in one process (NVML energy counter).

Copy into benchmarks/ of an architecture-lifan3 checkout (next to study.py) and run
through energy_study.sbatch. Reuses study.py's validated replay fixture and its
interventions: TD-MPC2 --execution graph (CUDA graph replay) and DINO-WM
--execution cached (within-decision history reuse). Exactness of the intervention
is re-checked by study.prepare_intervention before anything is measured.

Protocol per case:
  settle idle -> idle window -> warmup both arms -> 2*pairs blocks in ABBA order
  -> idle window. Each block runs back-to-back decisions for >= --block-seconds.
Energy comes from nvmlDeviceGetTotalEnergyConsumption read at block edges (mJ),
cross-checked by integrating a 50 ms power.draw sampler. GPU only; CPU/DRAM excluded.
"""
import argparse
import csv
import ctypes
import json
import os
import random
from pathlib import Path
import statistics
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study  # noqa: E402  (architecture-lifan3 benchmarks/study.py)


class NVML:
    SM_CLOCK = 1

    def __init__(self):
        self.lib = ctypes.CDLL('libnvidia-ml.so.1')
        self._ok(self.lib.nvmlInit_v2())
        count = ctypes.c_uint()
        self._ok(self.lib.nvmlDeviceGetCount_v2(ctypes.byref(count)))
        self.handle = ctypes.c_void_p()
        uuid = str(getattr(torch.cuda.get_device_properties(0), 'uuid', '') or '')
        if count.value == 1 or not uuid:
            self._ok(self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle)))
        else:
            key = uuid if uuid.startswith('GPU-') else 'GPU-' + uuid
            self._ok(self.lib.nvmlDeviceGetHandleByUUID(key.encode(), ctypes.byref(self.handle)))
        name = ctypes.create_string_buffer(96)
        self._ok(self.lib.nvmlDeviceGetName(self.handle, name, 96))
        self.name = name.value.decode()
        limit = ctypes.c_uint()
        self.power_limit_W = (limit.value / 1000 if self.lib.nvmlDeviceGetEnforcedPowerLimit(
            self.handle, ctypes.byref(limit)) == 0 else None)

    @staticmethod
    def _ok(code):
        if code != 0:
            raise RuntimeError(f'NVML call failed with code {code}')

    def energy_J(self):
        value = ctypes.c_ulonglong()
        self._ok(self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(value)))
        return value.value / 1000.0

    def power_W(self):
        value = ctypes.c_uint()
        self._ok(self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(value)))
        return value.value / 1000.0

    def sm_clock(self):
        value = ctypes.c_uint()
        self._ok(self.lib.nvmlDeviceGetClockInfo(self.handle, self.SM_CLOCK, ctypes.byref(value)))
        return value.value

    def utilization(self):
        class Util(ctypes.Structure):
            _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]
        value = Util()
        self._ok(self.lib.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(value)))
        return value.gpu


class Sampler(threading.Thread):
    """50 ms power/clock/utilization log; diagnostic cross-check of the counter."""

    def __init__(self, nvml, interval=0.05):
        super().__init__(daemon=True)
        self.nvml, self.interval, self.rows, self.stop = nvml, interval, [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            t = time.monotonic_ns()
            self.rows.append((t, self.nvml.power_W(), self.nvml.sm_clock(), self.nvml.utilization()))
            self.stop.wait(self.interval)

    def window(self, start_ns, end_ns):
        rows = [r for r in self.rows if start_ns <= r[0] <= end_ns]
        if len(rows) < 2:
            return dict(samples=len(rows))
        integral = sum((b[0] - a[0]) / 1e9 * (a[1] + b[1]) / 2 for a, b in zip(rows, rows[1:]))
        return dict(samples=len(rows), sampled_energy_J=integral,
                    mean_power_W=statistics.mean(r[1] for r in rows),
                    mean_sm_clock_MHz=statistics.mean(r[2] for r in rows),
                    min_sm_clock_MHz=min(r[2] for r in rows),
                    mean_util_pct=statistics.mean(r[3] for r in rows))


def idle_window(nvml, sampler, seconds, label):
    torch.cuda.synchronize()
    t0, e0 = time.monotonic_ns(), nvml.energy_J()
    time.sleep(seconds)
    t1, e1 = time.monotonic_ns(), nvml.energy_J()
    duration = (t1 - t0) / 1e9
    return dict(kind=label, duration_s=duration, energy_J=e1 - e0, power_W=(e1 - e0) / duration,
                **sampler.window(t0, t1))


def block(replay, nvml, sampler, arm, block_seconds, min_calls):
    replay.runtime['switch_intervention'](arm == 'optimized')
    torch.cuda.synchronize()
    latencies = []
    t0, e0 = time.monotonic_ns(), nvml.energy_J()
    while True:
        elapsed, _ = replay.sample()   # reset fixture, decide, sync, copy action to CPU
        latencies.append(elapsed)
        if (time.monotonic_ns() - t0) / 1e9 >= block_seconds and len(latencies) >= min_calls:
            break
    t1, e1 = time.monotonic_ns(), nvml.energy_J()
    duration = (t1 - t0) / 1e9
    return dict(arm=arm, calls=len(latencies), duration_s=duration, energy_J=e1 - e0,
                J_per_decision=(e1 - e0) / len(latencies), mean_power_W=(e1 - e0) / duration,
                median_ms=statistics.median(latencies), mean_ms=statistics.mean(latencies),
                **{'sampler_' + k: v for k, v in sampler.window(t0, t1).items()})


def run_case(args, case, nvml, sampler):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    args.case = case
    args.runtime, args.native_only = {}, True
    _, checkpoint, workload, _ = (study.loaders.dino if args.model == 'dino' else study.loaders.tdmpc)(args)
    replay = study.Replay(args, args.runtime)
    intervention = study.prepare_intervention(replay)
    if intervention is None:
        raise RuntimeError('No intervention for this execution mode')
    for arm in ('native', 'optimized'):
        replay.runtime['switch_intervention'](arm == 'optimized')
        for _ in range(args.warmup):
            replay.sample()
    idle_before = idle_window(nvml, sampler, args.settle_seconds, 'settle')  # discard
    idle_before = idle_window(nvml, sampler, args.idle_seconds, 'idle_before')
    order = []
    for pair in range(args.pairs):
        order += ['native', 'optimized'] if pair % 2 == 0 else ['optimized', 'native']
    blocks = []
    for index, arm in enumerate(order):
        row = block(replay, nvml, sampler, arm, args.block_seconds, args.min_calls)
        row.update(case=case, block=index)
        blocks.append(row)
        print(json.dumps({k: row[k] for k in ['case', 'block', 'arm', 'calls', 'J_per_decision',
                                              'mean_power_W', 'median_ms']}), flush=True)
    idle_after = idle_window(nvml, sampler, args.idle_seconds, 'idle_after')
    idle_W = (idle_before['power_W'] + idle_after['power_W']) / 2
    for row in blocks:
        row['idle_W'] = idle_W
        row['above_idle_J_per_decision'] = row['J_per_decision'] - idle_W * row['duration_s'] / row['calls']
    summary = {}
    for arm in ('native', 'optimized'):
        rows = [r for r in blocks if r['arm'] == arm]
        summary[arm] = {k: statistics.mean(r[k] for r in rows) for k in
                        ['J_per_decision', 'above_idle_J_per_decision', 'mean_power_W', 'median_ms']}
        summary[arm]['J_per_decision_range'] = [min(r['J_per_decision'] for r in rows),
                                                max(r['J_per_decision'] for r in rows)]
    summary['energy_reduction_pct'] = 100 * (1 - summary['optimized']['J_per_decision'] / summary['native']['J_per_decision'])
    summary['latency_reduction_pct'] = 100 * (1 - summary['optimized']['median_ms'] / summary['native']['median_ms'])
    del replay
    args.runtime = {}
    torch.cuda.empty_cache()
    return dict(case=case, workload=workload, intervention=intervention, idle_before=idle_before,
                idle_after=idle_after, idle_settled_after_s=args.settle_seconds, blocks=blocks,
                summary=summary, checkpoint=str(checkpoint))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model', choices=['dino', 'tdmpc2'])
    p.add_argument('--execution', choices=['graph', 'cached'], required=True)
    p.add_argument('--task', default='cheetah-run')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--samples', type=int, default=64)
    p.add_argument('--elites', type=int, default=8)
    p.add_argument('--horizon', type=int, default=5)
    p.add_argument('--iterations', type=int, default=3)
    p.add_argument('--goal-index', type=int, default=40)
    p.add_argument('--case', choices=['first_step', 'warm_start', 'both'], default='both')
    p.add_argument('--pairs', type=int, default=3, help='native/optimized block pairs (ABBA order)')
    p.add_argument('--block-seconds', type=float, default=10.0)
    p.add_argument('--min-calls', type=int, default=3)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--settle-seconds', type=float, default=30.0)
    p.add_argument('--idle-seconds', type=float, default=15.0)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if (args.model, args.execution) not in [('tdmpc2', 'graph'), ('dino', 'cached')]:
        p.error('Use tdmpc2 with --execution graph, or dino with --execution cached')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    nvml = NVML()
    sampler = Sampler(nvml)
    sampler.start()
    report = dict(schema_version=1, model=args.model, execution=args.execution,
                  arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  gpu=nvml.name, power_limit_W=nvml.power_limit_W, strict_fp32=True,
                  method='NVML total-energy counter at block edges; 50 ms sampler cross-check; GPU only',
                  slurm_job_id=os.getenv('SLURM_JOB_ID'), hostname=os.uname().nodename,
                  hardware=study.command(['nvidia-smi', '--query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.max.sm,clocks.mem,power.limit,temperature.gpu', '--format=csv']),
                  source_hashes=study.source_hashes(), cases=[], status='running')
    study.save(args.output / 'energy.json', report)
    with torch.inference_mode():
        for case in (['first_step', 'warm_start'] if args.case == 'both' else [args.case]):
            report['cases'].append(run_case(args, case, nvml, sampler))
            study.save(args.output / 'energy.json', report)
    sampler.stop.set()
    sampler.join()
    with (args.output / 'energy_blocks.csv').open('w', newline='') as f:
        rows = [r for c in report['cases'] for r in c['blocks']]
        writer = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / 'power_samples.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['monotonic_ns', 'power_W', 'sm_clock_MHz', 'util_pct'])
        writer.writerows(sampler.rows)
    report['status'] = 'complete'
    study.save(args.output / 'energy.json', report)
    print(json.dumps({c['case']: c['summary'] for c in report['cases']}, indent=1), flush=True)


if __name__ == '__main__':
    main()
