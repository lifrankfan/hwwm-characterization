#!/usr/bin/env python3
"""DINO-WM Reach-v3: one native CEM decision bracketed for Nsight Systems / Compute.

Reuses Tyler's validated Reach worker (experiments/reach_comparison/worker.py) and
its stage NVTX ranges (Regions(nvtx=True) -> "<leaf>/iteration=i/step=s").
The process is identical under nsys and ncu, so the two kernel sequences align
one-to-one: nsys supplies native durations + stage nesting, ncu supplies counters.

  --profile-iterations 0   profile the whole decision (goal encode + all CEM iterations)
  --profile-iterations K   stop the profiler range when CEM iteration K starts; CEM
                           iterations are shape-identical, so analysis re-weights them.
"""
import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/reach_comparison'))
_spec = importlib.util.spec_from_file_location('comparison_worker', ROOT / 'experiments/reach_comparison/worker.py')
old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + '\n', encoding='utf-8')


def limited_regions(base, limit, torch):
    """Regions subclass that closes the profiler range before CEM iteration `limit`."""
    class Limited(base):
        stopped = False

        @contextmanager
        def measure(self, name):
            if limit and name == 'candidate_sampling' and self.iteration + 1 >= limit and not self.stopped:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                self.stopped = True
            with super().measure(name):
                yield
    return Limited


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--samples', type=int, required=True)
    p.add_argument('--elites', type=int, required=True)
    p.add_argument('--iterations', type=int, required=True)
    p.add_argument('--horizon', type=int, required=True)
    p.add_argument('--profile-iterations', type=int, default=0)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--seed', type=int, default=2000)
    p.add_argument('--seconds', type=int, default=7200)
    p.add_argument('--label', default='capture')
    a = p.parse_args()
    if not 0 <= a.profile_iterations <= a.iterations:
        p.error('--profile-iterations must be in [0, iterations]')
    if not os.environ.get('SLURM_JOB_ID'):
        p.error('GPU allocation required (run inside the Slurm job)')
    a.block = 0
    a.phase = 'ncu-' + a.label
    a.torch_trace = False

    import torch
    if torch.cuda.device_count() != 1 or 'a40' not in torch.cuda.get_device_name(0).lower():
        raise RuntimeError('Expected exactly one visible A40, got ' + torch.cuda.get_device_name(0))
    w = old.Worker(a)  # loads checkpoint from the prepared manifest; FP32, TF32 disabled
    if w.cfg.num_hist != 3:
        raise ValueError('Reach comparison requires history length three')
    if any(t.dtype != torch.float32 for t in w.model.parameters()):
        raise ValueError('Strict FP32 parameters required')
    config = dict(samples=a.samples, elites=a.elites, iterations=a.iterations, horizon=a.horizon)
    profiled = a.profile_iterations or a.iterations
    dump(w.out / 'workload.json', dict(
        config=config, profile_iterations=profiled, seed=a.seed, warmup_calls=a.warmup,
        gpu=torch.cuda.get_device_name(0), task='reach-v3', model='dino_wm',
        precision='FP32 storage; TF32 disabled', expected_predictor_calls=a.iterations * a.horizon,
        profiled_range=('whole decision' if profiled == a.iterations else
                        f'goal encode + CEM iterations 0..{profiled - 1}; action selection excluded'),
        nvtx='<leaf_stage>/iteration=<i>/step=<s> (Regions, nvtx=True)'))

    with torch.inference_mode():
        reference = None
        for _ in range(a.warmup):
            w.reset(a.seed)
            _, reference = w.call(config, seed=a.seed)
        regions = limited_regions(w.old.Regions, a.profile_iterations, torch)(nvtx=True)
        w.reset(a.seed)
        torch.cuda.synchronize()
        start = time.monotonic()
        torch.cuda.cudart().cudaProfilerStart()
        try:
            with regions.measure('end_to_end'):
                _, actual = w.call(config, seed=a.seed, regions=regions)
            torch.cuda.synchronize()
        finally:
            if not regions.stopped:
                torch.cuda.cudart().cudaProfilerStop()
        elapsed = time.monotonic() - start
    w.np.testing.assert_array_equal(reference, actual)
    with (w.out / 'stages.jsonl').open('w') as f:
        for row in regions.rows:
            f.write(json.dumps(row) + '\n')
    predict_calls = sum(r['leaf_stage_id'] == 'predict_window' for r in regions.rows)
    if predict_calls != a.iterations * a.horizon:
        raise RuntimeError(f'Expected {a.iterations * a.horizon} predictor calls, saw {predict_calls}')
    dump(w.out / 'complete.json', dict(status='executed', parity='exact full CPU plan vs unprofiled reference',
                                       profiled_call_wall_seconds=elapsed, predictor_calls=predict_calls))
    print(f'[{a.label}] decision done in {elapsed:.1f}s (profiler overhead included); parity passed', flush=True)


if __name__ == '__main__':
    main()
