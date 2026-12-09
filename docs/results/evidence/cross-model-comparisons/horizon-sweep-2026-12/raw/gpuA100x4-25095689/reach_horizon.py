#!/usr/bin/env python3
"""DINO-WM Reach-v3 horizon sweep, one measurement process.

Reuses Tyler's reach_comparison Worker unchanged (warm-up to convergence, then 10
synchronized clean calls, FP32 with TF32 off). Only adds two configs to the shared
CONFIGS table: the matched comparison (N64 E8 I3 H3) with H=5 and H=7.
Run three times (blocks 0..2); the reported latency is the mean of the three medians.
"""
import argparse, sys
from pathlib import Path
from types import SimpleNamespace

p = argparse.ArgumentParser()
p.add_argument('--repo', type=Path, required=True)
p.add_argument('--prepared', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--block', type=int, required=True)
p.add_argument('--seconds', type=int, default=3000)
a = p.parse_args()
sys.path.insert(0, str(a.repo / 'experiments/reach_comparison'))
import protocol
for h in (5, 7):
    protocol.CONFIGS[f'horizon{h}'] = dict(protocol.MATCHED, horizon=h)
import worker
w = worker.Worker(SimpleNamespace(prepared=a.prepared, output=a.output, phase='horizon',
                                  block=a.block, seconds=a.seconds, torch_trace=False))
assert w.torch.backends.cuda.matmul.allow_tf32 is False
with w.torch.inference_mode():
    for name in ['comparison', 'horizon5', 'horizon7']:
        w.clean(name)
protocol.dump(w.out / 'complete.json', dict(status='complete'))
