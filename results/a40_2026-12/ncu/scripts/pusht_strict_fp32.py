#!/usr/bin/env python3
"""Run Varun's PushT planner profiler (vpal2) with strict FP32, as on the TD-MPC2 bars.

profile_dino_pusht_planner.py calls torch.set_float32_matmul_precision("high"), which
enables TF32 tensor cores on Ampere. Scalar FADD/FMUL/FFMA counters would then miss most
GEMM FLOPs, so force "highest" (TF32 off) and run the script unchanged.
Usage: pusht_strict_fp32.py <path/to/profile_dino_pusht_planner.py> [its args...]
"""
import os
import runpy
import sys

import torch

_orig = torch.set_float32_matmul_precision
torch.set_float32_matmul_precision = lambda _requested: _orig('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))  # as `python script.py` would
runpy.run_path(script, run_name='__main__')
assert not torch.backends.cuda.matmul.allow_tf32, 'TF32 was re-enabled'
