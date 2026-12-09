"""Replay a native stage fixture for bounded counters, with separate empirical calibration."""
import argparse
import gc
import hashlib
from pathlib import Path
import statistics

import torch

from study import Replay, command, loaders, save, tensor_description


def clone_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {k: clone_tree(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(clone_tree(v) for v in value)
    return value


def calibrate():
    def rate(fn, work):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        durations = []
        for _ in range(3):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                fn()
            end.record()
            end.synchronize()
            durations.append(start.elapsed_time(end) / 20)
        return dict(ms_per_call=durations, median_rate_per_second=work / (statistics.median(durations) / 1000))

    a, b = (torch.randn(4096, 4096, device='cuda') for _ in range(2))
    out = torch.empty_like(a)
    gemm = rate(lambda: torch.mm(a, b, out=out), 2 * 4096**3)
    del a, b, out
    elements = 256 * 2**20 // 4
    src = torch.randn(elements, device='cuda')
    dst = torch.empty_like(src)
    copy = rate(lambda: dst.copy_(src), 2 * elements * 4)
    return dict(strict_fp32_gemm=gemm, streaming_copy=copy,
                copy_note='256 MiB source plus destination; logical read+write bytes, not measured DRAM traffic')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['dino', 'tdmpc2'])
    p.add_argument('--stage', required=True, choices=['predict', 'encode_obs', 'next', 'reward', 'Q'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--samples', type=int, default=64)
    p.add_argument('--horizon', type=int, default=5)
    p.add_argument('--iterations', type=int, default=3)
    args = p.parse_args()
    args.task, args.checkpoint, args.execution = 'cheetah-run', None, 'eager'
    args.elites, args.goal_index, args.case, args.seed = 8, 40, 'first_step', 1
    args.native_only, args.runtime = True, {}
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        calibration = calibrate()
        gc.collect()
        torch.cuda.empty_cache()
        _, checkpoint, workload, _ = (loaders.dino if args.model == 'dino' else loaders.tdmpc)(args)
        replay = Replay(args, args.runtime)
        model = args.runtime['model']
        original = getattr(model, args.stage)
        fixture = []

        def capture(*values, **kwargs):
            first = values[0]['visual'] if isinstance(values[0], dict) else values[0]
            if not fixture and first.shape[0] == args.samples:
                fixture.append((clone_tree(values), clone_tree(kwargs)))
            return original(*values, **kwargs)
        setattr(model, args.stage, capture)
        replay.sample()
        delattr(model, args.stage)
        if not fixture:
            raise ValueError('No native candidate-batch fixture captured')
        values, kwargs = fixture[0]
        for _ in range(5):
            loaders.finite(original(*values, **kwargs))
        torch.cuda.synchronize()
        report = dict(model=args.model, stage=args.stage, gpu=torch.cuda.get_device_name(),
            torch=torch.__version__, cuda_runtime=torch.version.cuda, workload=workload,
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            inputs=tensor_description(values), kwargs=tensor_description(kwargs),
            calibration=calibration,
            hardware=command(['nvidia-smi', '--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,power.limit', '--format=csv']),
            note='First matching native candidate-batch invocation; isolated replay; no whole-stage or whole-decision coverage inferred')
        save(args.output, report)
        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push('probe/' + args.stage)
        value = original(*values, **kwargs)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
        torch.cuda.profiler.stop()
        loaders.finite(value)
        report['finite'] = True
        save(args.output, report)


if __name__ == '__main__':
    main()
