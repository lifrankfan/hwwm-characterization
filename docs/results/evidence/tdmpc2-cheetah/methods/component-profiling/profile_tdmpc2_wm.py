#!/usr/bin/env python3
"""Profile pretrained TD-MPC2 Cheetah world-model rollout inference."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf, open_dict


def timing_stats(milliseconds):
    values = sorted(milliseconds)

    def percentile(q):
        index = round((len(values) - 1) * q)
        return values[index]

    return {
        "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "p95_ms": percentile(0.95),
        "min_ms": values[0],
        "max_ms": values[-1],
        "repeats": len(values),
    }


def cuda_benchmark(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    events = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        events.append((start, end))

    torch.cuda.synchronize()
    times = [start.elapsed_time(end) for start, end in events]
    return timing_stats(times), torch.cuda.max_memory_allocated()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=1000)
    return parser.parse_args()


def main():
    process_start = time.perf_counter()
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.repo))

    from common import MODEL_SIZE
    from common.layers import api_model_conversion
    from common.parser import cfg_to_dataclass
    from common.world_model import WorldModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    device = torch.device("cuda:0")
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    config = OmegaConf.load(args.config)
    with open_dict(config):
        config.task = "cheetah-run"
        config.obs = "state"
        config.model_size = 5
        for key, value in MODEL_SIZE[5].items():
            config[key] = value
        config.multitask = False
        config.task_dim = 0
        config.tasks = [config.task]
        config.obs_shape = {"state": [17]}
        config.action_dim = 6
        config.episode_length = 500
        config.seed_steps = 2500
        config.bin_size = (config.vmax - config.vmin) / (config.num_bins - 1)
        config.compile = False
    config = cfg_to_dataclass(config)

    load_start = time.perf_counter()
    model = WorldModel(config).to(device).eval()
    payload = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )
    state_dict = payload["model"] if "model" in payload else payload
    state_dict = api_model_conversion(model.state_dict(), state_dict)
    model.load_state_dict(state_dict)
    torch.cuda.synchronize()
    checkpoint_and_model_load_seconds = time.perf_counter() - load_start

    observations = torch.rand(args.batch_size, 17, device=device)
    actions = torch.rand(
        args.horizon, args.batch_size, 6, device=device
    ) * 2 - 1

    @torch.inference_mode()
    def world_model_rollout():
        latent = model.encode(observations, task=None)
        reward_logits = None
        for step in range(args.horizon):
            reward_logits = model.reward(latent, actions[step], task=None)
            latent = model.next(latent, actions[step], task=None)
        return latent, reward_logits

    benchmark, peak_memory_bytes = cuda_benchmark(
        world_model_rollout, args.warmup, args.repeats
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    result = {
        "model": "TD-MPC2 Cheetah Run 5M",
        "checkpoint": str(args.checkpoint),
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "input": {
            "batch_size": args.batch_size,
            "observation_dim": 17,
            "action_dim": 6,
            "rollout_horizon": args.horizon,
        },
        "world_model_rollout": benchmark,
        "peak_cuda_memory_bytes": peak_memory_bytes,
        "checkpoint_and_model_load_seconds": checkpoint_and_model_load_seconds,
        "python_process_seconds": time.perf_counter() - process_start,
    }
    output_file = args.output / "tdmpc2_wm_profile.json"
    output_file.write_text(json.dumps(result, indent=2) + "\n")
    print("PROFILE_RESULT=" + json.dumps(result, sort_keys=True), flush=True)
    print(f"PROFILE_JSON={output_file}", flush=True)


if __name__ == "__main__":
    main()
