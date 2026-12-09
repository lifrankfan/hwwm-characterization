#!/usr/bin/env python3
"""Inference-only component and scaling characterization for TD-MPC2 Cheetah."""

import argparse
import gc
import json
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from omegaconf import OmegaConf, open_dict


def stats(values, batch_size):
    values = sorted(values)
    mean = statistics.fmean(values)
    pick = lambda q: values[round((len(values) - 1) * q)]
    return {
        "mean_ms": mean,
        "median_ms": statistics.median(values),
        "p95_ms": pick(0.95),
        "min_ms": values[0],
        "max_ms": values[-1],
        "repeats": len(values),
        "batch_size": batch_size,
        "items_per_second": batch_size * 1000.0 / mean,
    }


def benchmark(fn, batch_size, warmup, repeats, precision="fp32"):
    autocast = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        if precision == "bf16"
        else nullcontext
    )
    try:
        for _ in range(warmup):
            with autocast():
                output = fn()
        del output
        torch.cuda.synchronize()
        gc.collect()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with autocast():
            memory_output = fn()
        torch.cuda.synchronize()
        single_call_peak = torch.cuda.max_memory_allocated()
        del memory_output
        torch.cuda.synchronize()
        pairs = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with autocast():
                output = fn()
            end.record()
            pairs.append((start, end))
        del output
        torch.cuda.synchronize()
        result = stats([a.elapsed_time(b) for a, b in pairs], batch_size)
        result.update(
            {
                "precision": precision,
                "warmup": warmup,
                "peak_cuda_allocated_bytes": single_call_peak,
                "incremental_peak_bytes": max(0, single_call_peak - baseline),
            }
        )
        return result
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        return {"error": "CUDA out of memory", "detail": str(exc), "precision": precision}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
        raise RuntimeError("CUDA GPU required")
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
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

    before_model = torch.cuda.memory_allocated()
    load_start = time.perf_counter()
    model = WorldModel(config).to(device).eval()
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = payload["model"] if "model" in payload else payload
    model.load_state_dict(api_model_conversion(model.state_dict(), state))
    for parameter in model.parameters():
        parameter.requires_grad = False
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    weight_memory = torch.cuda.memory_allocated() - before_model

    def inputs(batch, horizon):
        obs = torch.rand(batch, 17, device=device)
        actions = torch.rand(horizon, batch, 6, device=device) * 2 - 1
        return obs, actions

    def core_rollout(obs, actions):
        latent = model.encode(obs, None)
        reward = None
        for step in range(actions.shape[0]):
            reward = model.reward(latent, actions[step], None)
            latent = model.next(latent, actions[step], None)
        return latent, reward

    base_obs, base_actions = inputs(1, 10)
    with torch.inference_mode():
        base_latent = model.encode(base_obs, None)

    @torch.inference_mode()
    def native_full():
        return core_rollout(base_obs, base_actions[:3])

    torch.cuda.synchronize()
    cold_start = time.perf_counter()
    cold_output = native_full()
    torch.cuda.synchronize()
    cold_seconds = time.perf_counter() - cold_start
    del cold_output

    component = {}
    component["state_encoder"] = benchmark(lambda: model.encode(base_obs, None), 1, 50, 1000)
    component["one_dynamics_step"] = benchmark(lambda: model.next(base_latent, base_actions[0], None), 1, 50, 1000)
    component["reward_head"] = benchmark(lambda: model.reward(base_latent, base_actions[0], None), 1, 50, 1000)
    component["policy_prior"] = benchmark(lambda: model.pi(base_latent, None), 1, 50, 1000)
    component["q_ensemble_all"] = benchmark(
        lambda: model.Q(base_latent, base_actions[0], None, return_type="all"), 1, 50, 1000
    )
    component["native_core_rollout_h3"] = benchmark(native_full, 1, 50, 1000)

    cpu_obs = torch.rand(1, 17, pin_memory=True)
    cpu_actions = torch.rand(3, 1, 6, pin_memory=True)
    component["input_h2d_transfer"] = benchmark(
        lambda: (cpu_obs.to(device, non_blocking=True), cpu_actions.to(device, non_blocking=True)),
        1,
        50,
        1000,
    )

    horizon_sweep = {}
    for horizon in [1, 3, 5, 10]:
        actions = base_actions[:horizon]
        horizon_sweep[str(horizon)] = benchmark(
            lambda a=actions: core_rollout(base_obs, a), 1, 50, 1000
        )

    batch_sweep = {}
    for batch in [1, 8, 32, 512]:
        obs, actions = inputs(batch, 3)
        repeats = 1000 if batch <= 32 else 300
        batch_sweep[str(batch)] = benchmark(
            lambda o=obs, a=actions: core_rollout(o, a), batch, 50, repeats
        )
        del obs, actions
        torch.cuda.empty_cache()

    precision = {}
    for value in ["fp32", "bf16"]:
        precision[value] = benchmark(native_full, 1, 50, 1000, precision=value)

    result = {
        "model": "TD-MPC2 Cheetah Run 5M",
        "scope": "inference only; no environment or planner",
        "checkpoint": str(args.checkpoint),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_properties": str(torch.cuda.get_device_properties(0)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "model_weight_cuda_bytes": weight_memory,
        "checkpoint_and_model_load_seconds": load_seconds,
        "cold_first_inference_seconds": cold_seconds,
        "input": {"observation_dim": 17, "action_dim": 6, "native_horizon": 3},
        "components": component,
        "horizon_sweep": horizon_sweep,
        "batch_sweep_h3": batch_sweep,
        "precision_native_h3": precision,
        "termination_head": "not applicable: Cheetah is non-episodic",
        "python_process_seconds": time.perf_counter() - process_start,
    }
    output = args.output / "tdmpc2_wm_full_characterization.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("PROFILE_JSON=%s" % output, flush=True)
    print("PROFILE_RESULT=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
