#!/usr/bin/env python3
"""Inference-only component and scaling characterization for DINO-WM PushT."""

import argparse
import gc
import json
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf


def stats(values, batch_size):
    values = sorted(values)
    pick = lambda q: values[round((len(values) - 1) * q)]
    mean = statistics.fmean(values)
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


def first_call(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = fn()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    del output
    return elapsed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_model(args, device):
    config = OmegaConf.load(args.train_config)
    start = time.perf_counter()
    payload = torch.load(args.checkpoint, map_location=device)
    required = ["predictor", "decoder", "proprio_encoder", "action_encoder"]
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError("Checkpoint missing modules: %s" % missing)
    modules = {key: payload[key].to(device) for key in required}
    if "encoder" in payload:
        modules["encoder"] = payload["encoder"].to(device)
        encoder_source = "checkpoint"
    else:
        original = torch.hub.load

        def pinned(repo, name, *values, **kwargs):
            if repo == "facebookresearch/dinov2":
                repo = "facebookresearch/dinov2:85a24602099d397264d5b30461ad7f3bfd726ca1"
            return original(repo, name, *values, **kwargs)

        torch.hub.load = pinned
        try:
            modules["encoder"] = hydra.utils.instantiate(config.encoder).to(device)
        finally:
            torch.hub.load = original
        encoder_source = "official DINOv2 ViT-S/14"
    model = hydra.utils.instantiate(
        config.model,
        encoder=modules["encoder"],
        predictor=modules["predictor"],
        decoder=modules["decoder"],
        proprio_encoder=modules["proprio_encoder"],
        action_encoder=modules["action_encoder"],
        proprio_dim=config.proprio_emb_dim,
        action_dim=config.action_emb_dim,
        concat_dim=config.concat_dim,
        num_action_repeat=config.num_action_repeat,
        num_proprio_repeat=config.num_proprio_repeat,
    ).to(device)
    # VWorldModel.eval() does not return self, unlike torch.nn.Module.eval().
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    torch.cuda.synchronize()
    return model, config, payload, encoder_source, time.perf_counter() - start


def main():
    process_start = time.perf_counter()
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.repo))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    before_model = torch.cuda.memory_allocated()
    model, config, payload, encoder_source, load_seconds = load_model(args, device)
    weight_memory = torch.cuda.memory_allocated() - before_model

    history = int(config.num_hist)
    image_size = int(config.img_size)
    proprio_dim = int(model.proprio_encoder.in_chans)
    action_dim = int(model.action_encoder.in_chans)

    def inputs(batch, horizon):
        obs = {
            "visual": torch.rand(batch, history, 3, image_size, image_size, device=device),
            "proprio": torch.rand(batch, history, proprio_dim, device=device),
        }
        actions = torch.rand(batch, history + horizon, action_dim, device=device) * 2 - 1
        return obs, actions

    base_obs, base_actions = inputs(1, 10)
    with torch.inference_mode():
        context = model.encode(base_obs, base_actions[:, :history])
        predicted = model.predict(context)[:, -1:]

    def latent_rollout(z0, future_actions):
        z = z0
        for step in range(future_actions.shape[1]):
            z_new = model.predict(z[:, -history:])[:, -1:]
            z_new = model.replace_actions_from_z(z_new, future_actions[:, step : step + 1])
            z = torch.cat([z, z_new], dim=1)
        z_new = model.predict(z[:, -history:])[:, -1:]
        return torch.cat([z, z_new], dim=1)

    @torch.inference_mode()
    def native_full():
        return model.rollout(base_obs, base_actions[:, : history + 5])

    cold_seconds = first_call(native_full)
    component = {}
    component["visual_encoder"] = benchmark(
        lambda: model.encoder(model.encoder_transform(base_obs["visual"].flatten(0, 1))), 1, 10, 100
    )
    component["proprio_encoder"] = benchmark(lambda: model.encode_proprio(base_obs["proprio"]), 1, 20, 200)
    component["action_encoder"] = benchmark(lambda: model.encode_act(base_actions[:, :history]), 1, 20, 200)
    component["combined_context_encode"] = benchmark(lambda: model.encode(base_obs, base_actions[:, :history]), 1, 10, 100)
    component["one_predictor_step"] = benchmark(lambda: model.predict(context), 1, 20, 200)
    component["decode_one_frame"] = benchmark(lambda: model.decode(predicted), 1, 10, 100)
    component["native_full_encode_rollout_h5"] = benchmark(native_full, 1, 10, 100)
    component["native_full_encode_rollout_decode_final"] = benchmark(
        lambda: model.decode(model.rollout(base_obs, base_actions[:, : history + 5])[1][:, -1:]),
        1,
        5,
        50,
    )

    cpu_visual = torch.rand(1, history, 3, image_size, image_size, pin_memory=True)
    cpu_proprio = torch.rand(1, history, proprio_dim, pin_memory=True)
    cpu_actions = torch.rand(1, history + 5, action_dim, pin_memory=True)
    component["input_h2d_transfer"] = benchmark(
        lambda: (
            cpu_visual.to(device, non_blocking=True),
            cpu_proprio.to(device, non_blocking=True),
            cpu_actions.to(device, non_blocking=True),
        ),
        1,
        20,
        200,
    )

    horizon_sweep = {}
    for horizon in [1, 3, 5, 10]:
        future = base_actions[:, history : history + horizon]
        horizon_sweep[str(horizon)] = benchmark(
            lambda z=context, a=future: latent_rollout(z, a), 1, 10, 100
        )

    batch_sweep = {}
    for batch in [1, 8, 32, 300]:
        z = context.expand(batch, -1, -1, -1).contiguous()
        future = torch.rand(batch, 5, action_dim, device=device) * 2 - 1
        repeats = 100 if batch <= 32 else 30
        batch_sweep[str(batch)] = benchmark(
            lambda z0=z, a=future: latent_rollout(z0, a), batch, 5, repeats
        )
        del z, future
        torch.cuda.empty_cache()

    naive_batch_sweep = {}
    for batch in [1, 8, 32, 300]:
        obs, actions = inputs(batch, 5)
        repeats = 50 if batch <= 32 else 5
        warmup = 5 if batch <= 32 else 1
        naive_batch_sweep[str(batch)] = benchmark(
            lambda o=obs, a=actions: model.rollout(o, a), batch, warmup, repeats
        )
        del obs, actions
        torch.cuda.empty_cache()

    precision = {}
    for value in ["fp32", "bf16"]:
        precision[value] = benchmark(native_full, 1, 10, 100, precision=value)

    result = {
        "model": "DINO-WM PushT",
        "scope": "inference only; no environment or planner",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": payload.get("epoch"),
        "encoder_source": encoder_source,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_properties": str(torch.cuda.get_device_properties(0)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "model_weight_cuda_bytes": weight_memory,
        "checkpoint_and_model_load_seconds": load_seconds,
        "cold_first_inference_seconds": cold_seconds,
        "input": {
            "history_frames": history,
            "image_shape": [3, image_size, image_size],
            "proprio_dim": proprio_dim,
            "action_chunk_dim": action_dim,
            "native_horizon": 5,
        },
        "components": component,
        "horizon_sweep_latent_only": horizon_sweep,
        "batch_sweep_reused_context_h5": batch_sweep,
        "batch_sweep_full_encode_h5": naive_batch_sweep,
        "precision_full_encode_rollout_h5": precision,
        "python_process_seconds": time.perf_counter() - process_start,
    }
    output = args.output / "dino_wm_full_characterization.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("PROFILE_JSON=%s" % output, flush=True)
    print("PROFILE_RESULT=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
