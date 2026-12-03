#!/usr/bin/env python3
"""Profile pretrained DINO-WM PushT latent rollout inference."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf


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
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    return parser.parse_args()


def main():
    process_start = time.perf_counter()
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.repo))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    device = torch.device("cuda:0")
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    config = OmegaConf.load(args.train_config)
    load_start = time.perf_counter()
    with args.checkpoint.open("rb") as handle:
        payload = torch.load(handle, map_location=device)
    required = ["predictor", "decoder", "proprio_encoder", "action_encoder"]
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError(f"Checkpoint is missing modules: {missing}")

    modules = {key: payload[key].to(device) for key in required}
    if "encoder" in payload:
        modules["encoder"] = payload["encoder"].to(device)
        encoder_source = "checkpoint"
    else:
        # The released PushT checkpoint omits the frozen DINOv2 encoder. Pin the
        # upstream source to the last revision before this checkpoint was made;
        # current DINOv2 main requires a newer Python than the released env.
        original_hub_load = torch.hub.load

        def pinned_hub_load(repo_or_dir, model_name, *hub_args, **hub_kwargs):
            if repo_or_dir == "facebookresearch/dinov2":
                repo_or_dir = (
                    "facebookresearch/dinov2:"
                    "85a24602099d397264d5b30461ad7f3bfd726ca1"
                )
            return original_hub_load(
                repo_or_dir, model_name, *hub_args, **hub_kwargs
            )

        torch.hub.load = pinned_hub_load
        try:
            modules["encoder"] = hydra.utils.instantiate(config.encoder).to(device)
        finally:
            torch.hub.load = original_hub_load
        encoder_source = "official DINOv2 ViT-S/14 pretrained backbone"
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
    if not config.model.train_encoder:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
    if not config.model.train_predictor:
        for parameter in model.predictor.parameters():
            parameter.requires_grad = False
    if not config.model.train_decoder:
        for parameter in model.decoder.parameters():
            parameter.requires_grad = False
    model.eval()
    torch.cuda.synchronize()
    checkpoint_and_model_load_seconds = time.perf_counter() - load_start

    history = int(config.num_hist)
    image_size = int(config.img_size)
    proprio_channels = int(model.proprio_encoder.in_chans)
    action_channels = int(model.action_encoder.in_chans)
    observations = {
        "visual": torch.rand(
            args.batch_size, history, 3, image_size, image_size, device=device
        ),
        "proprio": torch.rand(
            args.batch_size, history, proprio_channels, device=device
        ),
    }
    actions = torch.rand(
        args.batch_size,
        history + args.horizon,
        action_channels,
        device=device,
    ) * 2 - 1

    @torch.inference_mode()
    def world_model_rollout():
        return model.rollout(observations, actions)

    benchmark, peak_memory_bytes = cuda_benchmark(
        world_model_rollout, args.warmup, args.repeats
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    result = {
        "model": "DINO-WM PushT",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": payload.get("epoch"),
        "encoder_source": encoder_source,
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "input": {
            "batch_size": args.batch_size,
            "history_frames": history,
            "image_shape": [3, image_size, image_size],
            "proprio_dim": proprio_channels,
            "action_dim": action_channels,
            "rollout_horizon": args.horizon,
        },
        "world_model_rollout": benchmark,
        "peak_cuda_memory_bytes": peak_memory_bytes,
        "checkpoint_and_model_load_seconds": checkpoint_and_model_load_seconds,
        "python_process_seconds": time.perf_counter() - process_start,
    }
    output_file = args.output / "dino_wm_profile.json"
    output_file.write_text(json.dumps(result, indent=2) + "\n")
    print("PROFILE_RESULT=" + json.dumps(result, sort_keys=True), flush=True)
    print(f"PROFILE_JSON={output_file}", flush=True)


if __name__ == "__main__":
    main()
