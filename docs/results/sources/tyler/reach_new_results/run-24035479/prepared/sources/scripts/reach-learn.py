#!/usr/bin/env python3
"""Audit, cache, train, and validate ReachV3 with explicit runtime bounds."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "data/torch"))
sys.path.insert(0, str(ROOT / "dino_wm"))

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from reach_learning import (FeatureWindows, build_cached_model, cached_loss,
                            dataset_audit, prediction_report, sha256)


def write_json(file, value):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_name(file.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(file)


def config(data_path, history=3):
    with hydra.initialize_config_dir(config_dir=str(ROOT / "dino_wm/conf"), version_base="1.2"):
        return hydra.compose(config_name="train_reach", overrides=[
            f"env.dataset.data_path={Path(data_path).resolve()}",
            f"num_hist={history}", "env.num_workers=0",
        ])


def device_for(args):
    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_JOB_GPUS"):
            raise ValueError("CUDA pilot must run in an explicitly allocated Slurm GPU job")
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
    return torch.device(args.device)


def audit(args):
    report = dataset_audit(args.data_path)
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2))


@torch.no_grad()
def cache(args):
    from datasets.reach_v3_dset import ReachV3Dataset
    from datasets.img_transforms import default_transform
    from torchvision.transforms import Resize
    start = time.perf_counter()
    device = device_for(args)
    audit_report = dataset_audit(args.data_path)
    cfg = config(args.data_path)
    destination = args.cache.resolve()
    manifest_file = destination / "manifest.json"
    spec = {"schema_version": 1, "dataset": str(args.data_path.resolve()),
            "dataset_fingerprint": audit_report["dataset_fingerprint"],
            "encoder": OmegaConf.to_container(cfg.encoder, resolve=True),
            "hub_repo": os.environ.get("DINOV2_HUB_REPO", "facebookresearch/dinov2:85a24602099d397264d5b30461ad7f3bfd726ca1"),
            "image_size": cfg.img_size, "encoder_image_size": (cfg.img_size // 16) * 14,
            "normalization": "default_transform plus training-split proprio statistics",
            "feature_dtype": "float32"}
    if destination.exists() and any(destination.iterdir()):
        if not args.resume or not manifest_file.exists():
            raise ValueError("Cache exists; use --resume for the same dataset/encoder")
        manifest = json.loads(manifest_file.read_text())
        if any(manifest.get(key) != value for key, value in spec.items()):
            raise ValueError("Cache source/encoder/preprocessing fingerprint does not match")
    else:
        destination.mkdir(parents=True, exist_ok=True)
        manifest = dict(spec, complete=False, episodes=[])
        write_json(manifest_file, manifest)
    manifest["complete"] = False
    write_json(manifest_file, manifest)
    encoder = hydra.utils.instantiate(cfg.encoder).to(device)
    encoder.eval()
    encoder.requires_grad_(False)
    resize = Resize(spec["encoder_image_size"])
    old_entries = {entry["source"]: entry for entry in manifest["episodes"]}
    entries = []
    for split in ("train", "val"):
        dataset = ReachV3Dataset(args.data_path.resolve(), split, transform=default_transform(cfg.img_size))
        (destination / split).mkdir(exist_ok=True)
        for index, source in enumerate(dataset.files):
            relative_source = str(source.relative_to(args.data_path.resolve()))
            output = destination / split / (source.stem + ".pth")
            old = old_entries.get(relative_source)
            if old and output.exists() and sha256(output) == old["sha256"]:
                entry = old
            else:
                obs, actions, _, info = dataset[index]
                chunks = []
                for first in range(0, len(obs["visual"]), args.batch_size):
                    images = resize(obs["visual"][first:first + args.batch_size].to(device))
                    chunks.append(encoder(images).float().cpu())
                visual = torch.cat(chunks)
                temporary = output.with_suffix(".partial")
                torch.save({"visual": visual, "proprio": obs["proprio"], "actions": actions}, temporary)
                temporary.replace(output)
                entry = {"source": relative_source, "split": split, "seed": info["seed"],
                         "observations": len(visual), "features": str(output.relative_to(destination)),
                         "sha256": sha256(output)}
            entries.append(entry)
            manifest["episodes"] = entries + [old for name, old in old_entries.items()
                                                if name not in {item["source"] for item in entries}]
            write_json(manifest_file, manifest)
            print(json.dumps({"cached": relative_source, "observations": entry["observations"]}), flush=True)
    manifest.update(episodes=entries, complete=True, creation_device=str(device),
                    cache_wall_seconds=time.perf_counter() - start)
    write_json(manifest_file, manifest)
    print(f"Frozen visual feature cache ready: {destination}")


def load_training_modules(model, payload, device):
    for name in ("predictor", "action_encoder", "proprio_encoder"):
        setattr(model, name, payload[name].to(device))


def save_checkpoint(path, model, optimizer, step, fingerprint, rng, best_loss):
    payload = {"epoch": 0, "step": step, "predictor": model.predictor,
               "action_encoder": model.action_encoder, "proprio_encoder": model.proprio_encoder,
               "optimizer": optimizer.state_dict(), "dataset_fingerprint": fingerprint,
               "sampler_state": rng.get_state(), "torch_rng_state": torch.get_rng_state(),
               "best_validation_visual_mse": best_loss,
               "training_mode": "cached frozen DINO features; not end-to-end profiling"}
    if next(model.predictor.parameters()).device.type == "cuda":
        payload["cuda_rng_state"] = torch.cuda.get_rng_state()
    temporary = Path(path).with_suffix(".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args):
    start = time.perf_counter()
    device = device_for(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    manifest = json.loads((args.cache / "manifest.json").read_text())
    data_path = Path(manifest["dataset"])
    current = dataset_audit(data_path)
    if current["dataset_fingerprint"] != manifest["dataset_fingerprint"]:
        raise ValueError("Source dataset changed after feature extraction")
    destination = args.output.resolve()
    if destination.exists() and any(destination.iterdir()) and not args.resume:
        raise ValueError("Training directory exists; use --resume or choose a new output")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "checkpoints").mkdir(exist_ok=True)
    cfg = config(data_path, args.history)
    cfg.training.seed = args.seed
    cfg.training.batch_size = args.batch_size
    cfg.training.predictor_lr = args.learning_rate
    cfg.training.action_encoder_lr = args.learning_rate
    model = build_cached_model(cfg).to(device)
    fingerprint = manifest["dataset_fingerprint"]
    step = 0
    rng = torch.Generator().manual_seed(args.seed)
    latest = destination / "checkpoints/model_latest.pth"
    best_loss = float("inf")
    payload = None
    if args.resume:
        previous_cfg = OmegaConf.load(destination / "hydra.yaml")
        if OmegaConf.to_container(previous_cfg, resolve=True) != OmegaConf.to_container(cfg, resolve=True):
            raise ValueError("Resume configuration changed; keep history, seed, batch size, and learning rate")
        payload = torch.load(latest, map_location=device, weights_only=False)
        if payload["dataset_fingerprint"] != fingerprint:
            raise ValueError("Checkpoint belongs to a different dataset")
        load_training_modules(model, payload, device)
        step = payload["step"]
        best_loss = payload["best_validation_visual_mse"]
        rng.set_state(payload["sampler_state"].cpu())
        torch.set_rng_state(payload["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_state" in payload:
            torch.cuda.set_rng_state(payload["cuda_rng_state"].cpu())
    (destination / "hydra.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    parameters = list(model.predictor.parameters()) + list(model.action_encoder.parameters()) + list(model.proprio_encoder.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.learning_rate)
    if payload is not None:
        optimizer.load_state_dict(payload["optimizer"])
    train_set = FeatureWindows(args.cache, "train", args.history)
    val_set = FeatureWindows(args.cache, "val", args.history)
    before = prediction_report(model, val_set, windows_per_episode=args.validation_windows)
    write_json(destination / f"validation-step-{step:06d}.json", before)
    before_loss = before["horizons"]["1"]["model_visual_mse"]
    if before_loss < best_loss:
        best_loss = before_loss
        save_checkpoint(destination / "checkpoints/model_best.pth", model, optimizer, step, fingerprint, rng, best_loss)
    # Make interruption recoverable even before the first periodic save.
    save_checkpoint(latest, model, optimizer, step, fingerprint, rng, best_loss)
    training_start = time.perf_counter()
    updates = 0
    losses = []
    seconds_per_step = []
    model.train()
    while step < args.max_steps and time.perf_counter() - training_start < args.train_seconds:
        tick = time.perf_counter()
        indices = torch.randint(len(train_set), (args.batch_size,), generator=rng).tolist()
        examples = [train_set[index] for index in indices]
        batch = tuple(torch.stack(values).to(device) for values in zip(*examples))
        optimizer.zero_grad(set_to_none=True)
        loss = cached_loss(model, batch)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("Non-finite training gradients")
        optimizer.step()
        value = float(loss.detach())
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds_per_step.append(time.perf_counter() - tick)
        losses.append(value)
        step += 1
        updates += 1
        if step % args.save_every == 0:
            save_checkpoint(latest, model, optimizer, step, fingerprint, rng, best_loss)
        if updates == 1 or step % 10 == 0:
            print(json.dumps({"step": step, "loss": value,
                              "seconds_per_step": seconds_per_step[-1], "device": str(device)}), flush=True)
    save_checkpoint(latest, model, optimizer, step, fingerprint, rng, best_loss)
    after = prediction_report(model, val_set, windows_per_episode=args.validation_windows)
    write_json(destination / f"validation-step-{step:06d}.json", after)
    after_loss = after["horizons"]["1"]["model_visual_mse"]
    if after_loss < best_loss:
        best_loss = after_loss
        save_checkpoint(destination / "checkpoints/model_best.pth", model, optimizer, step, fingerprint, rng, best_loss)
    save_checkpoint(latest, model, optimizer, step, fingerprint, rng, best_loss)
    report = {"device": str(device), "dataset_fingerprint": fingerprint,
              "training_mode": "frozen visual features cached once; same native prediction loss",
              "updates_this_run": updates, "total_updates": step, "max_steps": args.max_steps,
              "train_seconds_limit": args.train_seconds, "train_windows": len(train_set),
              "history": args.history, "predictor_depth": cfg.predictor.depth,
              "batch_size": args.batch_size, "learning_rate": args.learning_rate,
              "gradient_clip_norm": 1.0,
              "mean_seconds_per_update": float(np.mean(seconds_per_step)) if updates else None,
              "first_training_loss": losses[0] if updates else None,
              "last_training_loss": losses[-1] if updates else None,
              "validation_before": before, "validation_after": after,
              "wall_seconds": time.perf_counter() - start,
              "task_success": "Not measured by prediction validation; run closed-loop evaluation separately"}
    write_json(destination / f"training-report-step-{step:06d}.json", report)
    write_json(destination / "training-report.json", report)
    print(json.dumps({"checkpoint": str(latest), "updates": step,
                      "before_visual_mse": before_loss, "after_visual_mse": after_loss,
                      "beats_persistence": after_loss < after["horizons"]["1"]["persistence_visual_mse"]}, indent=2))


def validate(args):
    from reach_planning import load_world_model
    device = device_for(args)
    checkpoint = args.checkpoint.resolve()
    model, cfg = load_world_model(checkpoint, checkpoint.parent.parent / "hydra.yaml")
    model.to(device)
    dataset = FeatureWindows(args.cache, "val", cfg.num_hist)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("dataset_fingerprint") != dataset.manifest["dataset_fingerprint"]:
        raise ValueError("Validation cache and checkpoint dataset differ")
    report = prediction_report(model, dataset, windows_per_episode=args.validation_windows)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


def diagnose(args):
    from reach_diagnostics import diagnose_predictions, kernel_profile
    device = device_for(args)
    checkpoint = args.checkpoint.resolve()
    cfg = OmegaConf.load(checkpoint.parent.parent / "hydra.yaml")
    model = build_cached_model(cfg).to(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    load_training_modules(model, payload, device)
    model.eval()
    dataset = FeatureWindows(args.cache, "val", cfg.num_hist)
    if payload.get("dataset_fingerprint") != dataset.manifest["dataset_fingerprint"]:
        raise ValueError("Diagnostic cache and checkpoint dataset differ")
    report = diagnose_predictions(model, dataset, args.validation_windows, args.max_episodes)
    report.update(checkpoint=str(checkpoint), step=payload["step"], device=str(device),
                  dataset_fingerprint=dataset.manifest["dataset_fingerprint"])
    write_json(args.output, report)
    print(json.dumps({"step": payload["step"], "means": report["means"]}, indent=2))
    if args.profile_kernels:
        try:
            kernel_profile(model, dataset, args.output.parent / "kernel-profile")
        except Exception as error:
            # Profiling support may be unavailable; preserve learning/evaluation.
            write_json(args.output.parent / "kernel-profile-error.json",
                       {"error": repr(error), "roofline_status": "Not measured"})
            print(f"Kernel profiling unavailable: {error}", flush=True)


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    sub = subs.add_parser("audit")
    sub.set_defaults(function=audit)
    sub.add_argument("--data-path", type=Path, required=True)
    sub.add_argument("--output", type=Path)
    for name, function in (("cache", cache), ("train", train), ("validate", validate), ("diagnose", diagnose)):
        sub = subs.add_parser(name)
        sub.set_defaults(function=function)
        sub.add_argument("--cache", type=Path, required=True)
        sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sub.add_argument("--threads", type=positive, default=2)
        if name == "cache":
            sub.add_argument("--data-path", type=Path, required=True)
            sub.add_argument("--batch-size", type=positive, default=4)
            sub.add_argument("--resume", action="store_true")
        elif name == "train":
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--history", type=positive, default=3)
            sub.add_argument("--batch-size", type=positive, default=1)
            sub.add_argument("--max-steps", type=positive, default=100)
            sub.add_argument("--train-seconds", type=positive, default=120)
            sub.add_argument("--save-every", type=positive, default=10)
            sub.add_argument("--validation-windows", type=positive, default=2)
            sub.add_argument("--learning-rate", type=float, default=0.0005)
            sub.add_argument("--seed", type=int, default=0)
            sub.add_argument("--resume", action="store_true")
        else:
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--validation-windows", type=positive, default=2)
            if name == "diagnose":
                sub.add_argument("--max-episodes", type=positive)
                sub.add_argument("--profile-kernels", action="store_true")
    args = parser.parse_args()
    if args.command == "train" and (not np.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("learning rate must be finite and positive")
    if args.command == "train" and not 0 <= args.seed < 2 ** 32:
        parser.error("seed must be in [0, 2**32)")
    args.function(args)


if __name__ == "__main__":
    main()
