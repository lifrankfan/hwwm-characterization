"""Frozen-feature learning utilities for the ReachV3 pilot."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def sha256(file):
    digest = hashlib.sha256()
    with Path(file).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_audit(path):
    path = Path(path).resolve()
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata.get("schema_version") != 1 or metadata.get("task") != "reach-v3":
        raise ValueError("Expected a complete schema-v1 ReachV3 dataset")
    report = {"dataset": str(path), "metadata": metadata, "splits": {}, "source_sha256": {}}
    for name in ("metadata.json", "stats.npz"):
        report["source_sha256"][name] = sha256(path / name)
    seen_seeds = set()
    from datasets.reach_v3_dset import ReachV3Dataset
    for split in ("train", "val"):
        files = sorted((path / split).glob("episode_*.npz"))
        if not files:
            raise ValueError(f"Empty split: {split}")
        transitions = successes = 0
        policies = {}
        seeds = []
        for file in files:
            with np.load(file, allow_pickle=False) as episode:
                ReachV3Dataset._validate(episode, file)
                seed = int(episode["seed"])
                if seed in seen_seeds:
                    raise ValueError(f"Repeated episode seed across/in splits: {seed}")
                seen_seeds.add(seed)
                seeds.append(seed)
                policy = str(episode["policy"])
                policies[policy] = policies.get(policy, 0) + 1
                n = len(episode["action"])
                if any(len(episode[key]) != n for key in ("success", "reward", "terminated", "truncated")):
                    raise ValueError(f"Misaligned transition diagnostics: {file}")
                if episode["visual"].shape[1:3] != (metadata["image_size"], metadata["image_size"]):
                    raise ValueError(f"Image size does not match metadata: {file}")
                transitions += n
                successes += bool(episode["success"].any())
            report["source_sha256"][str(file.relative_to(path))] = sha256(file)
        report["splits"][split] = {"episodes": len(files), "transitions": transitions,
                                   "successful_episodes": successes, "policies": policies, "seeds": seeds}
    fingerprint = json.dumps(report["source_sha256"], sort_keys=True).encode()
    report["dataset_fingerprint"] = hashlib.sha256(fingerprint).hexdigest()
    return report


class CachedEncoderSpec(nn.Module):
    """Architecture metadata only; cannot accidentally stand in for DINO inference."""
    name = "dinov2_vits14"
    emb_dim = 384
    patch_size = 14
    latent_ndim = 2

    def forward(self, images):
        raise RuntimeError("Use the real DINOv2 encoder for image inference")


def build_cached_model(cfg):
    if (cfg.encoder.name != "dinov2_vits14" or cfg.encoder.feature_key != "x_norm_patchtokens"
            or cfg.frameskip != 1 or cfg.num_pred != 1 or cfg.concat_dim != 1
            or cfg.model.train_encoder or cfg.has_decoder
            or cfg.num_action_repeat != 1 or cfg.num_proprio_repeat != 1):
        raise ValueError("Pilot requires frozen ViT-S/14 patch features, frameskip=1, concat_dim=1, no decoder/repeats")
    proprio = hydra.utils.instantiate(cfg.proprio_encoder, in_chans=4, emb_dim=cfg.proprio_emb_dim)
    action = hydra.utils.instantiate(cfg.action_encoder, in_chans=4, emb_dim=cfg.action_emb_dim)
    predictor = hydra.utils.instantiate(cfg.predictor, num_frames=cfg.num_hist,
                                       num_patches=(cfg.img_size // 16) ** 2,
                                       dim=384 + proprio.emb_dim + action.emb_dim)
    return hydra.utils.instantiate(
        cfg.model, encoder=CachedEncoderSpec(), proprio_encoder=proprio,
        action_encoder=action, predictor=predictor, decoder=None,
        proprio_dim=proprio.emb_dim, action_dim=action.emb_dim, concat_dim=1,
        num_action_repeat=1, num_proprio_repeat=1,
    )


def assemble_latents(model, visual, proprio, actions):
    if model.concat_dim != 1 or model.num_proprio_repeat != 1 or model.num_action_repeat != 1:
        raise ValueError("Cached pilot supports feature concatenation without channel repeats")
    patches = visual.shape[2]
    p = model.encode_proprio(proprio).unsqueeze(2).expand(-1, -1, patches, -1)
    a = model.encode_act(actions).unsqueeze(2).expand(-1, -1, patches, -1)
    return torch.cat([visual, p, a], dim=-1)


def cached_loss(model, batch):
    visual, proprio, actions = batch
    z = assemble_latents(model, visual, proprio, actions)
    predicted = model.predict(z[:, :model.num_hist])
    target = z[:, 1:].detach()
    # Exactly the upstream prediction loss: action channels are not targets.
    loss = F.mse_loss(predicted[..., :-model.action_dim], target[..., :-model.action_dim])
    return loss


@torch.no_grad()
def rollout_features(model, visual, proprio, actions, horizon):
    context = visual.shape[1]
    if actions.shape[1] != context - 1 + horizon:
        raise ValueError("Need fixed historical controls followed by horizon future controls")
    z = assemble_latents(model, visual, proprio, actions[:, :context])
    result = []
    for step in range(horizon):
        new = model.predict(z[:, -model.num_hist:])[:, -1:]
        result.append(new[..., :model.encoder.emb_dim])
        if step + 1 < horizon:
            new = model.replace_actions_from_z(new, actions[:, context + step:context + step + 1])
        z = torch.cat([z, new], dim=1)
    return torch.cat(result, dim=1)


class FeatureWindows(torch.utils.data.Dataset):
    def __init__(self, cache, split, history, max_resident_episodes=4):
        self.cache = Path(cache)
        self.manifest = json.loads((self.cache / "manifest.json").read_text())
        if not self.manifest.get("complete"):
            raise ValueError("Feature cache is incomplete; resume cache creation first")
        self.entries = [entry for entry in self.manifest["episodes"] if entry["split"] == split]
        self.indices = [(idx, start) for idx, entry in enumerate(self.entries)
                        for start in range(entry["observations"] - history)]
        if not self.indices:
            raise ValueError("No windows for the requested split/history")
        self.history = history
        self.resident = OrderedDict()
        self.max_resident_episodes = max_resident_episodes

    def episode(self, idx):
        if idx not in self.resident:
            entry = self.entries[idx]
            file = self.cache / entry["features"]
            self.resident[idx] = torch.load(file, map_location="cpu", weights_only=False)
            if len(self.resident) > self.max_resident_episodes:
                self.resident.popitem(last=False)
        self.resident.move_to_end(idx)
        return self.resident[idx]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        episode_idx, start = self.indices[idx]
        episode = self.episode(episode_idx)
        end = start + self.history + 1
        return tuple(episode[key][start:end].float() for key in ("visual", "proprio", "actions"))


@torch.no_grad()
def prediction_report(model, dataset, horizons=(1, 3, 5), windows_per_episode=2):
    model.eval()
    device = next(model.predictor.parameters()).device
    maximum = max(horizons)
    metrics = {str(h): {"model_visual_mse": [], "persistence_visual_mse": []} for h in horizons}
    segments = []
    for index, entry in enumerate(dataset.entries):
        episode = dataset.episode(index)
        length = len(episode["visual"])
        last_start = length - model.num_hist - maximum
        if last_start < 0:
            raise ValueError("Validation episode too short for requested rollout horizons")
        starts = sorted(set(np.linspace(0, last_start, windows_per_episode, dtype=int).tolist()))
        for start in starts:
            context_end = start + model.num_hist
            visual = episode["visual"][start:context_end].unsqueeze(0).float().to(device)
            proprio = episode["proprio"][start:context_end].unsqueeze(0).float().to(device)
            actions = episode["actions"][start:context_end - 1 + maximum].unsqueeze(0).float().to(device)
            predictions = rollout_features(model, visual, proprio, actions, maximum)
            for horizon in horizons:
                target = episode["visual"][context_end - 1 + horizon].to(device)
                metrics[str(horizon)]["model_visual_mse"].append(float(F.mse_loss(predictions[0, horizon - 1], target)))
                metrics[str(horizon)]["persistence_visual_mse"].append(float(F.mse_loss(visual[0, -1], target)))
            segments.append({"episode": entry["source"], "seed": entry["seed"], "start": start})
    for values in metrics.values():
        values["segments"] = len(values["model_visual_mse"])
        for key in ("model_visual_mse", "persistence_visual_mse"):
            values[key] = float(np.mean(values[key]))
        baseline = values["persistence_visual_mse"]
        values["model_to_persistence_ratio"] = values["model_visual_mse"] / baseline if baseline > 0 else None
    return {"metric": "MSE of fixed DINOv2 visual features; lower is better",
            "split": "val", "horizons": metrics, "segments": segments,
            "dataset_fingerprint": dataset.manifest["dataset_fingerprint"]}
