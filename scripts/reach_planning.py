"""Live CEM/MPC using DINO-WM, without simulator calls inside action search."""
import numpy as np
import torch
from reach_timing import measure_stage, profile_model_calls


def load_world_model(checkpoint, config):
    import hydra
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(config)
    if cfg.env.name != "reach-v3" or cfg.frameskip != 1 or cfg.num_pred != 1:
        raise ValueError("Expected a ReachV3 checkpoint with frameskip=1 and num_pred=1")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for key in ("predictor", "action_encoder", "proprio_encoder"):
        if key not in payload:
            raise ValueError(f"Checkpoint is missing {key}")
    encoder = payload.get("encoder")
    if encoder is None:
        encoder = hydra.utils.instantiate(cfg.encoder)
    # Upgrade older upstream checkpoints whose attention mask was a plain
    # CUDA tensor rather than a buffer that follows model.to(device).
    for module in payload["predictor"].modules():
        if "bias" in module.__dict__ and torch.is_tensor(module.__dict__["bias"]):
            bias = module.__dict__.pop("bias")
            module.register_buffer("bias", bias.cpu(), persistent=False)
    model = hydra.utils.instantiate(
        cfg.model, encoder=encoder, predictor=payload["predictor"],
        action_encoder=payload["action_encoder"],
        proprio_encoder=payload["proprio_encoder"], decoder=None,
        action_dim=cfg.action_emb_dim, proprio_dim=cfg.proprio_emb_dim,
        concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat,
        num_proprio_repeat=cfg.num_proprio_repeat,
    ).cpu()
    # VWorldModel.eval() overrides nn.Module.eval() without returning self.
    model.eval()
    model.requires_grad_(False)
    return model, cfg


def transform_observations(observations, transform, proprio_mean, proprio_std):
    visual = torch.from_numpy(np.stack([obs["visual"] for obs in observations]))
    visual = transform(visual.permute(0, 3, 1, 2).float() / 255)
    proprio = torch.from_numpy(np.stack([obs["proprio"] for obs in observations])).float()
    return {"visual": visual.unsqueeze(0),
            "proprio": ((proprio - proprio_mean) / proprio_std).unsqueeze(0)}


@torch.no_grad()
def plan_cem(model, current, goal_features, previous_actions, horizon=5,
             num_samples=16, iterations=2, topk=4, alpha=1.0, generator=None,
             timings=None, audit=None):
    if horizon < 1 or iterations < 1 or not 2 <= topk <= num_samples:
        raise ValueError("Need horizon>=1, iterations>=1 and 2<=topk<=num_samples")
    with measure_stage(timings, "candidate_preparation"):
        device = current["visual"].device
        context_len = current["visual"].shape[1]
        past = torch.as_tensor(np.asarray(previous_actions, dtype=np.float32), device=device).reshape(-1, 4)
        if len(past) != context_len - 1:
            raise ValueError("History needs exactly one known action between adjacent observations")
        mu = torch.zeros(horizon, 4, device=device)
        sigma = torch.ones_like(mu)
        expanded = {key: value.expand(num_samples, *value.shape[1:]) for key, value in current.items()}
        past = past.unsqueeze(0).expand(num_samples, -1, -1)
    with profile_model_calls(model, timings):
        for _ in range(iterations):
            with measure_stage(timings, "candidate_sampling"):
                future = torch.randn(num_samples, horizon, 4, generator=generator, device=device) * sigma + mu
                future.clamp_(-1, 1)
                future[0] = mu
                # Historical actions are fixed. Only future actions are optimized.
                actions = torch.cat([past, future], dim=1)
            with measure_stage(timings, "candidate_rollout"):
                predicted, _ = model.rollout(expanded, actions)
            with measure_stage(timings, "goal_scoring"):
                visual = (predicted["visual"][:, -1:] - goal_features["visual"]).square().flatten(1).mean(1)
                proprio = (predicted["proprio"][:, -1:] - goal_features["proprio"]).square().flatten(1).mean(1)
                costs = visual + alpha * proprio
                if not torch.isfinite(costs).all():
                    raise RuntimeError("Non-finite candidate costs")
            with measure_stage(timings, "elite_selection_and_distribution_update"):
                elite_indices = costs.topk(topk, largest=False).indices
                elite = future[elite_indices]
                mu = elite.mean(0).clamp(-1, 1)
                sigma = elite.std(0, unbiased=False).clamp_min(0.05)
            if audit is not None:
                # Diagnostic-only observer; no copies or callbacks in normal timing.
                audit(costs=costs, elite_indices=elite_indices, mu=mu, sigma=sigma,
                      predicted_visual=predicted["visual"][:, -1:],
                      predicted_proprio=predicted["proprio"][:, -1:])
    with measure_stage(timings, "action_selection_and_return"):
        return mu.cpu().numpy()
