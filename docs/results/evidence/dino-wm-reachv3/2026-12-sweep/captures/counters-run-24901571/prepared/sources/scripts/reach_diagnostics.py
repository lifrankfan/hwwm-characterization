"""Small held-out checks of motion error, action sensitivity, and dense kernels."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from reach_learning import assemble_latents, rollout_features


def patch_errors(prediction, target, current):
    """Rank patches by actual feature motion, strictly for offline diagnostics."""
    motion = (target - current).square().mean(-1)
    error = (prediction - target).square().mean(-1)
    count = max(1, motion.numel() // 4)
    moving = motion.topk(count).indices
    rest = torch.ones_like(motion, dtype=torch.bool)
    rest[moving] = False
    return {"moving_quartile_model_mse": float(error[moving].mean()),
            "moving_quartile_persistence_mse": float(motion[moving].mean()),
            "other_patches_model_mse": float(error[rest].mean()) if rest.any() else None,
            "other_patches_persistence_mse": float(motion[rest].mean()) if rest.any() else None}


@torch.no_grad()
def diagnose_predictions(model, dataset, windows_per_episode=2, max_episodes=None):
    model.eval()
    device = next(model.predictor.parameters()).device
    records = []
    for index, entry in enumerate(dataset.entries[:max_episodes]):
        episode = dataset.episode(index)
        last = len(episode["visual"]) - model.num_hist - 5
        if last < 0:
            raise ValueError("Diagnostics require history plus five future frames")
        starts = sorted(set(np.linspace(0, last, windows_per_episode, dtype=int).tolist()))
        for start in starts:
            end = start + model.num_hist
            visual = episode["visual"][start:end].unsqueeze(0).float().to(device)
            proprio = episode["proprio"][start:end].unsqueeze(0).float().to(device)
            actions = episode["actions"][start:end - 1 + 5].unsqueeze(0).float().to(device)
            actual = rollout_features(model, visual, proprio, actions, 5)
            zero = actions.clone()
            zero[:, model.num_hist - 1:] = 0
            negated = actions.clone()
            negated[:, model.num_hist - 1:] *= -1
            zero_pred = rollout_features(model, visual, proprio, zero, 5)
            opposite_pred = rollout_features(model, visual, proprio, negated, 5)
            metrics = {}
            for horizon in (1, 3, 5):
                target = episode["visual"][end - 1 + horizon].to(device)
                pred = actual[0, horizon - 1]
                metrics[str(horizon)] = {
                    "model_visual_mse": float((pred - target).square().mean()),
                    "persistence_visual_mse": float((visual[0, -1] - target).square().mean()),
                    "zero_future_action_visual_mse": float((zero_pred[0, horizon - 1] - target).square().mean()),
                    "action_zeroing_prediction_change_mse": float((pred - zero_pred[0, horizon - 1]).square().mean()),
                    "action_negation_prediction_change_mse": float((pred - opposite_pred[0, horizon - 1]).square().mean()),
                    **patch_errors(pred, target, visual[0, -1]),
                }
            # Teacher-forced one-step predictions see true intermediate states.
            # Compare with autoregressive rollout to separate accumulating error.
            teacher = {}
            for horizon in (1, 3, 5):
                first = start + horizon - 1
                v, p, a = [episode[key][first:first + model.num_hist].unsqueeze(0).float().to(device)
                           for key in ("visual", "proprio", "actions")]
                predicted = model.predict(assemble_latents(model, v, p, a))[:, -1:]
                target = episode["visual"][end - 1 + horizon].to(device)
                teacher[str(horizon)] = float((predicted[0, 0, :, :model.encoder.emb_dim] - target).square().mean())
            records.append({"episode": entry["source"], "seed": entry["seed"], "start": start,
                            "horizons": metrics, "teacher_forced_visual_mse": teacher})
    if not records:
        raise ValueError("No diagnostic segments")
    mean = {}
    for horizon in ("1", "3", "5"):
        mean[horizon] = {key: float(np.mean([r["horizons"][horizon][key] for r in records]))
                         for key in records[0]["horizons"][horizon]
                         if records[0]["horizons"][horizon][key] is not None}
        mean[horizon]["teacher_forced_visual_mse"] = float(np.mean([r["teacher_forced_visual_mse"][horizon] for r in records]))
    return {"split": "val", "segments": len(records), "means": mean, "records": records,
            "notes": ["Moving patches are ranked using future ground truth only for offline analysis.",
                      "Action sensitivity is not proof of correct counterfactual dynamics.",
                      "Zero-action errors use recorded targets from actual actions, not simulated zero-action targets.",
                      "Teacher forcing uses true intermediate frames and is not closed-loop forecasting."]}


@torch.no_grad()
def kernel_profile(model, dataset, directory):
    """One warm predictor window; reported FLOPs are operator estimates only."""
    from torch.profiler import profile, ProfilerActivity
    device = next(model.predictor.parameters()).device
    v, p, a = [x[:model.num_hist].unsqueeze(0).to(device) for x in dataset[0]]
    z = assemble_latents(model, v, p, a)
    for _ in range(3):
        model.predict(z)
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        torch.cuda.synchronize()
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, record_shapes=True, with_flops=True) as prof:
        model.predict(z)
        if device.type == "cuda":
            torch.cuda.synchronize()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(directory / "predictor-trace.json"))
    operators = []
    for event in prof.key_averages(group_by_input_shape=True):
        operators.append({"operator": event.key, "calls": event.count,
                          "input_shapes": event.input_shapes,
                          "cpu_total_us": event.cpu_time_total,
                          "device_total_us": getattr(event, "device_time_total", getattr(event, "cuda_time_total", 0)),
                          "estimated_flops": event.flops})
    kernels = defaultdict(lambda: {"calls": 0, "total_us": 0.0})
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernels[event.name]["calls"] += 1
            kernels[event.name]["total_us"] += event.time_range.elapsed_us()
    report = {"workload": "one predictor call, batch 1, three history frames, cached image features",
              "torch_version": str(torch.__version__), "cuda_runtime": torch.version.cuda,
              "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
              "input_shape": list(z.shape), "dtype": str(z.dtype), "device": str(device),
              "operators": sorted(operators, key=lambda x: x["device_total_us"], reverse=True),
              "kernels": sorted([dict(name=name, **values) for name, values in kernels.items()],
                                key=lambda x: x["total_us"], reverse=True),
              "roofline_status": "Not measured: hardware DRAM traffic and compute/bandwidth ceilings are required. Operator FLOPs alone do not establish arithmetic intensity.",
              "scope": "Predictor only; live evaluation separately measures encoding, CEM, simulation, and rendering."}
    (directory / "predictor-kernels.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
