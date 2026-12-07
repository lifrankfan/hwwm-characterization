#!/usr/bin/env python3
"""CPU tests of cached/native parity and held-out prediction baselines."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dino_wm"))

import numpy as np
import torch
from torch import nn
from models.proprio import ProprioceptiveEmbedding
from models.visual_world_model import VWorldModel
from models.vit import ViTPredictor
from reach_learning import (FeatureWindows, assemble_latents, cached_loss, dataset_audit,
                            prediction_report, rollout_features)
from reach_diagnostics import patch_errors, diagnose_predictions


class TestEncoder(nn.Module):
    name = "test_encoder"
    emb_dim = 8
    latent_ndim = 2

    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 8, 1)

    def forward(self, image):
        x = nn.functional.adaptive_avg_pool2d(self.projection(image), (2, 2))
        return x.flatten(2).transpose(1, 2)


def small_model():
    model = VWorldModel(
        image_size=8, num_hist=3, num_pred=1, encoder=TestEncoder(),
        proprio_encoder=ProprioceptiveEmbedding(in_chans=4, emb_dim=10),
        action_encoder=ProprioceptiveEmbedding(in_chans=4, emb_dim=10),
        predictor=ViTPredictor(num_patches=4, num_frames=3, dim=28, depth=1,
                               heads=2, dim_head=4, mlp_dim=32),
        decoder=None, proprio_dim=10, action_dim=10, concat_dim=1,
        num_action_repeat=1, num_proprio_repeat=1, train_encoder=False,
        train_predictor=True, train_decoder=False,
    )
    model.encoder.requires_grad_(False)
    model.eval()
    return model


class LearningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(0)

    def test_cached_loss_and_gradients_match_native_forward(self):
        model = small_model()
        obs = {"visual": torch.randn(1, 4, 3, 8, 8), "proprio": torch.randn(1, 4, 4)}
        actions = torch.randn(1, 4, 4)
        native = model(obs, actions)[3]
        native.backward()
        gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                     if parameter.grad is not None}
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            features = model.encode_obs(obs)["visual"]
        cached = cached_loss(model, (features, obs["proprio"], actions))
        torch.testing.assert_close(cached, native)
        cached.backward()
        for name, parameter in model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(parameter.grad, gradients[name])
        self.assertTrue(all(parameter.grad is None for parameter in model.encoder.parameters()))

    def test_cached_rollout_matches_native_with_fixed_historical_actions(self):
        model = small_model()
        obs = {"visual": torch.randn(1, 3, 3, 8, 8), "proprio": torch.randn(1, 3, 4)}
        actions = torch.randn(1, 7, 4)  # two historical controls + five future controls
        with torch.no_grad():
            features = model.encode_obs(obs)["visual"]
            native, _ = model.rollout(obs, actions)
            cached = rollout_features(model, features, obs["proprio"], actions, 5)
        torch.testing.assert_close(cached, native["visual"][:, -5:])

    def test_persistence_baseline_uses_last_observed_frame(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            visual = torch.arange(10).float().view(10, 1, 1).expand(10, 4, 8).clone()
            torch.save({"visual": visual, "proprio": torch.zeros(10, 4),
                        "actions": torch.zeros(10, 4)}, path / "episode.pth")
            (path / "manifest.json").write_text(json.dumps({
                "complete": True, "dataset_fingerprint": "test",
                "episodes": [{"features": "episode.pth", "source": "val/episode.npz",
                              "observations": 10, "split": "val", "seed": 5}],
            }))
            dataset = FeatureWindows(path, "val", history=3)
            result = prediction_report(small_model(), dataset, windows_per_episode=2)
            for horizon in (1, 3, 5):
                self.assertEqual(result["horizons"][str(horizon)]["persistence_visual_mse"], horizon ** 2)
            self.assertEqual(result["horizons"]["1"]["segments"], 2)

    def test_feature_windows_do_not_cross_episode_boundaries(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            entries = []
            for index, count in enumerate((5, 8)):
                torch.save({"visual": torch.full((count, 4, 8), float(index)),
                            "proprio": torch.zeros(count, 4), "actions": torch.zeros(count, 4)},
                           path / f"{index}.pth")
                entries.append({"features": f"{index}.pth", "observations": count, "split": "train"})
            (path / "manifest.json").write_text(json.dumps({"complete": True, "episodes": entries}))
            dataset = FeatureWindows(path, "train", history=3)
            self.assertEqual(len(dataset), 7)
            for index in range(len(dataset)):
                visual, _, _ = dataset[index]
                self.assertEqual(visual.shape[0], 4)
                self.assertEqual(len(visual.unique()), 1)

    def test_motion_patch_partition_keeps_high_motion_visible(self):
        current = torch.zeros(4, 8)
        target = current.clone()
        target[2] = 4
        result = patch_errors(current, target, current)
        self.assertEqual(result["moving_quartile_model_mse"], 16)
        self.assertEqual(result["moving_quartile_persistence_mse"], 16)
        self.assertEqual(result["other_patches_model_mse"], 0)

    def test_action_ablation_fixes_history_and_teacher_target_alignment(self):
        from types import SimpleNamespace
        visual = torch.arange(10).float().view(10, 1, 1).expand(10, 4, 8)
        episode = {"visual": visual, "proprio": torch.zeros(10, 4),
                   "actions": torch.arange(40).float().view(10, 4) / 40}
        dataset = SimpleNamespace(entries=[{"source": "val/test", "seed": 1}], episode=lambda _: episode)
        seen = []
        def fake_rollout(model, v, p, a, horizon):
            seen.append(a.clone())
            return v[:, -1:].expand(-1, horizon, -1, -1)
        model = small_model()
        # Teacher-forced predictor returns the current feature unchanged.
        with patch('reach_diagnostics.rollout_features', side_effect=fake_rollout), \
                patch.object(model, 'predict', side_effect=lambda z: z):
            result = diagnose_predictions(model, dataset, windows_per_episode=1)
        torch.testing.assert_close(seen[1][:, :2], seen[0][:, :2])
        torch.testing.assert_close(seen[2][:, :2], seen[0][:, :2])
        self.assertTrue(torch.equal(seen[1][:, 2:], torch.zeros_like(seen[1][:, 2:])))
        torch.testing.assert_close(seen[2][:, 2:], -seen[0][:, 2:])
        self.assertEqual(result['means']['5']['model_visual_mse'], 25)
        for horizon in ('1', '3', '5'):
            self.assertEqual(result['means'][horizon]['teacher_forced_visual_mse'], 1)

    def test_dataset_audit_rejects_seed_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "metadata.json").write_text(json.dumps({"schema_version": 1, "task": "reach-v3", "image_size": 8}))
            np.savez(path / "stats.npz", state_mean=np.zeros(39), state_std=np.ones(39),
                     proprio_mean=np.zeros(4), proprio_std=np.ones(4))
            for split in ("train", "val"):
                (path / split).mkdir()
                np.savez(path / split / "episode_00000.npz", visual=np.zeros((9, 8, 8, 3), dtype=np.uint8),
                         proprio=np.zeros((9, 4), dtype=np.float32), state=np.zeros((9, 39), dtype=np.float32),
                         action=np.zeros((8, 4), dtype=np.float32), policy=np.asarray("expert"), seed=np.asarray(4),
                         reward=np.zeros(8), success=np.zeros(8), terminated=np.zeros(8), truncated=np.zeros(8))
            with self.assertRaisesRegex(ValueError, "Repeated episode seed"):
                dataset_audit(path)

    def test_collection_resume_reuses_episodes_and_preserves_cache_fingerprint(self):
        import importlib.util
        from types import SimpleNamespace
        spec = importlib.util.spec_from_file_location("reach_cli", ROOT / "scripts/reach-v3.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)

        def episode(seed, steps, image_size, camera, policy, noise):
            return dict(visual=np.zeros((steps + 1, image_size, image_size, 3), dtype=np.uint8),
                        proprio=np.zeros((steps + 1, 4), dtype=np.float32),
                        state=np.zeros((steps + 1, 39), dtype=np.float32),
                        action=np.zeros((steps, 4), dtype=np.float32), reward=np.zeros(steps),
                        success=np.zeros(steps), terminated=np.zeros(steps), truncated=np.zeros(steps),
                        seed=np.asarray(seed), policy=np.asarray(policy))
        with tempfile.TemporaryDirectory() as temporary:
            args = SimpleNamespace(output=Path(temporary), steps=8, image_size=8, camera="corner",
                                   seed=10, train_episodes=3, val_episodes=1,
                                   policy="mixed", noise=0.1, resume=False)
            with patch.object(cli, "run_episode", side_effect=episode) as collect_episode, \
                    patch.object(cli.importlib.metadata, "version", return_value="test"):
                cli.collect(args)
                before = dataset_audit(args.output)["dataset_fingerprint"]
                self.assertEqual(collect_episode.call_count, 4)
                args.resume = True
                cli.collect(args)
                self.assertEqual(collect_episode.call_count, 4)
                self.assertEqual(dataset_audit(args.output)["dataset_fingerprint"], before)
                args.noise = 0.2
                with self.assertRaisesRegex(ValueError, "settings do not match"):
                    cli.collect(args)


if __name__ == "__main__":
    unittest.main()
