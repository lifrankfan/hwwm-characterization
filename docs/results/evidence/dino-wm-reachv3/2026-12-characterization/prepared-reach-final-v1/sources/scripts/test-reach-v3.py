#!/usr/bin/env python3
"""CPU regression tests for trajectory alignment and live CEM context."""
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
from datasets.reach_v3_dset import ReachV3Dataset, load_reach_v3_slice_train_val
from models.vit import ViTPredictor
from reach_planning import load_world_model, plan_cem
from reach_timing import StageTimings, profile_model_calls


class SmallPatchEncoder(nn.Module):
    """Small image encoder for exercising the real world-model rollout on CPU."""
    name = "test_encoder"
    emb_dim = 8
    latent_ndim = 2

    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, self.emb_dim, 1)

    def forward(self, image):
        return torch.nn.functional.adaptive_avg_pool2d(self.projection(image), (2, 2)).flatten(2).transpose(1, 2)


class RecordingWorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def rollout(self, obs, actions):
        self.calls.append((obs, actions.clone()))
        # Penalize nonzero final candidates while retaining real action shapes.
        final = actions[:, -1:].sum(-1, keepdim=True)
        return {"visual": final.unsqueeze(2), "proprio": final}, None


class ReachTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        (self.path / "metadata.json").write_text(json.dumps({"schema_version": 1, "task": "reach-v3"}))
        np.savez(self.path / "stats.npz", state_mean=np.zeros(39), state_std=np.ones(39),
                 proprio_mean=np.zeros(4), proprio_std=np.ones(4))
        self.action = np.arange(32, dtype=np.float32).reshape(8, 4) / 32
        for split, seed in (("train", 1), ("val", 2)):
            (self.path / split).mkdir()
            np.savez(self.path / split / "episode_00000.npz",
                     visual=np.stack([np.full((8, 8, 3), i, dtype=np.uint8) for i in range(9)]),
                     proprio=np.zeros((9, 4), dtype=np.float32),
                     state=np.zeros((9, 39), dtype=np.float32),
                     action=self.action, seed=np.asarray(seed))

    def tearDown(self):
        self.temp.cleanup()

    def test_alignment_and_target_placeholder(self):
        datasets, trajectories = load_reach_v3_slice_train_val(None, self.path)
        self.assertEqual(len(datasets["train"]), 6)
        dataset = trajectories["train"]
        obs, actions, _, _ = dataset[0]
        torch.testing.assert_close(actions[:-1], torch.from_numpy(self.action))
        self.assertTrue(torch.equal(actions[-1], torch.zeros(4)))
        self.assertEqual(tuple(obs["visual"].shape), (9, 3, 8, 8))
        for idx, (_, start, _) in enumerate(datasets["train"].slices):
            sliced, act, _ = datasets["train"][idx]
            self.assertAlmostEqual(float(sliced["visual"][0, 0, 0, 0]), start / 255)
            # Last action is a target slot; the first three source actions are
            # always real controls, including the final training window.
            torch.testing.assert_close(act[:3], torch.from_numpy(self.action[start:start + 3]))

    def test_corrupt_alignment_is_rejected(self):
        file = self.path / "train/episode_00000.npz"
        with np.load(file) as saved:
            episode = {key: saved[key].copy() for key in saved.files}
        episode["action"] = episode["action"][:-1]
        np.savez(file, **episode)
        with self.assertRaisesRegex(ValueError, "N actions and N\\+1"):
            ReachV3Dataset(self.path, "train")

    def test_frameskip_is_explicitly_rejected(self):
        with self.assertRaisesRegex(ValueError, "frameskip=1"):
            load_reach_v3_slice_train_val(None, self.path, frameskip=5)

    def test_predictor_mask_moves_with_cpu_model_and_is_causal(self):
        model = ViTPredictor(num_patches=2, num_frames=3, dim=8, depth=1,
                             heads=2, dim_head=4, mlp_dim=16).cpu().eval()
        x = torch.randn(1, 6, 8)
        changed = x.clone()
        changed[:, 2:] = torch.randn_like(changed[:, 2:]) * 10
        torch.testing.assert_close(model(x)[:, :2], model(changed)[:, :2])
        self.assertEqual(model.transformer.layers[0][0].bias.device.type, "cpu")

    def test_cem_keeps_past_actions_fixed_and_bounds_future_controls(self):
        model = RecordingWorldModel()
        current = {"visual": torch.zeros(1, 3, 3, 8, 8), "proprio": torch.zeros(1, 3, 4)}
        goal = {"visual": torch.zeros(1, 1, 1, 1), "proprio": torch.zeros(1, 1, 1)}
        past = np.array([[0.1, 0.2, 0.3, 0.4], [-0.1, -0.2, -0.3, -0.4]], dtype=np.float32)
        result = plan_cem(model, current, goal, past, horizon=5, num_samples=8,
                          iterations=2, topk=3, generator=torch.Generator().manual_seed(3))
        self.assertEqual(result.shape, (5, 4))
        self.assertLessEqual(float(np.abs(result).max()), 1)
        for _, actions in model.calls:
            self.assertEqual(tuple(actions.shape), (8, 7, 4))
            torch.testing.assert_close(actions[:, :2], torch.from_numpy(past).expand(8, -1, -1))
            self.assertLessEqual(float(actions[:, 2:].abs().max()), 1)

    def test_checkpoint_loading_and_legacy_plain_mask(self):
        import hydra
        from omegaconf import OmegaConf
        with hydra.initialize_config_dir(config_dir=str(ROOT / "dino_wm/conf"), version_base="1.2"):
            cfg = hydra.compose(config_name="train_reach", overrides=["encoder=dummy", "num_hist=1"])
        encoder = hydra.utils.instantiate(cfg.encoder)
        action = hydra.utils.instantiate(cfg.action_encoder, in_chans=4, emb_dim=10)
        proprio = hydra.utils.instantiate(cfg.proprio_encoder, in_chans=4, emb_dim=10)
        predictor = ViTPredictor(num_patches=1, num_frames=1, dim=27,
                                 depth=1, heads=2, dim_head=4, mlp_dim=16)
        attention = predictor.transformer.layers[0][0]
        bias = attention._buffers.pop("bias")
        attention.bias = bias  # reproduce a legacy full-module checkpoint
        checkpoint = self.path / "model.pth"
        config = self.path / "hydra.yaml"
        torch.save({"encoder": encoder, "predictor": predictor,
                    "action_encoder": action, "proprio_encoder": proprio}, checkpoint)
        config.write_text(OmegaConf.to_yaml(cfg))
        model, _ = load_world_model(checkpoint, config)
        self.assertIsNotNone(model)
        self.assertFalse(model.training)
        self.assertFalse(any(param.requires_grad for param in model.parameters()))
        self.assertIn("bias", model.predictor.transformer.layers[0][0]._buffers)

    def test_nested_timings_do_not_double_count_self_time(self):
        ticks = iter([0.0, 1.0, 3.0, 6.0])
        timings = StageTimings(clock=lambda: next(ticks))
        with timings.measure("control_cycle"):
            with timings.measure("cem_search"):
                pass
        stages = timings.report()
        self.assertEqual(stages["control_cycle"]["total_seconds"], 6)
        self.assertEqual(stages["cem_search"]["total_seconds"], 2)
        self.assertEqual(sum(stage["self_seconds"] for stage in stages.values()), 6)

    def test_timing_context_recovers_after_exception(self):
        ticks = iter([0.0, 2.0, 4.0, 5.0])
        timings = StageTimings(clock=lambda: next(ticks))
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with timings.measure("failed"):
                raise RuntimeError("interrupted")
        with timings.measure("next"):
            pass
        self.assertEqual(timings.stack, [])
        self.assertEqual(timings.report()["next"]["self_seconds"], 1)

    def test_profiled_real_rollout_keeps_actions_and_counts_future_steps(self):
        from models.proprio import ProprioceptiveEmbedding
        from models.visual_world_model import VWorldModel
        model = VWorldModel(
            image_size=8, num_hist=3, num_pred=1, encoder=SmallPatchEncoder(),
            proprio_encoder=ProprioceptiveEmbedding(in_chans=4, emb_dim=10),
            action_encoder=ProprioceptiveEmbedding(in_chans=4, emb_dim=10),
            predictor=ViTPredictor(num_patches=4, num_frames=3, dim=28,
                                   depth=1, heads=2, dim_head=4, mlp_dim=32),
            decoder=None, proprio_dim=10, action_dim=10, concat_dim=1,
            num_action_repeat=1, num_proprio_repeat=1,
            train_encoder=False, train_predictor=True, train_decoder=False,
        ).cpu()
        model.eval()
        current = {"visual": torch.randn(1, 3, 3, 8, 8), "proprio": torch.randn(1, 3, 4)}
        with torch.no_grad():
            goal = model.encode_obs({key: value[:, -1:] for key, value in current.items()})
        past = np.zeros((2, 4), dtype=np.float32)
        plain = plan_cem(model, current, goal, past, horizon=5, num_samples=4,
                         iterations=2, topk=2, generator=torch.Generator().manual_seed(7))
        timings = StageTimings()
        with timings.measure("control_cycle"):
            with timings.measure("cem_search"):
                profiled = plan_cem(model, current, goal, past, horizon=5, num_samples=4,
                                    iterations=2, topk=2, generator=torch.Generator().manual_seed(7),
                                    timings=timings)
        np.testing.assert_array_equal(plain, profiled)
        stages = timings.report()
        self.assertEqual(stages["predict_window"]["calls"], 10)
        self.assertEqual(stages["candidate_rollout"]["calls"], 2)
        self.assertEqual(stages["encode_observation"]["calls"], 2)
        self.assertEqual(stages["encode_actions"]["calls"], 10)
        self.assertGreaterEqual(stages["cem_search"]["total_seconds"], stages["candidate_rollout"]["total_seconds"])
        self.assertAlmostEqual(sum(stage["self_seconds"] for stage in stages.values()),
                               stages["control_cycle"]["total_seconds"])
        for method in ("encode_obs", "encode_proprio", "encode_act", "predict"):
            self.assertNotIn(method, model.__dict__)

    def test_model_profiling_restores_existing_instance_methods_on_exception(self):
        model = RecordingWorldModel()
        original = lambda x: x
        model.predict = original
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with profile_model_calls(model, StageTimings()):
                self.assertIsNot(model.predict, original)
                raise RuntimeError("interrupted")
        self.assertIs(model.predict, original)

    def test_cuda_planning_rejects_missing_allocation_before_cuda_access(self):
        import importlib.util
        from types import SimpleNamespace
        spec = importlib.util.spec_from_file_location("reach_cli_gpu_guard", ROOT / "scripts/reach-v3.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with patch.dict(os.environ, {"SLURM_JOB_ID": "", "SLURM_JOB_GPUS": ""}), \
                patch.object(torch.cuda, 'is_available') as available:
            with self.assertRaisesRegex(ValueError, 'allocated Slurm GPU job'):
                cli.plan(SimpleNamespace(device='cuda'))
            available.assert_not_called()

    def test_expert_baseline_uses_current_state_and_same_seed_without_rendering(self):
        import importlib.util
        from types import SimpleNamespace
        spec = importlib.util.spec_from_file_location("reach_cli_baseline", ROOT / "scripts/reach-v3.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        class FakeEnv:
            def reset(inner, seed):
                self.assertEqual(seed, 10000)
                inner.actions = []
                return np.zeros(39), {}
            def step(inner, action):
                inner.actions.append(action)
                n = len(inner.actions)
                return np.full(39, n), 0, False, False, {'success': n == 2}
            def close(inner):
                pass
        env = FakeEnv()
        args = SimpleNamespace(seed=10000, episodes=1, max_steps=100, policy='expert', output=None)
        with patch.object(cli, 'make_env', return_value=env), \
                patch.object(cli, 'expert_action', side_effect=lambda state: state[:4].copy()):
            cli.random_baseline(args)
        self.assertEqual(len(env.actions), 2)
        np.testing.assert_array_equal(env.actions[0], np.zeros(4))
        np.testing.assert_array_equal(env.actions[1], np.ones(4))

    def test_goal_settling_requires_consecutive_success_and_preserves_start(self):
        import reach_env
        class FakeEnv:
            def reset(inner, seed):
                inner.steps = 0
                return np.zeros(39), {}
            def step(inner, action):
                inner.steps += 1
                return np.full(39, inner.steps), 0, False, False, {'success': inner.steps in (2, 4, 5, 6)}
            def close(inner):
                inner.closed = True
        env = FakeEnv()
        with patch.object(reach_env, 'make_env', return_value=env), \
                patch.object(reach_env, 'expert_action', return_value=np.zeros(4)), \
                patch.object(reach_env, 'observation', side_effect=lambda e, state: {'proprio': state[:4]}):
            goal, initial = reach_env.matched_goal(1, max_steps=10, settle_steps=3)
            self.assertEqual(goal['proprio'][0], 6)
            np.testing.assert_array_equal(initial, np.zeros(39))
            self.assertTrue(env.closed)
            with self.assertRaisesRegex(RuntimeError, 'successful goal'):
                reach_env.matched_goal(1, max_steps=5, settle_steps=3)


if __name__ == "__main__":
    unittest.main()
