"""CPU-only source-algorithm equivalence checks (never construct a CUDA agent)."""
import ast
from contextlib import nullcontext
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from profiling.runtime import REPO_ROOT
sys.path.insert(1, str(REPO_ROOT / "tdmpc2"))
from common import math
from profiling.stages import (MAIN_GROUPS, STAGE_GROUPS, StageRecorder,
    expected_module_calls, snapshot_state, staged_estimate_value, staged_plan,
    validate_equivalence)


def original_methods():
    """Compile actual source methods without importing CUDA/dependency setup."""
    tree = ast.parse((REPO_ROOT / "tdmpc2/tdmpc2.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TDMPC2")
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name in ("act", "_plan", "_estimate_value")]
    namespace = {"torch": torch, "math": math}
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])),
                 "actual_tdmpc2_planner", "exec"), namespace)
    return namespace


class FakeModel:
    """Small, stochastic CPU modules exercise source ordering and decoding."""
    def __init__(self, cfg):
        self.cfg = cfg

    def encode(self, obs, task):
        return obs * 0.7

    def pi(self, z, task):
        mean = z[:, :self.cfg.action_dim] * 0.6
        return torch.tanh(mean + torch.randn_like(mean) * .2), {"mean": torch.tanh(mean)}

    def next(self, z, action, task):
        return torch.tanh(z + action.repeat(1, 2) * .1)

    def reward(self, z, action, task):
        reward = z.sum(-1, keepdim=True) + action.square().sum(-1, keepdim=True)
        return torch.cat([reward * .3, reward, -reward], -1)

    def Q(self, z, action, task, return_type="avg"):
        qs = torch.stack([self.reward(z, action, task) * (i + 1) for i in range(self.cfg.num_q)])
        indices = torch.randperm(self.cfg.num_q, device=qs.device)[:2]
        return math.two_hot_inv(qs[indices], self.cfg).sum(0) / 2

    def termination(self, z, task):
        return torch.sigmoid(z.sum(-1, keepdim=True))


class FakeAgent:
    def __init__(self, *, horizon=3, policy=2, episodic=False):
        self.cfg = SimpleNamespace(compile=False, mpc=True, horizon=horizon,
            iterations=2, num_samples=7, num_pi_trajs=policy, num_elites=3,
            action_dim=2, max_std=2., min_std=.05, temperature=.5,
            episodic=episodic, multitask=False, num_q=5, num_bins=3, vmin=-2., vmax=2.)
        self.device = torch.device("cpu")
        self.discount = .97
        self.model = FakeModel(self.cfg)
        self._prev_mean = torch.linspace(-.3, .7, horizon * 2).reshape(horizon, 2)

    @property
    def plan(self):
        return self._plan


for method, function in original_methods().items():
    if method in ("act", "_plan", "_estimate_value"):
        setattr(FakeAgent, method, function)


class StageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_source_equivalence_all_cohorts_and_edges(self):
        # P=N additionally checks an empty random-candidate dimension.
        for horizon in (1, 3, 5):
            for policy in (0, 2, 7):
                for t0 in (True, False):
                    for eval_mode in (True, False):
                        for episodic in (True, False):
                            with self.subTest(H=horizon, P=policy, t0=t0, eval=eval_mode, episodic=episodic):
                                agent = FakeAgent(horizon=horizon, policy=policy, episodic=episodic)
                                torch.manual_seed(213)
                                random.seed(42)
                                np.random.seed(93)
                                before = snapshot_state(agent)
                                report = validate_equivalence(agent, torch.tensor([.4, -.1, .3, .6]),
                                    t0=t0, eval_mode=eval_mode, atol=0., rtol=0.)
                                self.assertEqual(report["status"], "complete", report)
                                after = snapshot_state(agent)
                                self.assertTrue(torch.equal(before["prev_mean"], after["prev_mean"]))
                                self.assertTrue(torch.equal(before["torch"], after["torch"]))
                                self.assertNotIn("pi", agent.model.__dict__)

    def test_source_value_estimation_independent_of_planning(self):
        agent = FakeAgent(horizon=5, episodic=True)
        z = torch.rand(agent.cfg.num_samples, 4)
        actions = torch.rand(agent.cfg.horizon, agent.cfg.num_samples, 2)
        rng = torch.random.get_rng_state()
        expected = agent._estimate_value(z, actions, None)
        expected_rng = torch.random.get_rng_state()
        torch.random.set_rng_state(rng)
        recorder = StageRecorder()
        actual = staged_estimate_value(agent, z, actions, None, recorder)
        self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(torch.equal(expected_rng, torch.random.get_rng_state()))

    def test_exclusive_leaf_taxonomy_and_inactive_stages(self):
        agent = FakeAgent(horizon=1, policy=0)
        recorder = StageRecorder()
        staged_plan(agent, torch.rand(1, 4), recorder, t0=True)
        rows = recorder.finish()
        self.assertTrue(all(row["is_leaf"] for row in rows))
        groups = {row["group_id"] for row in rows}
        self.assertEqual(groups, set(MAIN_GROUPS))
        stages = {row["stage_id"] for row in rows}
        self.assertNotIn("prior_policy", stages)
        self.assertNotIn("rollout_termination", stages)
        self.assertEqual(recorder.counts["terminal_q"], agent.cfg.iterations)
        self.assertTrue(all(row["cuda_ms"] is None for row in rows))

    def test_cuda_events_preallocated_no_stage_synchronization(self):
        class Event:
            def record(self):
                pass
            def elapsed_time(self, end):
                return .25
        with mock.patch.object(torch.cuda, "Event", side_effect=lambda **kwargs: Event()) as factory, \
                mock.patch.object(torch.cuda, "synchronize") as synchronize:
            recorder = StageRecorder("cuda", capacity=2, nvtx=False)
            self.assertEqual(factory.call_count, 4)
            with recorder.range("encode"):
                pass
            with recorder.range("planner_init"):
                pass
            self.assertEqual(factory.call_count, 4)
            self.assertEqual([row["cuda_ms"] for row in recorder.finish()], [.25, .25])
            synchronize.assert_not_called()

    def test_compile_guard(self):
        agent = FakeAgent()
        agent.cfg.compile = True
        with self.assertRaisesRegex(ValueError, "compile=false"):
            staged_plan(agent, torch.rand(1, 4), StageRecorder())


if __name__ == "__main__":
    unittest.main()
