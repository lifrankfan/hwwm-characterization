"""CPU checks: CLI selection and planner mirror parity. Run with unittest."""
import contextlib
import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile_inference as profile


class ArgumentsTest(unittest.TestCase):
    def test_task_sets_and_presets(self):
        for task in ('cheetah-run', 'cheetah-jump'):
            args, settings, paths = profile.arguments(['--task', task])
            self.assertEqual(settings, profile.PRESETS['upstream'])
            self.assertEqual([p.name for p in paths], [f'{task}-{i}.pt' for i in (1, 2, 3)])
        _, settings, paths = profile.arguments([
            '--checkpoint', str(paths[0]), '--preset', 'custom',
            '--horizon', '1', '--num-pi-trajs', '0'])
        self.assertEqual(len(paths), 1)
        self.assertEqual(settings['horizon'], 1)
        self.assertEqual(settings['num_pi_trajs'], 0)

    def test_invalid_settings_and_missing_files(self):
        cases = [(['--horizon', '1'], 'require --preset custom'),
                 (['--preset', 'custom', '--num-samples', '0'], 'must be positive'),
                 (['--preset', 'custom', '--num-elites', '65'], 'must not exceed'),
                 (['--preset', 'custom', '--num-pi-trajs', '-1'], 'between zero'),
                 (['--preset', 'custom', '--num-pi-trajs', '65'], 'between zero'),
                 (['--warmup', '0'], 'must be positive'),
                 (['--repeats', '0'], 'must be positive'),
                 (['--checkpoint-dir', '/definitely-missing-profile-checkpoints'], 'Missing checkpoints')]
        import io
        for argv, message in cases:
            stream = io.StringIO()
            with contextlib.redirect_stderr(stream), self.assertRaises(SystemExit):
                profile.arguments(argv)
            self.assertIn(message, stream.getvalue())
            if 'Missing' in message:
                for seed in (1, 2, 3):
                    self.assertIn(f'cheetah-run-{seed}.pt', stream.getvalue())

    def test_summary(self):
        self.assertEqual(profile.summarize([1., 2., 3.])['median_ms'], 2.)
        self.assertAlmostEqual(profile.summarize([1., 2., 3.])['p95_ms'], 2.9)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires TD-MPC2 Python environment')
class PlannerParityTest(unittest.TestCase):
    def test_cpu_parity_against_original_planner(self):
        import torch
        sys.path.insert(0, str(profile.ROOT / 'tdmpc2'))
        from tdmpc2 import TDMPC2
        from common import math
        profile.torch, profile.math = torch, math

        class Model(torch.nn.Module):
            def encode(self, obs, task):
                return obs

            def pi(self, z, task):
                return torch.tanh(z[:, :2] + torch.randn_like(z[:, :2])), {}

            def next(self, z, a, task):
                return z + torch.cat((a, a), dim=1) * 0.1

            def reward(self, z, a, task):
                return z[:, :1] + a.sum(1, keepdim=True)

            def Q(self, z, a, task, return_type):
                # Exercise the stochastic critic draw as well as policy sampling.
                draw = torch.randperm(5)[:2].float().mean()
                return z.sum(1, keepdim=True) + a.sum(1, keepdim=True) + draw

            def termination(self, z, task):
                return (z[:, :1] > 0.5).float()

        class Recorder:
            def __init__(self):
                self.counts = dict.fromkeys(profile.STAGES, 0)

            @contextlib.contextmanager
            def stage(self, name):
                self.counts[name] += 1
                yield

        for horizon in (1, 3):
            for proposals in (0, 2):
                for episodic in (False, True):
                    for t0 in (False, True):
                        agent = TDMPC2.__new__(TDMPC2)
                        torch.nn.Module.__init__(agent)
                        agent.cfg = SimpleNamespace(horizon=horizon, num_pi_trajs=proposals,
                            action_dim=2, num_samples=8, iterations=2, num_elites=3,
                            max_std=2., min_std=.05, temperature=.5, multitask=False,
                            episodic=episodic, num_bins=0)
                        agent.device = torch.device('cpu')
                        agent.model = Model()
                        agent.discount = .99
                        previous = torch.arange(horizon * 2).reshape(horizon, 2).float() * .1
                        agent._prev_mean = previous.clone()
                        obs = torch.tensor([[.1, .2, .3, .4]])
                        torch.manual_seed(42)
                        with torch.no_grad():
                            expected = agent._plan(obs, t0=t0, eval_mode=True)
                        expected_mean = agent._prev_mean.clone()
                        expected_rng = torch.get_rng_state()
                        agent._prev_mean.copy_(previous)
                        torch.manual_seed(42)
                        recorder = Recorder()
                        with torch.no_grad():
                            actual = profile.instrumented_plan(agent, obs, recorder, t0)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        torch.testing.assert_close(agent._prev_mean, expected_mean, rtol=0, atol=0)
                        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
                        self.assertEqual(recorder.counts, {
                            s: 2 if s in profile.STAGES[2:6] else 1 for s in profile.STAGES})


if __name__ == '__main__':
    unittest.main()
