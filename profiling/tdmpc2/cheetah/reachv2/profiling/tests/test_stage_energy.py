"""Validate stage extraction against native-order stochastic CPU work."""
import unittest
from types import SimpleNamespace
import torch
from profiling.tests.test_stages import FakeAgent
from run_stage_energy import capture, fragments


class StageEnergyTests(unittest.TestCase):
    def test_all_groups_match_native_outputs_and_state(self):
        torch.set_num_threads(1)
        for seed in (1,42):
            torch.manual_seed(seed)
            agent=FakeAgent(); agent.cfg.iterations=6
            ctx=SimpleNamespace(agent=agent,observations=torch.tensor([[.4,-.1,.3,.6]]))
            fixtures,checks=capture(ctx,fragments())
            self.assertEqual(len(checks),27)
            self.assertTrue(all(c['exact_outputs_and_rng_state'] for c in checks))
            self.assertEqual(len(fixtures),7)

    def test_real_policy_tensordict_container(self):
        from tensordict import TensorDict
        agent=FakeAgent(); agent.cfg.iterations=6
        original=agent.model.pi
        def pi(z,task):
            action,info=original(z,task)
            return action,TensorDict(info,batch_size=[z.shape[0]])
        agent.model.pi=pi
        ctx=SimpleNamespace(agent=agent,observations=torch.tensor([[.4,-.1,.3,.6]]))
        _,checks=capture(ctx,fragments())
        self.assertTrue(all(c['exact_outputs_and_rng_state'] for c in checks))

    def test_changed_stage_is_rejected(self):
        agent=FakeAgent(); agent.cfg.iterations=6
        ctx=SimpleNamespace(agent=agent,observations=torch.tensor([[.4,-.1,.3,.6]]))
        parts=fragments()
        _,names,outputs,source=parts['encode_observation']
        parts['encode_observation']=(compile(source+'\nz = z + 1','<bad stage>','exec'),names,outputs,source)
        with self.assertRaisesRegex(RuntimeError,'encode_observation'):
            capture(ctx,parts)


if __name__=='__main__': unittest.main()
