"""Loaded only when PYTHONPATH includes this folder (TD-MPC2 Reach-v2 sweep).

Our envs have no Meta-World v2, so TD-MPC2's envs.make_env is replaced by a stub that
returns one fixed, real 39-d Reach observation (HSWEEP_FIXED_OBS, .npy) and sets the
mw-reach shapes (obs 39, action 4, episode 100). The planner, checkpoint and timing
harness are unchanged; the simulator is outside the timed boundary anyway.
"""
import importlib.abc, importlib.machinery, os, sys

_OBS = os.environ.get('HSWEEP_FIXED_OBS')


def _make_fixed_env(cfg):
    import numpy as np, torch
    obs = torch.from_numpy(np.load(_OBS).astype(np.float32))
    assert obs.shape == (39,), obs.shape
    cfg.obs_shape = {'state': (39,)}
    cfg.action_dim, cfg.episode_length = 4, 100
    cfg.seed_steps = max(1000, 5 * cfg.episode_length)

    class FixedEnv:
        max_episode_steps = 100
        def reset(self, **_):
            return obs.clone()
    return FixedEnv()


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != 'envs':
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None:
            return None
        original = spec.loader.exec_module
        def exec_module(module):
            original(module)
            module.make_env = _make_fixed_env
        spec.loader.exec_module = exec_module
        return spec


if _OBS:
    sys.meta_path.insert(0, _Hook())
