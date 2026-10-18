"""Reach-v2 adapter: identical native wrappers, omit redundant read-only assignment."""
import hashlib
import importlib.metadata
import inspect
from pathlib import Path


def make_reach(cfg):
    from envs.metaworld import MetaWorldWrapper, ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE
    from envs.wrappers.timeout import Timeout
    from envs.wrappers.tensor import TensorWrapper
    env = ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE['reach-v2-goal-observable'](seed=cfg.seed)
    env = Timeout(MetaWorldWrapper(env, cfg), max_episode_steps=100)
    # Native make_env tries assigning max_episode_steps, a property without setter.
    # Timeout already exposes the identical value 100 through that property.
    return TensorWrapper(env)


def environment_manifest():
    from envs.metaworld import MetaWorldWrapper, ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE
    cls=ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE['reach-v2-goal-observable']
    paths=[Path(inspect.getfile(MetaWorldWrapper)),Path(__file__)]
    for parent in cls.__mro__:
        try:
            file=Path(inspect.getfile(parent))
            if "metaworld" in str(file): paths.append(file)
        except TypeError:pass
    packages={}
    for p in ('mujoco-py','mujoco','metaworld','gym','gymnasium'):
        try:packages[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:packages[p]=None
    return dict(environment_id='reach-v2-goal-observable',versions=packages,source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},adapter_change='Omit redundant assignment to read-only Timeout.max_episode_steps; original failure recorded in environment-preflight.log.',observation_shape=[39],action_shape=[4],action_repeat=2,timeout_decisions=100,rendering='disabled; state observation',camera='corner2 (native wrapper; not rendered)',action_delivery='CPU float32 tensor.numpy(), native MetaWorldWrapper copies action twice and steps simulator',action_normalization='native planner clamps [-1,1]; environment uses normalized action directly')
