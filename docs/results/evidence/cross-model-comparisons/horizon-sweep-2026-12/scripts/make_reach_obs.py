"""Write one real Meta-World Reach observation (seed 1, after the TD-MPC2 wrapper's zero step)."""
import sys, numpy as np, metaworld
env = metaworld.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE['reach-v3-goal-observable'](seed=1)
obs, _ = env.reset(seed=1)
env.step(np.zeros(env.action_space.shape))
obs = np.asarray(obs, dtype=np.float32)
assert obs.shape == (39,), obs.shape
np.save(sys.argv[1], obs); print(obs.tolist())
