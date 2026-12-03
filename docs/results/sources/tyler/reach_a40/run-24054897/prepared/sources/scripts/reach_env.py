"""Pinned Meta-World v3 API, isolated from DINO-WM's legacy gym package."""
import numpy as np


def make_env(seed, image_size=224, camera="corner", max_steps=500):
    import gymnasium as gym
    import metaworld  # noqa: F401: registers the Gymnasium environments

    return gym.make(
        "Meta-World/MT1", env_name="reach-v3", seed=int(seed),
        render_mode="rgb_array", camera_name=camera,
        width=image_size, height=image_size, max_episode_steps=max_steps,
        terminate_on_success=False,
    )


def observation(env, state):
    # The full benchmark state contains the target coordinates. Only measured
    # hand position and gripper opening enter the world model as proprioception.
    frame = np.asarray(env.render(), dtype=np.uint8)
    return {"visual": frame.copy(), "proprio": np.asarray(state[:4], dtype=np.float32).copy()}


def expert_action(state):
    from metaworld.policies.sawyer_reach_v3_policy import SawyerReachV3Policy

    return np.clip(SawyerReachV3Policy().get_action(state), -1, 1).astype(np.float32)


def matched_goal(seed, image_size=224, camera="corner", max_steps=500, settle_steps=1):
    """Generate a successful goal on a second env, preserving the live start."""
    env = make_env(seed, image_size, camera, max_steps)
    try:
        initial, _ = env.reset(seed=int(seed))
        state = initial.copy()
        if settle_steps < 1:
            raise ValueError("settle_steps must be positive")
        consecutive = 0
        for _ in range(max_steps):
            state, _, terminated, truncated, info = env.step(expert_action(state))
            consecutive = consecutive + 1 if bool(info.get("success", False)) else 0
            if consecutive >= settle_steps:
                return observation(env, state), initial
            if terminated or truncated:
                break
        raise RuntimeError(f"Expert did not produce a successful goal for seed {seed}")
    finally:
        env.close()
