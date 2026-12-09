#!/usr/bin/env python3
"""ReachV3 collection/checks on CPU; live planning on CPU or an allocated GPU."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

# CPU wrappers hide CUDA. An explicit --device cuda additionally requires Slurm.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dino_wm"))

import numpy as np
from reach_env import expert_action, make_env, matched_goal, observation


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def run_episode(seed, steps, image_size, camera, policy, noise):
    env = make_env(seed, image_size, camera, steps)
    rng = np.random.default_rng(seed)
    try:
        state, _ = env.reset(seed=seed)
        obs = observation(env, state)
        frames, proprios, states = [obs["visual"]], [obs["proprio"]], [state.copy()]
        actions, rewards, successes, terminateds, truncateds = [], [], [], [], []
        for _ in range(steps):
            if policy == "random":
                action = rng.uniform(-1, 1, 4).astype(np.float32)
            else:
                action = expert_action(state)
                if policy == "noisy-expert":
                    action = np.clip(action + rng.normal(0, noise, 4), -1, 1).astype(np.float32)
            state, reward, terminated, truncated, info = env.step(action)
            obs = observation(env, state)
            actions.append(action.copy())
            rewards.append(reward)
            successes.append(bool(info.get("success", False)))
            terminateds.append(terminated)
            truncateds.append(truncated)
            frames.append(obs["visual"])
            proprios.append(obs["proprio"])
            states.append(state.copy())
            if terminated or truncated:
                break
        return {
            "visual": np.stack(frames), "proprio": np.stack(proprios),
            "state": np.stack(states).astype(np.float32),
            "action": np.stack(actions), "reward": np.asarray(rewards, dtype=np.float32),
            "success": np.asarray(successes), "terminated": np.asarray(terminateds),
            "truncated": np.asarray(truncateds), "seed": np.asarray(seed, dtype=np.int64),
            "policy": np.asarray(policy),
        }
    finally:
        env.close()


def collect(args):
    if args.steps < 8:
        raise ValueError("Collect at least 8 transitions per episode for training/validation")
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise ValueError(f"Refusing to overwrite a nonempty dataset: {out}")
    out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema_version": 1, "task": "reach-v3", "image_size": args.image_size,
        "camera": args.camera, "seed": args.seed, "steps": args.steps,
        "train_episodes": args.train_episodes, "val_episodes": args.val_episodes,
        "policy": args.policy, "noise_std": args.noise,
        "proprio_indices": [0, 1, 2, 3], "action_scaling": "identity",
        "metaworld_version": importlib.metadata.version("metaworld"),
        "mujoco_version": importlib.metadata.version("mujoco"),
        "split": "disjoint episode seeds; not an official MT1 evaluation protocol",
    }
    progress_file = out / "collection.json"
    if args.resume and any(out.iterdir()):
        if not progress_file.exists() or json.loads(progress_file.read_text()) != metadata:
            raise ValueError("Cannot resume: collection settings do not match collection.json")
    progress_file.write_text(json.dumps(metadata, indent=2) + "\n")
    # Commit metadata only after all episodes/statistics have been collected.
    # An interrupted collection is deliberately rejected by the dataset loader.
    train_sum = train_square = prop_sum = prop_square = None
    train_count = 0
    offset = 0
    for split, count in (("train", args.train_episodes), ("val", args.val_episodes)):
        (out / split).mkdir(exist_ok=True)
        for idx in range(count):
            seed = args.seed + offset
            offset += 1
            policy = args.policy
            if policy == "mixed":
                policy = ("expert", "noisy-expert", "random")[idx % 3]
            file = out / split / f"episode_{idx:05d}.npz"
            if args.resume and file.exists():
                with np.load(file, allow_pickle=False) as saved:
                    episode = {key: saved[key].copy() for key in saved.files}
                if int(episode["seed"]) != seed or str(episode["policy"]) != policy:
                    raise ValueError(f"Existing episode does not match requested collection: {file}")
                if (len(episode["action"]) != args.steps or
                        len(episode["visual"]) != len(episode["action"]) + 1):
                    raise ValueError(f"Existing episode is incomplete: {file}")
            else:
                episode = run_episode(seed, args.steps, args.image_size, args.camera, policy, args.noise)
                temporary = file.with_suffix(".partial.npz")
                np.savez_compressed(temporary, **episode)
                temporary.replace(file)
            if split == "train":
                state = episode["state"].astype(np.float64)
                proprio = episode["proprio"].astype(np.float64)
                if train_sum is None:
                    train_sum, train_square = np.zeros(state.shape[1]), np.zeros(state.shape[1])
                    prop_sum, prop_square = np.zeros(4), np.zeros(4)
                train_sum += state.sum(0)
                train_square += (state ** 2).sum(0)
                prop_sum += proprio.sum(0)
                prop_square += (proprio ** 2).sum(0)
                train_count += len(state)
            print(json.dumps({"split": split, "episode": idx, "seed": seed,
                              "policy": policy, "transitions": len(episode["action"]),
                              "success": bool(episode["success"].any())}), flush=True)
    state_mean, proprio_mean = train_sum / train_count, prop_sum / train_count
    state_std = np.maximum(np.sqrt(np.maximum(train_square / train_count - state_mean ** 2, 0)), 1e-3)
    proprio_std = np.maximum(np.sqrt(np.maximum(prop_square / train_count - proprio_mean ** 2, 0)), 1e-3)
    stats = dict(state_mean=state_mean, state_std=state_std,
                 proprio_mean=proprio_mean, proprio_std=proprio_std)
    stats_file = out / "stats.npz"
    unchanged = False
    if args.resume and stats_file.exists():
        with np.load(stats_file, allow_pickle=False) as previous:
            unchanged = all(key in previous and np.array_equal(previous[key], value)
                            for key, value in stats.items())
    if not unchanged:
        np.savez(stats_file, **stats)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Dataset ready: {out}")


def random_baseline(args):
    """Same seeded task/success signal as plan(); no neural model or rendering."""
    results = []
    for index in range(args.episodes):
        seed = args.seed + index
        rng = np.random.default_rng(seed)
        env = make_env(seed, 64, "corner", args.max_steps)
        try:
            state, _ = env.reset(seed=seed)
            success = False
            for step in range(args.max_steps):
                action = (expert_action(state) if args.policy == "expert" else
                          rng.uniform(-1, 1, 4).astype(np.float32))
                state, _, terminated, truncated, info = env.step(action)
                success |= bool(info.get("success", False))
                if success or terminated or truncated:
                    break
            results.append({"seed": seed, "steps": step + 1, "success": success})
        finally:
            env.close()
    report = {"device": "cpu", "controller": "expert" if args.policy == "expert" else "uniform_random",
              "protocol": "seeded development task success; no rendering or neural timing",
              "max_steps": args.max_steps, "episodes": results,
              "success_rate": float(np.mean([episode["success"] for episode in results]))}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def check(args):
    episode = run_episode(args.seed, args.steps, args.image_size, args.camera, "expert", 0)
    from OpenGL import GL
    # The render context has been closed; report the software-only environment
    # settings here. Renderer identity is verified while live below.
    env = make_env(args.seed, 64, args.camera, 2)
    try:
        env.reset(seed=args.seed)
        env.render()
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        if "llvmpipe" not in renderer.lower() and "softpipe" not in renderer.lower():
            raise RuntimeError(f"Expected software rendering, got: {renderer}")
    finally:
        env.close()
    result = {"task": "reach-v3", "device": "cpu", "renderer": renderer,
              "transitions": len(episode["action"]), "success": bool(episode["success"].any()),
              "visual_shape": list(episode["visual"].shape),
              "proprio_shape": list(episode["proprio"].shape)}
    print(json.dumps(result, indent=2))
    if not result["success"]:
        raise RuntimeError("Expert did not succeed within the check horizon")


def plan(args):
    import torch
    from datasets.img_transforms import default_transform
    from reach_planning import load_world_model, plan_cem, transform_observations
    from reach_timing import StageTimings

    if args.device == "cuda":
        if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_JOB_GPUS"):
            raise ValueError("CUDA planning requires an explicitly allocated Slurm GPU job")
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
    device = torch.device(args.device)
    def timing_clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()
    run_start = time.perf_counter()
    checkpoint = args.checkpoint.resolve()
    config = args.config.resolve() if args.config else checkpoint.parent.parent / "hydra.yaml"
    model, cfg = load_world_model(checkpoint, config)
    model.to(device)
    data = args.data_path.resolve() if args.data_path else Path(cfg.env.dataset.data_path)
    from datasets.reach_v3_dset import ReachV3Dataset
    dataset = ReachV3Dataset(data, "train", normalize_action=cfg.normalize_action)
    camera = dataset.metadata["camera"]
    image_size = dataset.metadata["image_size"]
    transform = default_transform(cfg.img_size)
    torch.set_num_threads(args.threads)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    setup_seconds = time.perf_counter() - run_start
    results = []
    def build_summary():
        return {"device": str(device), "checkpoint": str(checkpoint),
                   "torch_version": str(torch.__version__), "cuda_runtime": torch.version.cuda,
                   "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                   "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                   "protocol": "seeded paired-goal development evaluation; not official MT1",
                   "goal_fixture": {"consecutive_expert_successes": args.goal_settle_steps},
                   "setup_seconds": setup_seconds,
                   "run_wall_seconds": time.perf_counter() - run_start,
               "workload": {"samples": args.samples, "iterations": args.iterations,
                            "max_steps": args.max_steps,
                                "future_horizon": args.horizon, "execute_prefix": args.execute,
                                "max_history_frames": cfg.num_hist, "frameskip": cfg.frameskip,
                                "physical_action_dim": 4, "predictor_depth": cfg.predictor.depth,
                                "precision": str(next(model.parameters()).dtype),
                                "detailed_stage_profiling": args.profile_stages,
                                "predictor_calls_per_search": args.iterations * args.horizon},
                   "requested_episodes": args.episodes,
                   "complete_evaluation": len(results) == args.episodes and not any(r["time_limited"] for r in results),
                   "wall_seconds_limit": args.wall_seconds,
                   "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                   "success_rate": float(np.mean([result["success"] for result in results])) if results else None,
                   "episodes": results}

    for idx in range(args.episodes):
        episode_start = time.perf_counter()
        if args.wall_seconds and time.perf_counter() - run_start >= args.wall_seconds:
            break
        timings = StageTimings(clock=timing_clock)
        seed = args.seed + idx
        with timings.measure("goal_fixture_generation"):
            goal, goal_initial = matched_goal(seed, image_size, camera, settle_steps=args.goal_settle_steps)
        with timings.measure("environment_initialization"):
            env = make_env(seed, image_size, camera, args.max_steps)
        try:
            with timings.measure("environment_reset"):
                state, _ = env.reset(seed=seed)
                if not np.allclose(state, goal_initial, atol=1e-6):
                    raise RuntimeError("Goal and start environments are not the same seeded task instance")
                history = [observation(env, state)]
            past_actions = []
            with timings.measure("goal_preprocessing"):
                encoded_goal = transform_observations([goal], transform, dataset.proprio_mean, dataset.proprio_std)
                encoded_goal = {key: value.to(device) for key, value in encoded_goal.items()}
            with timings.measure("goal_encoding"), torch.no_grad():
                goal_features = model.encode_obs(encoded_goal)
            success = False
            history_frames_per_call = []
            action_trace = []
            proprio_trace = [history[-1]["proprio"].tolist()]
            steps = 0
            time_limited = False
            benchmark_distance = minimum_benchmark_distance = None
            while steps < args.max_steps:
                if args.wall_seconds and time.perf_counter() - run_start >= args.wall_seconds:
                    time_limited = True
                    break
                with timings.measure("control_cycle"):
                    history_frames_per_call.append(len(history))
                    with timings.measure("observation_preprocessing"):
                        current = transform_observations(history, transform, dataset.proprio_mean, dataset.proprio_std)
                        current = {key: value.to(device) for key, value in current.items()}
                    with timings.measure("cem_search"):
                        actions = plan_cem(model, current, goal_features, past_actions,
                                           args.horizon, args.samples, args.iterations, args.topk,
                                           args.alpha, generator,
                                           timings=timings if args.profile_stages else None)
                    done = False
                    for action in actions[:args.execute]:
                        with timings.measure("environment_step"):
                            state, _, terminated, truncated, info = env.step(action)
                            if "obj_to_target" in info:
                                benchmark_distance = float(info["obj_to_target"])
                                minimum_benchmark_distance = (benchmark_distance if minimum_benchmark_distance is None else
                                                              min(minimum_benchmark_distance, benchmark_distance))
                        steps += 1
                        action_trace.append(action.tolist())
                        proprio_trace.append(np.asarray(state[:4]).tolist())
                        success |= bool(info.get("success", False))
                        past_actions.append(action.copy())
                        with timings.measure("observation_rendering"):
                            history.append(observation(env, state))
                        if len(history) > cfg.num_hist:
                            history.pop(0)
                            past_actions.pop(0)
                        done = success or terminated or truncated or steps >= args.max_steps
                        if done:
                            break
                if done:
                    break
        finally:
            with timings.measure("environment_close"):
                env.close()
        stages = timings.report()
        results.append({"seed": seed, "success": success, "steps": steps,
                        "action_trace": action_trace, "proprio_trace": proprio_trace,
                        "goal_proprio": goal["proprio"].tolist(),
                        "final_benchmark_distance": benchmark_distance,
                        "minimum_benchmark_distance": minimum_benchmark_distance,
                        "final_distance_to_supplied_goal_hand": float(np.linalg.norm(np.asarray(proprio_trace[-1][:3]) - goal["proprio"][:3])),
                        "time_limited": time_limited,
                        "planning_calls": stages.get("cem_search", {}).get("calls", 0),
                        "mean_planning_seconds": stages.get("cem_search", {}).get("mean_seconds"),
                        "mean_control_cycle_seconds": stages.get("control_cycle", {}).get("mean_seconds"),
                        "episode_wall_seconds": time.perf_counter() - episode_start,
                        "history_frames_per_call": history_frames_per_call,
                        "timings": {"clock": "CUDA synchronized wall clock" if device.type == "cuda" else "time.perf_counter", "device": str(device),
                                    "stages": stages}})
        print(json.dumps(results[-1]), flush=True)
        if args.output:
            progress = args.output.with_name(args.output.stem + "-progress.json")
            progress.parent.mkdir(parents=True, exist_ok=True)
            temporary = progress.with_name(progress.name + ".partial")
            temporary.write_text(json.dumps(dict(build_summary(), progress_snapshot=True), indent=2) + "\n")
            temporary.replace(progress)
    summary = build_summary()
    if args.output:
        if args.output.exists():
            raise ValueError(f"Refusing to overwrite {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name, function in (("collect", collect), ("check", check)):
        sub = subs.add_parser(name)
        sub.set_defaults(function=function)
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--steps", type=positive, default=100)
        sub.add_argument("--image-size", type=positive, default=224)
        sub.add_argument("--camera", default="corner")
        if name == "collect":
            sub.add_argument("--output", type=Path, default=ROOT / "data/reach-v3")
            sub.add_argument("--train-episodes", type=positive, default=3)
            sub.add_argument("--val-episodes", type=positive, default=1)
            sub.add_argument("--policy", choices=("expert", "noisy-expert", "random", "mixed"), default="mixed")
            sub.add_argument("--noise", type=float, default=0.1)
            sub.add_argument("--resume", action="store_true",
                             help="Reuse complete episodes only when all collection settings match")
    baseline = subs.add_parser("random-baseline")
    baseline.set_defaults(function=random_baseline)
    baseline.add_argument("--seed", type=int, default=10000)
    baseline.add_argument("--episodes", type=positive, default=3)
    baseline.add_argument("--max-steps", type=positive, default=30)
    baseline.add_argument("--output", type=Path)
    baseline.add_argument("--policy", choices=("random", "expert"), default="random")
    sub = subs.add_parser("plan")
    sub.set_defaults(function=plan)
    sub.add_argument("--checkpoint", type=Path, required=True)
    sub.add_argument("--config", type=Path)
    sub.add_argument("--data-path", type=Path)
    sub.add_argument("--output", type=Path)
    sub.add_argument("--seed", type=int, default=10000)
    sub.add_argument("--episodes", type=positive, default=1)
    sub.add_argument("--max-steps", type=positive, default=30)
    sub.add_argument("--horizon", type=positive, default=5)
    sub.add_argument("--execute", type=positive, default=1)
    sub.add_argument("--samples", type=positive, default=16)
    sub.add_argument("--iterations", type=positive, default=2)
    sub.add_argument("--topk", type=positive, default=4)
    sub.add_argument("--alpha", type=float, default=1.0)
    sub.add_argument("--threads", type=positive, default=2)
    sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    sub.add_argument("--goal-settle-steps", type=positive, default=1,
                     help="Consecutive expert-success steps before capturing the goal; 1 preserves the original protocol")
    sub.add_argument("--wall-seconds", type=positive,
                     help="Soft whole-run deadline; incomplete evaluations are marked explicitly")
    sub.add_argument("--profile-stages", action="store_true",
                     help="Time nested CEM/encoder/predictor stages; CUDA timing synchronizes and adds overhead")
    args = parser.parse_args()
    if getattr(args, "device", "cpu") == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.seed < 0 or args.seed > 2 ** 32 - 100000:
        parser.error("seed must be in [0, 2**32-100000]")
    if args.command == "collect" and (not np.isfinite(args.noise) or args.noise < 0):
        parser.error("noise must be finite and nonnegative")
    if args.command == "plan":
        if not 2 <= args.topk <= args.samples or args.execute > args.horizon:
            parser.error("need 2<=topk<=samples and execute<=horizon")
        if not np.isfinite(args.alpha) or args.alpha < 0:
            parser.error("alpha must be finite and nonnegative")
        if args.output and args.output.exists():
            parser.error("output already exists")
    if args.command == "random-baseline" and args.output and args.output.exists():
        parser.error("output already exists")
    args.function(args)


if __name__ == "__main__":
    main()
