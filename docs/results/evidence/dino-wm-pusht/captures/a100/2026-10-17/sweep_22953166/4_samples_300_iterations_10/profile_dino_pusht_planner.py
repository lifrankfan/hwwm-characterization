#!/usr/bin/env python3
"""Profile the released DINO-WM PushT observation-to-action planner path.

Clean timing uses the repository's CEMPlanner directly.  The ``stages`` mode
duplicates the same tensor operations with CUDA events and NVTX ranges so that
intrusive measurements never contaminate clean latency results.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import resource
import statistics
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import torch
from einops import repeat


SAMPLE_LEVELS = (100, 300, 600)
ITERATION_LEVELS = (5, 10, 30)


def parse_csv_ints(value):
    return tuple(int(item) for item in value.split(",") if item.strip())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("sweep", "stages"), default="sweep")
    parser.add_argument("--samples", type=parse_csv_ints, default=SAMPLE_LEVELS)
    parser.add_argument(
        "--iterations", type=parse_csv_ints, default=ITERATION_LEVELS
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument(
        "--cuda-profiler-api",
        action="store_true",
        help="Bracket the intrusive stage call with cudaProfilerStart/Stop",
    )
    parser.add_argument(
        "--stage-output-name", default="dino_pusht_stage_profile.json"
    )
    return parser.parse_args()


def percentile(sorted_values, q):
    if not sorted_values:
        return None
    index = math.ceil(q * len(sorted_values)) - 1
    return sorted_values[max(0, min(index, len(sorted_values) - 1))]


def summary(values):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return {}
    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "stdev": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
        "min": ordered[0],
        "max": ordered[-1],
        "p50": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "p95": percentile(ordered, 0.95),
        "p99": percentile(ordered, 0.99),
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path, record):
    with path.open("a") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


class DummyRun:
    def log(self, values):
        del values


def load_system(args):
    sys.path.insert(0, str(args.repo))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    from characterize_dino_wm import load_model
    from datasets.img_transforms import default_transform
    from datasets.pusht_dset import (
        ACTION_MEAN,
        ACTION_STD,
        PROPRIO_MEAN,
        PROPRIO_STD,
        STATE_MEAN,
        STATE_STD,
    )
    from planning.objectives import create_objective_fn
    from preprocessor import Preprocessor

    device = torch.device("cuda:0")
    load_args = SimpleNamespace(
        repo=args.repo,
        checkpoint=args.checkpoint,
        train_config=args.train_config,
    )
    model, config, payload, encoder_source, load_seconds = load_model(
        load_args, device
    )
    transform = default_transform(int(config.img_size))
    preprocessor = Preprocessor(
        action_mean=ACTION_MEAN,
        action_std=ACTION_STD,
        state_mean=STATE_MEAN,
        state_std=STATE_STD,
        proprio_mean=PROPRIO_MEAN,
        proprio_std=PROPRIO_STD,
        transform=transform,
    )
    objective = create_objective_fn(alpha=1, base=2, mode="last")

    # The timed boundary begins with an already-available simulator observation.
    # Deterministic representative arrays avoid including simulator or file I/O.
    rng = np.random.default_rng(args.seed)
    image_size = int(config.img_size)
    current_visual = rng.integers(
        0, 256, size=(1, 1, image_size, image_size, 3), dtype=np.uint8
    )
    goal_visual = rng.integers(
        0, 256, size=(1, 1, image_size, image_size, 3), dtype=np.uint8
    )
    current_proprio = PROPRIO_MEAN.numpy().reshape(1, 1, -1).astype(np.float32)
    goal_proprio = (
        PROPRIO_MEAN + 0.25 * PROPRIO_STD
    ).numpy().reshape(1, 1, -1).astype(np.float32)
    obs_0 = {"visual": current_visual, "proprio": current_proprio}
    obs_g = {"visual": goal_visual, "proprio": goal_proprio}

    metadata = {
        "checkpoint_epoch": payload.get("epoch"),
        "encoder_source": encoder_source,
        "model_load_seconds": load_seconds,
        "image_size": image_size,
        "history_frames_at_planner_input": 1,
        "model_num_hist": int(config.num_hist),
        "action_dim": int(model.action_encoder.in_chans),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }
    return model, preprocessor, objective, obs_0, obs_g, metadata


def make_planner(
    model, preprocessor, objective, samples, iterations, horizon, topk
):
    from planning.cem import CEMPlanner

    return CEMPlanner(
        horizon=horizon,
        topk=topk,
        num_samples=samples,
        var_scale=1,
        opt_steps=iterations,
        eval_every=1,
        wm=model,
        action_dim=int(model.action_encoder.in_chans),
        objective_fn=objective,
        preprocessor=preprocessor,
        evaluator=None,
        wandb_run=DummyRun(),
        log_filename=None,
    )


def clean_call(planner, obs_0, obs_g):
    torch.cuda.synchronize()
    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)
    cpu_start = time.process_time_ns()
    wall_start_unix = time.time_ns()
    wall_start = time.perf_counter_ns()
    cuda_start.record()
    actions, _ = planner.plan(obs_0=obs_0, obs_g=obs_g, actions=None)
    cuda_end.record()
    torch.cuda.synchronize()
    wall_end = time.perf_counter_ns()
    wall_end_unix = time.time_ns()
    cpu_end = time.process_time_ns()
    result = {
        "wall_ms": (wall_end - wall_start) / 1.0e6,
        "cuda_ms": cuda_start.elapsed_time(cuda_end),
        "process_cpu_ms": (cpu_end - cpu_start) / 1.0e6,
        "start_unix_ns": wall_start_unix,
        "end_unix_ns": wall_end_unix,
        "action_shape": list(actions.shape),
    }
    del actions
    return result


def run_sweep(args, model, preprocessor, objective, obs_0, obs_g, metadata):
    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "dino_pusht_planner_calls.jsonl"
    marker_path = args.output / "dino_pusht_power_markers.jsonl"
    raw_path.unlink(missing_ok=True)
    marker_path.unlink(missing_ok=True)
    configurations = []

    for samples in args.samples:
        for iterations in args.iterations:
            config_id = "samples_%d_iterations_%d" % (samples, iterations)
            record = {
                "config_id": config_id,
                "samples": samples,
                "iterations": iterations,
                "horizon": args.horizon,
                "topk": args.topk,
                "warmup": args.warmup,
                "requested_repeats": args.repeats,
            }
            planner = make_planner(
                model,
                preprocessor,
                objective,
                samples,
                iterations,
                args.horizon,
                args.topk,
            )
            print("CONFIG_START=" + config_id, flush=True)
            write_jsonl(
                marker_path,
                {"event": "config_start", "config_id": config_id, "unix_ns": time.time_ns()},
            )
            try:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                first = clean_call(planner, obs_0, obs_g)
                record["first_call"] = first
                for warmup_index in range(args.warmup):
                    warmup_result = clean_call(planner, obs_0, obs_g)
                    write_jsonl(
                        raw_path,
                        dict(
                            warmup_result,
                            config_id=config_id,
                            phase="warmup",
                            repeat=warmup_index,
                        ),
                    )
                torch.cuda.reset_peak_memory_stats()
                measured = []
                for repeat_index in range(args.repeats):
                    call = clean_call(planner, obs_0, obs_g)
                    measured.append(call)
                    write_jsonl(
                        raw_path,
                        dict(
                            call,
                            config_id=config_id,
                            phase="measured",
                            repeat=repeat_index,
                        ),
                    )
                record["status"] = "ok"
                record["wall_ms"] = summary([item["wall_ms"] for item in measured])
                record["cuda_ms"] = summary([item["cuda_ms"] for item in measured])
                record["process_cpu_ms"] = summary(
                    [item["process_cpu_ms"] for item in measured]
                )
                record["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
                record["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
                record["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            except torch.cuda.OutOfMemoryError as error:
                record["status"] = "cuda_oom"
                record["error"] = str(error)
                torch.cuda.empty_cache()
            except Exception as error:
                record["status"] = "error"
                record["error_type"] = type(error).__name__
                record["error"] = str(error)
            finally:
                write_jsonl(
                    marker_path,
                    {"event": "config_end", "config_id": config_id, "unix_ns": time.time_ns()},
                )
                configurations.append(record)
                print("CONFIG_RESULT=" + json.dumps(record, sort_keys=True), flush=True)
                del planner
                gc.collect()
                torch.cuda.empty_cache()

    result = {
        "scope": "PushT observation and goal observation to selected five-action chunk; simulator excluded",
        "mode": "clean_sweep",
        "metadata": metadata,
        "configurations": configurations,
    }
    output_path = args.output / "dino_pusht_planner_sweep.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print("PROFILE_JSON=%s" % output_path, flush=True)


class EventBook:
    def __init__(self):
        self.events = defaultdict(list)
        self.cpu_wall_ms = defaultdict(list)

    @contextmanager
    def cuda(self, name):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.nvtx.range_push(name)
        start.record()
        try:
            yield
        finally:
            end.record()
            torch.cuda.nvtx.range_pop()
            self.events[name].append((start, end))

    @contextmanager
    def cpu(self, name):
        torch.cuda.nvtx.range_push(name)
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            self.cpu_wall_ms[name].append((time.perf_counter_ns() - start) / 1.0e6)
            torch.cuda.nvtx.range_pop()

    def finish(self):
        torch.cuda.synchronize()
        return {
            "cuda_ms": {
                name: summary([start.elapsed_time(end) for start, end in pairs])
                for name, pairs in self.events.items()
            },
            "cpu_wall_ms": {
                name: summary(values) for name, values in self.cpu_wall_ms.items()
            },
        }


def staged_rollout(model, obs_0, act, book):
    num_obs_init = obs_0["visual"].shape[1]
    act_0 = act[:, :num_obs_init]
    action = act[:, num_obs_init:]
    with book.cuda("wm/initial_encode"):
        z = model.encode(obs_0, act_0)
    step = 0
    while step < action.shape[1]:
        with book.cuda("wm/predict_step_%d" % (step + 1)):
            z_pred = model.predict(z[:, -model.num_hist :])
        with book.cuda("wm/action_replace_concat_%d" % (step + 1)):
            z_new = z_pred[:, -1:, ...]
            z_new = model.replace_actions_from_z(
                z_new, action[:, step : step + 1, :]
            )
            z = torch.cat([z, z_new], dim=1)
        step += 1
    with book.cuda("wm/predict_final"):
        z_pred = model.predict(z[:, -model.num_hist :])
    with book.cuda("wm/final_concat_separate"):
        z_new = z_pred[:, -1:, ...]
        z = torch.cat([z, z_new], dim=1)
        z_obses, _ = model.separate_emb(z)
    return z_obses, z


@torch.inference_mode()
def staged_plan(
    model,
    preprocessor,
    objective,
    obs_0,
    obs_g,
    samples,
    iterations,
    horizon,
    topk,
    book,
):
    from utils import move_to_device

    with book.cpu("preprocess/current"):
        trans_obs_0 = preprocessor.transform_obs(obs_0)
    with book.cpu("preprocess/goal"):
        trans_obs_g = preprocessor.transform_obs(obs_g)
    with book.cuda("transfer/h2d"):
        trans_obs_0 = move_to_device(trans_obs_0, torch.device("cuda:0"))
        trans_obs_g = move_to_device(trans_obs_g, torch.device("cuda:0"))
    with book.cuda("goal_encode"):
        z_obs_g = model.encode_obs(trans_obs_g)
    with book.cuda("cem/init"):
        mu = torch.zeros(1, horizon, int(model.action_encoder.in_chans), device="cuda")
        sigma = torch.ones_like(mu)

    for iteration in range(iterations):
        label = "cem_iteration_%d" % iteration
        torch.cuda.nvtx.range_push(label)
        with book.cuda("cem/expand_inputs"):
            cur_trans_obs_0 = {
                key: repeat(value[0].unsqueeze(0), "1 ... -> n ...", n=samples)
                for key, value in trans_obs_0.items()
            }
            cur_z_obs_g = {
                key: repeat(value[0].unsqueeze(0), "1 ... -> n ...", n=samples)
                for key, value in z_obs_g.items()
            }
        with book.cuda("cem/sample_actions"):
            action = (
                torch.randn(samples, horizon, int(model.action_encoder.in_chans), device="cuda")
                * sigma[0]
                + mu[0]
            )
            action[0] = mu[0]
        torch.cuda.nvtx.range_push("world_model_rollout")
        predicted, _ = staged_rollout(model, cur_trans_obs_0, action, book)
        torch.cuda.nvtx.range_pop()
        with book.cuda("cem/objective"):
            loss = objective(predicted, cur_z_obs_g)
        with book.cuda("cem/sort_topk"):
            topk_idx = torch.argsort(loss)[:topk]
            topk_action = action[topk_idx]
        with book.cuda("cem/update_distribution"):
            mu[0] = topk_action.mean(dim=0)
            sigma[0] = topk_action.std(dim=0)
        with book.cpu("cem/host_scalar_sync"):
            loss[topk_idx[0]].item()
        torch.cuda.nvtx.range_pop()
    with book.cuda("action_select"):
        selected = mu[:, :horizon].clone()
    return selected


def run_stages(args, model, preprocessor, objective, obs_0, obs_g, metadata):
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for samples in args.samples:
        for iterations in args.iterations:
            torch.cuda.empty_cache()
            warmup_planner = make_planner(
                model,
                preprocessor,
                objective,
                samples,
                iterations,
                args.horizon,
                args.topk,
            )
            for _ in range(args.warmup):
                clean_call(warmup_planner, obs_0, obs_g)
            del warmup_planner
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            book = EventBook()
            torch.cuda.synchronize()
            wall_start = time.perf_counter_ns()
            try:
                if args.cuda_profiler_api:
                    torch.cuda.cudart().cudaProfilerStart()
                selected = staged_plan(
                    model,
                    preprocessor,
                    objective,
                    obs_0,
                    obs_g,
                    samples,
                    iterations,
                    args.horizon,
                    args.topk,
                    book,
                )
                measurements = book.finish()
                if args.cuda_profiler_api:
                    torch.cuda.cudart().cudaProfilerStop()
                wall_ms = (time.perf_counter_ns() - wall_start) / 1.0e6
                result = {
                    "samples": samples,
                    "iterations": iterations,
                    "status": "ok",
                    "wall_ms": wall_ms,
                    "action_shape": list(selected.shape),
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "stages": measurements,
                }
                del selected
            except torch.cuda.OutOfMemoryError as error:
                if args.cuda_profiler_api:
                    torch.cuda.cudart().cudaProfilerStop()
                result = {
                    "samples": samples,
                    "iterations": iterations,
                    "status": "cuda_oom",
                    "error": str(error),
                }
                torch.cuda.empty_cache()
            results.append(result)
            print("STAGE_RESULT=" + json.dumps(result, sort_keys=True), flush=True)
    payload = {"mode": "intrusive_stage_profile", "metadata": metadata, "results": results}
    output_path = args.output / args.stage_output_name
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print("PROFILE_JSON=%s" % output_path, flush=True)


def main():
    process_start = time.perf_counter()
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")

    model, preprocessor, objective, obs_0, obs_g, model_metadata = load_system(args)
    metadata = {
        **model_metadata,
        "checkpoint": str(args.checkpoint),
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "checkpoint_sha256": sha256(args.checkpoint),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_properties": str(torch.cuda.get_device_properties(0)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python": platform.python_version(),
        "hostname": platform.node(),
        "pid": os.getpid(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "process_setup_seconds": time.perf_counter() - process_start,
        "input_source": "deterministic representative PushT simulator-shaped arrays; no simulator or file I/O",
        "precision": "released FP32/default model path",
    }
    if args.mode == "sweep":
        run_sweep(args, model, preprocessor, objective, obs_0, obs_g, metadata)
    else:
        run_stages(args, model, preprocessor, objective, obs_0, obs_g, metadata)


if __name__ == "__main__":
    main()
