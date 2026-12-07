"""Configuration, real-input fixtures, and eager-only planner lifecycle.

This module deliberately imports neither torch nor the simulator at import time.
The dry-run command can validate a job without initializing a CUDA context.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from profiling.common import atomic_json, file_sha256, to_plain, validate_settings

SCHEMA_VERSION = 1
REPO_ROOT = Path(os.environ.get("TDMPC2_ROOT", Path(__file__).resolve().parents[5] / "tdmpc2")).resolve()
ARCHITECTURE_FIELDS = (
    "model_size", "num_enc_layers", "enc_dim", "num_channels", "mlp_dim",
    "latent_dim", "num_q", "num_bins", "simnorm_dim", "episodic", "obs",
)
PRECISIONS = {"strict_fp32", "tf32", "bf16_autocast", "fp16_autocast"}


class ProfileUnavailable(RuntimeError):
    """An explicitly unavailable capability, rather than a measured zero."""


class ProfileUnsupported(RuntimeError):
    """A configuration the installed hardware/software cannot execute."""


def original_path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        try:
            from hydra.utils import get_original_cwd
            base = Path(get_original_cwd())
        except (ImportError, ValueError):
            base = Path.cwd()
        path = base / path
    return path.resolve()


def config_dict(cfg: Any) -> dict:
    if dataclasses.is_dataclass(cfg):
        return to_plain(dataclasses.asdict(cfg))
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(cfg):
            return to_plain(OmegaConf.to_container(cfg, resolve=True))
    except ImportError:
        pass
    return to_plain(dict(cfg))


def resolve_cfg(raw_cfg: Any, overrides: dict | None = None):
    """Apply repository model-size presets before environment dimensions."""
    from common.parser import parse_cfg
    from omegaconf import OmegaConf, open_dict
    raw_cfg = copy.deepcopy(raw_cfg)
    with open_dict(raw_cfg):
        for key, value in (overrides or {}).items():
            raw_cfg[key] = value
        # Profile options belong to the harness, not the model dataclass.
        for key in list(raw_cfg):
            if key.startswith("profile_"):
                del raw_cfg[key]
    # Must reject BEFORE construction, including before parse_cfg side effects.
    if raw_cfg.get("compile") is not False:
        raise ValueError("This study requires compile=false; compiled execution is rejected.")
    with open_dict(raw_cfg):
        cfg = parse_cfg(raw_cfg)
    validate_settings(config_dict(cfg))
    if cfg.task != "cheetah-run" or cfg.obs != "state" or cfg.multitask:
        raise ProfileUnsupported("This harness supports single-task cheetah-run with obs=state; use its compatible checkpoint.")
    if not cfg.mpc or cfg.episodic:
        raise ProfileUnsupported("The Cheetah Run profiling baseline requires mpc=true and episodic=false.")
    if cfg.save_video:
        raise ValueError("Set save_video=false for this profiling study.")
    cfg.checkpoint = str(original_path(cfg.checkpoint))
    if not Path(cfg.checkpoint).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint}")
    return cfg


def require_cuda():
    try:
        import torch
    except ImportError as exc:
        raise ProfileUnavailable("PyTorch is missing; activate the TD-MPC2 Python environment inside your existing interactive GPU shell.") from exc
    if not torch.cuda.is_available():
        raise ProfileUnavailable("No CUDA GPU is visible to PyTorch. Manually acquire your interactive srun allocation, activate the TD-MPC2 environment, and rerun there. This script will not request an allocation or fall back to CPU.")
    return torch


def configure_precision(name: str) -> dict:
    """Choose one precision API family; never mix old/new TF32 controls."""
    import torch
    if name not in PRECISIONS:
        raise ValueError(f"profile_precision must be one of {sorted(PRECISIONS)}, got {name!r}")
    if name == "bf16_autocast" and not torch.cuda.is_bf16_supported():
        raise ProfileUnsupported("BF16 autocast is unsupported by the visible GPU/PyTorch build.")
    enabled = name == "tf32"
    # New installations expose fp32_precision; older ones use allow_tf32.
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "tf32" if enabled else "ieee"
        torch.backends.cudnn.fp32_precision = "tf32" if enabled else "ieee"
        settings = {"api": "fp32_precision", "matmul": torch.backends.cuda.matmul.fp32_precision,
                    "cudnn": torch.backends.cudnn.fp32_precision}
    else:
        torch.set_float32_matmul_precision("high" if enabled else "highest")
        torch.backends.cuda.matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled
        settings = {"api": "allow_tf32", "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                    "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                    "float32_matmul_precision": torch.get_float32_matmul_precision()}
    torch.backends.cudnn.benchmark = False
    return {"name": name, "parameter_dtype": "float32", "autocast_dtype":
            {"bf16_autocast": "bfloat16", "fp16_autocast": "float16"}.get(name), "tf32_settings": settings,
            "cudnn_benchmark": False}


def seed_all(seed: int):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def capture_state(agent) -> dict:
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "cpu": torch.random.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
            "prev_mean": agent._prev_mean.detach().clone()}


def restore_state(agent, state: dict):
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])
    agent._prev_mean.copy_(state["prev_mean"])


def rss_bytes() -> int:
    # Linux ru_maxrss is KiB; macOS reports bytes.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def gpu_memory() -> dict:
    import torch
    return {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved(),
            "cpu_peak_rss_bytes": rss_bytes(), "cpu_rss_scope": "process_lifetime_high_water_mark"}


def source_capture_metadata() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, text=True,
                                  capture_output=True, timeout=5).stdout.rstrip()
        except (OSError, subprocess.SubprocessError):
            return None
    important = ["tdmpc2/tdmpc2.py", "tdmpc2/common/world_model.py", "tdmpc2/common/layers.py",
                 "tdmpc2/common/parser.py", "tdmpc2/config.yaml", "tdmpc2/envs/dmcontrol.py",
                 "tdmpc2/envs/wrappers/tensor.py", "tdmpc2/profile_planner.py"]
    important += [str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "tdmpc2/profiling").glob("*.py")]
    dirty = git("status", "--porcelain")
    dirty_paths = []
    if dirty:
        for line in dirty.splitlines():
            # Preserve status text verbatim; hash directly identifiable files.
            path = line[3:].split(" -> ")[-1].strip('"')
            if (REPO_ROOT / path).is_file():
                dirty_paths.append(path)
    return {"git_revision": git("rev-parse", "HEAD"), "git_status": dirty,
            "source_sha256": {p: file_sha256(REPO_ROOT / p) for p in sorted(set(important + dirty_paths))
                              if (REPO_ROOT / p).is_file()}}


def system_metadata() -> dict:
    import torch
    prop = torch.cuda.get_device_properties(0)
    versions = {}
    for package in ("torch", "numpy", "hydra-core", "tensordict", "dm-control", "mujoco", "gym", "gymnasium"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    gpu = {"logical_device": 0, "model": prop.name, "total_memory_bytes": prop.total_memory,
           "compute_capability": [prop.major, prop.minor], "uuid": str(getattr(prop, "uuid", "")) or None,
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    # nvidia-smi query is metadata only. Map via UUID, not physical index 0.
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,power.limit,driver_version",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            gpu["nvidia_smi_inventory"] = result.stdout.strip().splitlines()
            for line in gpu["nvidia_smi_inventory"]:
                parts = [x.strip() for x in line.split(",")]
                if gpu["uuid"] and parts[0] == gpu["uuid"]:
                    gpu["power_limit_w"] = float(parts[2])
                    gpu["driver_version"] = parts[3]
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return {"gpu": gpu, "versions": versions, "python": sys.version, "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(), "platform": platform.platform(),
            "cpu": {"logical_count": os.cpu_count(), "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads()},
            "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
            "allocator_configuration": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_ALLOC_CONF"))}


def fixture_sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".json")


def validate_fixture_metadata(meta: dict, cfg, path: Path, check_hash: bool = True) -> dict:
    if meta.get("schema_version") != SCHEMA_VERSION or meta.get("input_kind") != "real_environment_trajectory":
        raise ValueError("Input bank must be a versioned real_environment_trajectory fixture from collect_inputs.")
    if meta.get("task") != cfg.task or meta.get("obs") != cfg.obs:
        raise ValueError("Input-bank task/observation mode is incompatible with this configuration.")
    if meta.get("checkpoint_sha256") != file_sha256(Path(cfg.checkpoint)):
        raise ValueError("Input bank was collected with a different checkpoint. Collect a separately labeled fixture for this checkpoint.")
    for key in ARCHITECTURE_FIELDS:
        if meta.get("architecture", {}).get(key) != getattr(cfg, key):
            raise ValueError(f"Input-bank architecture mismatch for {key}.")
    if check_hash and meta.get("file_sha256") != file_sha256(path):
        raise ValueError("Input-bank file hash does not match its sidecar metadata.")
    dims = meta.get("environment", {})
    if not isinstance(dims.get("action_dim"), int) or dims["action_dim"] <= 0:
        raise ValueError("Input-bank action_dim must be a positive integer.")
    if not isinstance(dims.get("episode_length"), int) or dims["episode_length"] <= 0:
        raise ValueError("Input-bank episode_length must be a positive integer.")
    if list(dims.get("obs_shape", {}).get(cfg.obs, [])) != meta.get("observation_shape"):
        raise ValueError("Input-bank observation shape conflicts with environment metadata.")
    if meta.get("observation_dtype") != "torch.float32" or not meta.get("observation_shape"):
        raise ValueError("Expected a nonempty float32 state-observation fixture.")
    if not isinstance(meta.get("count"), int) or meta["count"] < 1:
        raise ValueError("Input bank is empty or has an invalid count.")
    return dims


def load_fixture(cfg, options: dict, load_tensors=True):
    path = original_path(options.get("input_bank", ""))
    if not path.is_file() or not fixture_sidecar(path).is_file():
        raise FileNotFoundError(f"Input bank or metadata missing: {path}. Run profile_mode=collect_inputs in your GPU shell first.")
    meta = json.loads(fixture_sidecar(path).read_text())
    dims = validate_fixture_metadata(meta, cfg, path)
    cfg.obs_shape = {k: tuple(v) for k, v in dims["obs_shape"].items()}
    cfg.action_dim = dims["action_dim"]
    cfg.episode_length = dims["episode_length"]
    cfg.seed_steps = max(1000, 5 * cfg.episode_length)
    if not load_tensors:
        return None, meta
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=True)
    observations = payload.get("observations") if isinstance(payload, dict) else None
    if not isinstance(observations, torch.Tensor) or observations.device.type != "cpu":
        raise ValueError("Fixture must contain a CPU observations tensor.")
    if list(observations.shape) != [meta["count"], *meta["observation_shape"]] or str(observations.dtype) != meta["observation_dtype"]:
        raise ValueError("Fixture tensor shape/dtype does not match metadata.")
    if not bool(torch.isfinite(observations).all()):
        raise ValueError("Input-bank observations contain nonfinite values.")
    content_hash = hashlib.sha256(observations.contiguous().numpy().tobytes()).hexdigest()
    if content_hash != meta.get("observation_content_sha256"):
        raise ValueError("Fixture observation content hash mismatch.")
    return observations, meta


@dataclasses.dataclass
class RuntimeContext:
    cfg: Any
    agent: Any
    observations: Any
    output_dir: Path
    metadata: dict
    options: dict
    raw_cfg: Any = None
    cold: dict = dataclasses.field(default_factory=dict)

    def autocast(self):
        import torch
        dtype = {"bf16_autocast": torch.bfloat16, "fp16_autocast": torch.float16}.get(self.options.get("precision", "strict_fp32"))
        return torch.autocast("cuda", dtype=dtype) if dtype else contextlib.nullcontext()

    def call(self, index: int, t0=None):
        if t0 is None:
            t0 = bool(self.options.get("t0", False))
        with self.autocast():
            return self.agent.act(self.observations[index % len(self.observations)], t0=bool(t0),
                                  eval_mode=bool(self.options.get("eval_mode", True)), task=None)

    def reset_measurement_state(self):
        import torch
        seed_all(int(self.cfg.seed))
        self.agent._prev_mean.zero_()
        # Bootstrap warm-start state once, excluded from measurement.
        if not self.options.get("t0", False):
            self.call(0, t0=True)
        torch.cuda.synchronize()

    def warmup(self):
        import torch
        if self.cold.get("warmup_complete"):
            return
        warmup = int(self.options.get("warmup_calls", 20))
        self.cold["first_branch_calls"] = []
        for branch in (True, False):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            result = self.call(0, t0=branch)
            torch.cuda.synchronize()
            end = time.perf_counter_ns()
            valid = bool(torch.isfinite(result).all())
            self.cold["first_branch_calls"].append({"t0": branch, "decision_wall_ms": (end-start)/1e6,
                                                    "finite": valid, "cohort": "cold_branch"})
            if not valid:
                raise ProfileUnsupported("Nonfinite action during cold branch validation.")
            for index in range(warmup):
                self.call(index, t0=branch)
        torch.cuda.synchronize()
        self.cold.update({"warmup_complete": True, "warmup_calls_per_branch": warmup,
                          "warmup_t0_branches": [True, False], "execution_mode": "eager", "compile": False,
                          "warmup_adequacy": "not_established" if warmup < 20 else "configured_20_or_more_not_a_convergence_proof"})
        self.metadata["memory_post_warmup"] = gpu_memory()
        self.reset_measurement_state()
        atomic_json(self.output_dir / "cold_start.json", self.cold)
        atomic_json(self.output_dir / "metadata.json", self.metadata)


def build_runtime(raw_cfg, output_dir: Path, options: dict, overrides: dict | None = None) -> RuntimeContext:
    startup = time.perf_counter_ns()
    cfg = resolve_cfg(raw_cfg, overrides)
    requested = config_dict(cfg)
    observations, fixture = load_fixture(cfg, options)
    torch = require_cuda()
    precision = configure_precision(options.get("precision", "strict_fp32"))
    seed_all(int(cfg.seed))
    from tdmpc2 import TDMPC2
    construct_start = time.perf_counter_ns()
    agent = TDMPC2(cfg)
    torch.cuda.synchronize()
    construct_end = time.perf_counter_ns()
    agent.load(cfg.checkpoint)
    torch.cuda.synchronize()
    load_end = time.perf_counter_ns()
    if cfg.compile is not False or getattr(agent.plan, "__func__", None) is not getattr(agent._plan, "__func__", None):
        raise RuntimeError("Planner did not resolve to the original eager _plan implementation.")
    metadata = {"schema_version": SCHEMA_VERSION, "execution_mode": "eager", "compile": False,
                "requested_configuration": requested, "configuration": config_dict(cfg),
                "requested_iterations": requested["iterations"], "effective_iterations": cfg.iterations,
                "checkpoint": cfg.checkpoint, "checkpoint_sha256": file_sha256(Path(cfg.checkpoint)),
                "input_bank": str(original_path(options["input_bank"])), "input_fixture": fixture,
                "input_sha256": fixture["file_sha256"], "precision": precision, "profile_options": dict(options),
                "eval_mode": bool(options.get("eval_mode", True)), "t0": bool(options.get("t0", False)),
                "state_policy": "first_step_each_call" if options.get("t0", False) else "carry",
                "observation_order": "cycle_in_saved_order_starting_at_zero", "evaluation_seed": cfg.seed,
                "input_collection_seed": fixture.get("collection_seed"), "percentile_method": "nearest_rank",
                "boundary": "cpu_observation_to_cpu_action", "memory_post_load": gpu_memory(),
                "launch_command": list(sys.argv), **system_metadata(), **source_capture_metadata()}
    identity = {k: metadata[k] for k in ("configuration", "checkpoint_sha256", "input_sha256", "precision", "eval_mode", "t0", "state_policy")}
    metadata["config_id"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    metadata["run_id"] = output_dir.name
    cold = {"agent_construction_ms": (construct_end-construct_start)/1e6,
            "checkpoint_load_ms": (load_end-construct_end)/1e6,
            "startup_to_loaded_ms": (load_end-startup)/1e6,
            "timing_scope": "build_runtime_entry_to_checkpoint_loaded; Python imports before entry excluded"}
    ctx = RuntimeContext(cfg, agent, observations, output_dir, metadata, dict(options), copy.deepcopy(raw_cfg), cold)
    atomic_json(output_dir / "metadata.json", metadata)
    atomic_json(output_dir / "cold_start.json", cold)
    return ctx


def clone_runtime(ctx: RuntimeContext, overrides: dict) -> RuntimeContext:
    """Fresh model/state for correctness edge cases; never measured as baseline."""
    suffix = "_".join(f"{key}-{value}" for key, value in sorted(overrides.items()))
    target = ctx.output_dir / "validation_cases" / suffix
    target.mkdir(parents=True, exist_ok=True)
    return build_runtime(ctx.raw_cfg, target, ctx.options, overrides=overrides)


def dry_run(raw_cfg, output_dir: Path, options: dict) -> dict:
    """Resolve and validate without importing torch, models, or environments."""
    cfg = resolve_cfg(raw_cfg)
    fixture = None
    if options.get("mode") != "collect_inputs" and options.get("input_bank"):
        _, fixture = load_fixture(cfg, options, load_tensors=False)
    elif options.get("mode") != "collect_inputs":
        raise ValueError("profile_input_bank is required for replay modes.")
    record = {"schema_version": SCHEMA_VERSION, "status": "complete", "dry_run": True,
              "compile": False, "execution_mode": "eager", "configuration": config_dict(cfg),
              "options": options, "checkpoint_sha256": file_sha256(Path(cfg.checkpoint)),
              "input_fixture": fixture, "cuda_initialized": False,
              "validation_scope": "configuration_paths_fixture_sidecar_and_file_hash; tensor/checkpoint shapes checked on GPU run",
              "launch_command": list(sys.argv)}
    atomic_json(output_dir / "dry_run.json", record)
    return record


def collect_inputs(raw_cfg, output_dir: Path, options: dict) -> dict:
    """Collect real fixed-seed Cheetah Run observations using the actual checkpoint."""
    cfg = resolve_cfg(raw_cfg)
    torch = require_cuda()
    configure_precision(options.get("precision", "strict_fp32"))
    if options.get("precision", "strict_fp32") != "strict_fp32":
        raise ValueError("Collect the shared input bank with profile_precision=strict_fp32.")
    collection_seed = int(options.get("input_seed", cfg.seed))
    cfg.seed = collection_seed
    seed_all(collection_seed)
    os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        from envs import make_env
        env = make_env(cfg)
    except (ImportError, ValueError, RuntimeError) as exc:
        raise ProfileUnavailable(f"Could not create the real Cheetah Run environment: {exc}. Activate the project's DeepMind Control/MuJoCo environment; no synthetic input bank was substituted.") from exc
    from tdmpc2 import TDMPC2
    agent = TDMPC2(cfg)
    agent.load(cfg.checkpoint)
    count = int(options.get("input_count", 128))
    if count < 1:
        raise ValueError("profile_input_count must be positive.")
    observations, records = [], []
    obs, episode, step = env.reset(), 0, 0
    try:
        for index in range(count):
            if not isinstance(obs, torch.Tensor) or obs.device.type != "cpu" or not bool(torch.isfinite(obs).all()):
                raise ValueError("The environment did not return a finite CPU observation tensor.")
            observations.append(obs.detach().clone().contiguous())
            records.append({"input_id": index, "episode": episode, "step": step, "t0": step == 0})
            action = agent.act(obs, t0=step == 0, eval_mode=True, task=None)
            if not bool(torch.isfinite(action).all()):
                raise ValueError("Collection policy returned a nonfinite action.")
            obs, reward, done, info = env.step(action)
            step += 1
            if done:
                obs, episode, step = env.reset(), episode + 1, 0
    finally:
        close = getattr(env.unwrapped, "close", None)
        if close is not None:
            close()
    bank = torch.stack(observations).cpu().contiguous()
    destination = original_path(options.get("input_bank") or str(output_dir / "cheetah-run.pt"))
    if destination.exists() or fixture_sidecar(destination).exists():
        raise FileExistsError(f"Refusing to overwrite an existing input bank: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp-{os.getpid()}")
    torch.save({"observations": bank}, temporary)
    temporary.replace(destination)
    environment = {"obs_shape": to_plain(cfg.obs_shape), "action_dim": cfg.action_dim,
                   "episode_length": cfg.episode_length, "action_repeat": 2,
                   "action_repeat_source": "local envs/dmcontrol.py DMControlWrapper.step", "timeout_steps": cfg.episode_length}
    meta = {"schema_version": SCHEMA_VERSION, "input_kind": "real_environment_trajectory",
            "task": cfg.task, "obs": cfg.obs, "count": count, "collection_seed": collection_seed,
            "checkpoint_sha256": file_sha256(Path(cfg.checkpoint)), "checkpoint": cfg.checkpoint,
            "architecture": {key: getattr(cfg, key) for key in ARCHITECTURE_FIELDS},
            "environment": environment, "collection_configuration": config_dict(cfg),
            "collection_policy": "original agent.act eval_mode=true strict_fp32 compile=false",
            "compile": False, "execution_mode": "eager", "observation_order": records,
            "observation_shape": list(bank.shape[1:]), "observation_dtype": str(bank.dtype),
            "observation_content_sha256": hashlib.sha256(bank.numpy().tobytes()).hexdigest(),
            "file_sha256": file_sha256(destination), **source_capture_metadata()}
    atomic_json(fixture_sidecar(destination), meta)
    atomic_json(output_dir / "input_collection.json", meta)
    return {"status": "complete", "input_bank": str(destination), "input_count": count,
            "input_sha256": meta["file_sha256"], "input_metadata": str(fixture_sidecar(destination)),
            "collection_seed": collection_seed, "compile": False, "execution_mode": "eager"}
