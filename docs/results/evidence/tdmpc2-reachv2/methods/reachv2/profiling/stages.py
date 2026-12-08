"""Opt-in, faithful eager planner instrumentation; the clean agent stays untouched.

CUDA event pairs are allocated before calls, then read after one call-level
synchronization.  Leaf ranges are disjoint.  NVTX nesting supplies launch-side
call/iteration/step correlation to external profilers.
"""
from collections import Counter
from contextlib import contextmanager, nullcontext
import random
import time

import numpy as np
import torch


STAGE_GROUPS = {
    "transfer_h2d": "observation_h2d",
    "encode": "encode_observation",
    "prior_policy": "prepare_proposals",
    "prior_dynamics": "prepare_proposals",
    "planner_init": "prepare_proposals",
    "sample_actions": "sample_candidates",
    "rollout_reward": "rollout_and_score",
    "reward_decode": "rollout_and_score",
    "rollout_dynamics": "rollout_and_score",
    "return_accumulate": "rollout_and_score",
    "rollout_termination": "rollout_and_score",
    "terminal_policy": "estimate_tail",
    # Preserve WorldModel.Q intact, including the complete ensemble and RNG.
    "terminal_q": "estimate_tail",
    "elite_select": "update_distribution",
    "distribution_update": "update_distribution",
    "action_select": "select_action",
    "transfer_d2h": "action_d2h",
}
MAIN_GROUPS = (
    "encode_observation", "prepare_proposals", "sample_candidates",
    "rollout_and_score", "estimate_tail", "update_distribution", "select_action",
)


def expected_module_calls(cfg):
    h, i, p = cfg.horizon, cfg.iterations, cfg.num_pi_trajs
    return {
        "encode": 1, "prior_policy": h if p else 0,
        "prior_dynamics": h - 1 if p else 0,
        "rollout_reward": i * h, "rollout_dynamics": i * h,
        "rollout_termination": i * h if cfg.episodic else 0,
        "terminal_policy": i, "terminal_q": i,
        "sample_actions": i, "elite_select": i, "distribution_update": i,
    }


def stage_capacity(cfg):
    """Conservative event-pair count including allocations and transfers."""
    return 16 + 2 * cfg.horizon + cfg.iterations * (10 + 6 * cfg.horizon)


class StageRecorder:
    def __init__(self, device="cpu", *, capacity=0, events=True, nvtx=True,
                 selected_iteration=None, selected_step=None):
        self.device = torch.device(device)
        self.events = events and self.device.type == "cuda"
        self.nvtx = nvtx and self.device.type == "cuda"
        self.selected_iteration = selected_iteration
        self.selected_step = selected_step
        self.pairs = [(torch.cuda.Event(enable_timing=True),
                       torch.cuda.Event(enable_timing=True))
                      for _ in range(capacity)] if self.events else []
        self.rows = []
        self.counts = Counter()
        self.call_id = 0
        self.offset = 0

    def reset(self, call_id):
        self.rows.clear()
        self.counts.clear()
        self.call_id = call_id
        self.offset = 0

    def prepare(self):
        """Materialize lazily allocated CUDA events before any timed call."""
        if self.events:
            for start, end in self.pairs:
                start.record()
                end.record()
            torch.cuda.synchronize(self.device)

    @contextmanager
    def parent(self, kind, value):
        if self.nvtx:
            torch.cuda.nvtx.range_push(f"tdmpc2.{kind}.{value}")
        try:
            yield
        finally:
            if self.nvtx:
                torch.cuda.nvtx.range_pop()

    @contextmanager
    def range(self, stage_id, iteration=None, step=None):
        selected = ((self.selected_iteration is None or iteration == self.selected_iteration)
                    and (self.selected_step is None or step == self.selected_step))
        # Only matching contexts get the canonical NVTX leaf, so ncu can select
        # a later iteration without filtering solely on a repeated kernel name.
        nvtx_name = f"tdmpc2.stage.{stage_id}" if selected else f"tdmpc2.unselected.{stage_id}"
        if self.events:
            if self.offset >= len(self.pairs):
                raise RuntimeError("CUDA event pool too small; allocate outside timing")
            start, end = self.pairs[self.offset]
            start.record()
        else:
            start = end = None
        self.offset += 1
        if self.nvtx:
            torch.cuda.nvtx.range_push(nvtx_name)
        begin = time.perf_counter_ns()
        try:
            yield
        finally:
            host_ms = (time.perf_counter_ns() - begin) / 1e6
            if self.nvtx:
                torch.cuda.nvtx.range_pop()
            if self.events:
                end.record()
            self.rows.append({
                "call_id": self.call_id, "iteration": iteration, "step": step,
                "group_id": STAGE_GROUPS[stage_id], "stage_id": stage_id,
                "host_ms": host_ms, "cuda_ms": None, "is_leaf": True,
                "measurement_kind": "in_call_stage", "nvtx_name": nvtx_name,
                "_events": (start, end),
            })

    def finish(self):
        """Caller has completed/synchronized the call; no per-stage sync here."""
        result = []
        for row in self.rows:
            row = dict(row)
            start, end = row.pop("_events")
            if self.events:
                row["cuda_ms"] = start.elapsed_time(end)
            result.append(row)
        return result


@torch.no_grad()
def staged_estimate_value(agent, z, actions, task, recorder, iteration=0):
    from common import math
    cfg = agent.cfg
    with recorder.range("return_accumulate", iteration):
        G, discount = 0, 1
        termination = torch.zeros(cfg.num_samples, 1, dtype=torch.float32, device=z.device)
    for t in range(cfg.horizon):
        with recorder.parent("step", t):
            with recorder.range("rollout_reward", iteration, t):
                reward = agent.model.reward(z, actions[t], task)
                recorder.counts["rollout_reward"] += 1
            with recorder.range("reward_decode", iteration, t):
                reward = math.two_hot_inv(reward, cfg)
            with recorder.range("rollout_dynamics", iteration, t):
                z = agent.model.next(z, actions[t], task)
                recorder.counts["rollout_dynamics"] += 1
            with recorder.range("return_accumulate", iteration, t):
                G = G + discount * (1 - termination) * reward
                discount_update = agent.discount[torch.tensor(task)] if cfg.multitask else agent.discount
                discount = discount * discount_update
            if cfg.episodic:
                with recorder.range("rollout_termination", iteration, t):
                    termination = torch.clip(
                        termination + (agent.model.termination(z, task) > 0.5).float(), max=1.)
                    recorder.counts["rollout_termination"] += 1
    with recorder.range("terminal_policy", iteration):
        action, _ = agent.model.pi(z, task)
        recorder.counts["terminal_policy"] += 1
    with recorder.range("terminal_q", iteration):
        value = G + discount * (1 - termination) * agent.model.Q(z, action, task, return_type="avg")
        recorder.counts["terminal_q"] += 1
    return value


@torch.no_grad()
def staged_plan(agent, obs, recorder, t0=False, eval_mode=False, task=None):
    """Source-order copy of TDMPC2._plan, with exclusive instrumentation only."""
    from common import math
    cfg = agent.cfg
    if cfg.compile or not cfg.mpc:
        raise ValueError("Stage instrumentation requires compile=false and mpc=true")
    with recorder.range("encode"):
        z = agent.model.encode(obs, task)
        recorder.counts["encode"] += 1
    if cfg.num_pi_trajs > 0:
        with recorder.range("planner_init"):
            pi_actions = torch.empty(cfg.horizon, cfg.num_pi_trajs, cfg.action_dim, device=agent.device)
            _z = z.repeat(cfg.num_pi_trajs, 1)
        for t in range(cfg.horizon - 1):
            with recorder.parent("step", t):
                with recorder.range("prior_policy", step=t):
                    pi_actions[t], _ = agent.model.pi(_z, task)
                    recorder.counts["prior_policy"] += 1
                with recorder.range("prior_dynamics", step=t):
                    _z = agent.model.next(_z, pi_actions[t], task)
                    recorder.counts["prior_dynamics"] += 1
        with recorder.parent("step", cfg.horizon - 1):
            with recorder.range("prior_policy", step=cfg.horizon - 1):
                pi_actions[-1], _ = agent.model.pi(_z, task)
                recorder.counts["prior_policy"] += 1
    with recorder.range("planner_init"):
        z = z.repeat(cfg.num_samples, 1)
        mean = torch.zeros(cfg.horizon, cfg.action_dim, device=agent.device)
        std = torch.full((cfg.horizon, cfg.action_dim), cfg.max_std, dtype=torch.float, device=agent.device)
        if not t0:
            mean[:-1] = agent._prev_mean[1:]
        actions = torch.empty(cfg.horizon, cfg.num_samples, cfg.action_dim, device=agent.device)
        if cfg.num_pi_trajs > 0:
            actions[:, :cfg.num_pi_trajs] = pi_actions
    for iteration in range(cfg.iterations):
        with recorder.parent("iteration", iteration):
            with recorder.range("sample_actions", iteration):
                r = torch.randn(cfg.horizon, cfg.num_samples - cfg.num_pi_trajs,
                                cfg.action_dim, device=std.device)
                actions_sample = mean.unsqueeze(1) + std.unsqueeze(1) * r
                actions_sample = actions_sample.clamp(-1, 1)
                actions[:, cfg.num_pi_trajs:] = actions_sample
                if cfg.multitask:
                    actions = actions * agent.model._action_masks[task]
                recorder.counts["sample_actions"] += 1
            value = staged_estimate_value(agent, z, actions, task, recorder, iteration)
            with recorder.range("elite_select", iteration):
                value = value.nan_to_num(0)
                elite_idxs = torch.topk(value.squeeze(1), cfg.num_elites, dim=0).indices
                elite_value, elite_actions = value[elite_idxs], actions[:, elite_idxs]
                recorder.counts["elite_select"] += 1
            with recorder.range("distribution_update", iteration):
                max_value = elite_value.max(0).values
                score = torch.exp(cfg.temperature * (elite_value - max_value))
                score = score / score.sum(0)
                mean = (score.unsqueeze(0) * elite_actions).sum(dim=1) / (score.sum(0) + 1e-9)
                std = ((score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1)
                       / (score.sum(0) + 1e-9)).sqrt()
                std = std.clamp(cfg.min_std, cfg.max_std)
                if cfg.multitask:
                    mean = mean * agent.model._action_masks[task]
                    std = std * agent.model._action_masks[task]
                recorder.counts["distribution_update"] += 1
    with recorder.range("action_select"):
        rand_idx = math.gumbel_softmax_sample(score.squeeze(1))
        actions = torch.index_select(elite_actions, 1, rand_idx).squeeze(1)
        a, std = actions[0], std[0]
        if not eval_mode:
            a = a + std * torch.randn(cfg.action_dim, device=std.device)
        agent._prev_mean.copy_(mean)
        return a.clamp(-1, 1)


@torch.no_grad()
def staged_act(agent, obs, recorder, t0=False, eval_mode=False, task=None):
    with recorder.parent("call", recorder.call_id):
        with recorder.range("transfer_h2d"):
            obs = obs.to(agent.device, non_blocking=True).unsqueeze(0)
            if task is not None:
                task = torch.tensor([task], device=agent.device)
        action = staged_plan(agent, obs, recorder, t0=t0, eval_mode=eval_mode, task=task)
        with recorder.range("transfer_d2h"):
            return action.cpu()


def snapshot_state(agent):
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state().clone(),
        "cuda": torch.cuda.get_rng_state_all() if torch.device(agent.device).type == "cuda" else None,
        "prev_mean": agent._prev_mean.detach().clone(),
    }


def restore_state(agent, state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    with torch.no_grad():
        agent._prev_mean.copy_(state["prev_mean"])


@contextmanager
def capture_intermediates(model):
    """Validation-only wrappers; restore original methods even after failure."""
    records, originals = [], {}
    for name in ("encode", "pi", "next", "reward", "Q", "termination"):
        if not hasattr(model, name):
            continue
        original = getattr(model, name)
        originals[name] = (original, name in model.__dict__)
        def wrapped(*args, _name=name, _original=original, **kwargs):
            out = _original(*args, **kwargs)
            value = out[0] if isinstance(out, tuple) else out
            records.append((_name, value.detach().clone()))
            return out
        setattr(model, name, wrapped)
    try:
        yield records
    finally:
        for name, (original, had_attribute) in originals.items():
            if had_attribute:
                setattr(model, name, original)
            else:
                delattr(model, name)


def validate_equivalence(agent, obs, *, t0=False, eval_mode=True,
                         autocast=nullcontext, atol=1e-6, rtol=1e-5):
    """Compare original and staged work from identical full RNG/planner state."""
    state = snapshot_state(agent)
    recorder = StageRecorder(agent.device, events=False, nvtx=False)
    try:
        with autocast(), capture_intermediates(agent.model) as expected_values:
            expected_action = agent.act(obs, t0=t0, eval_mode=eval_mode)
        expected_state = snapshot_state(agent)
        restore_state(agent, state)
        with autocast(), capture_intermediates(agent.model) as actual_values:
            actual_action = staged_act(agent, obs, recorder, t0=t0, eval_mode=eval_mode)
        actual_state = snapshot_state(agent)
        checks = []
        for name, actual, expected in [
            ("action", actual_action, expected_action),
            ("prev_mean", actual_state["prev_mean"], expected_state["prev_mean"]),
        ]:
            equal = torch.allclose(actual, expected, atol=atol, rtol=rtol)
            checks.append({"name": name, "passed": bool(equal),
                           "max_abs_error": float((actual - expected).abs().max())})
        if len(actual_values) != len(expected_values):
            checks.append({"name": "intermediate_count", "passed": False})
        for index, ((aname, actual), (ename, expected)) in enumerate(zip(actual_values, expected_values)):
            equal = aname == ename and actual.shape == expected.shape
            equal = equal and torch.allclose(actual, expected, atol=atol, rtol=rtol)
            checks.append({"name": f"{index}:{ename}", "passed": bool(equal),
                           "max_abs_error": float((actual - expected).abs().max()) if actual.shape == expected.shape else None})
        checks.append({"name": "cpu_rng", "passed": torch.equal(actual_state["torch"], expected_state["torch"])})
        checks.append({"name": "python_rng", "passed": actual_state["python"] == expected_state["python"]})
        np_a, np_e = actual_state["numpy"], expected_state["numpy"]
        checks.append({"name": "numpy_rng", "passed": np_a[0] == np_e[0] and np.array_equal(np_a[1], np_e[1]) and np_a[2:] == np_e[2:]})
        if actual_state["cuda"] is not None:
            checks.append({"name": "cuda_rng", "passed": all(torch.equal(a, b) for a, b in zip(actual_state["cuda"], expected_state["cuda"]))})
        expected_counts = expected_module_calls(agent.cfg)
        checks.append({"name": "logical_call_counts", "passed": all(recorder.counts[k] == v for k, v in expected_counts.items())})
        return {"status": "complete" if all(c["passed"] for c in checks) else "failed",
                "t0": t0, "eval_mode": eval_mode, "atol": atol, "rtol": rtol,
                "checks": checks, "expected_counts": expected_counts,
                "observed_counts": dict(recorder.counts)}
    finally:
        restore_state(agent, state)


def _tolerances(ctx):
    precision = ctx.options.get("precision", "strict_fp32")
    return (1e-6, 1e-5) if precision in ("strict_fp32", "tf32") else (1e-3, 1e-2)


def run_validation(ctx):
    from .common import atomic_json
    from .runtime import clone_runtime
    results = []
    # Fresh agents retain source shape invariants; never mutate a live planner.
    other_horizon = 1 if ctx.agent.cfg.horizon != 1 else 3
    variants = [("configured", None), ("no_policy", {"num_pi_trajs": 0}),
                ("alternate_horizon", {"horizon": other_horizon}),
                ("horizon_one_no_policy", {"horizon": 1, "num_pi_trajs": 0})]
    atol, rtol = _tolerances(ctx)
    for name, overrides in variants:
        candidate = ctx if overrides is None else clone_runtime(ctx, overrides)
        for t0 in (True, False):
            for evaluation in (True, False):
                result = validate_equivalence(candidate.agent, candidate.observations[0],
                    t0=t0, eval_mode=evaluation, autocast=candidate.autocast, atol=atol, rtol=rtol)
                result["variant"] = name
                result["horizon"] = candidate.agent.cfg.horizon
                result["num_pi_trajs"] = candidate.agent.cfg.num_pi_trajs
                results.append(result)
                atomic_json(ctx.output_dir / "validation.json", {"status": "pending", "cases": results})
        if overrides is not None:
            del candidate
    status = "complete" if all(r["status"] == "complete" for r in results) else "failed"
    summary = {"status": status, "compile": False, "execution_mode": "eager", "cases": results}
    atomic_json(ctx.output_dir / "validation.json", summary)
    if status != "complete":
        raise RuntimeError("Staged planner equivalence failed; see validation.json")
    return summary


def run_stages(ctx):
    from .common import atomic_json, write_csv, stats
    atol, rtol = _tolerances(ctx)
    verification = validate_equivalence(ctx.agent, ctx.observations[0],
        t0=ctx.options.get("t0", False), eval_mode=ctx.options.get("eval_mode", True),
        autocast=ctx.autocast, atol=atol, rtol=rtol)
    atomic_json(ctx.output_dir / "stage_validation.json", verification)
    if verification["status"] != "complete":
        raise RuntimeError("Staged planner did not match original eager planner")
    recorder = StageRecorder(ctx.agent.device, capacity=stage_capacity(ctx.agent.cfg))
    recorder.prepare()
    state = snapshot_state(ctx.agent)
    count = int(ctx.options.get("measured_calls", 100))
    clean_ms = []
    for index in range(count):
        torch.cuda.synchronize(ctx.agent.device)
        start = time.perf_counter_ns()
        ctx.call(index)
        torch.cuda.synchronize(ctx.agent.device)
        clean_ms.append((time.perf_counter_ns() - start) / 1e6)
    restore_state(ctx.agent, state)
    rows, calls = [], []
    expected = expected_module_calls(ctx.agent.cfg)
    for index in range(count):
        recorder.reset(index)
        obs = ctx.observations[index % len(ctx.observations)]
        torch.cuda.synchronize(ctx.agent.device)
        start = time.perf_counter_ns()
        with ctx.autocast():
            action = staged_act(ctx.agent, obs, recorder, t0=ctx.options.get("t0", False),
                                eval_mode=ctx.options.get("eval_mode", True))
        torch.cuda.synchronize(ctx.agent.device)
        end = time.perf_counter_ns()
        wall_ms = (end - start) / 1e6
        valid = bool(torch.isfinite(action).all())
        call_rows = recorder.finish()
        if any(recorder.counts[k] != v for k, v in expected.items()):
            raise RuntimeError("Unexpected module counts in staged execution")
        for row in call_rows:
            row.update({"compile": False, "execution_mode": "eager",
                        "precision": ctx.options.get("precision", "strict_fp32"),
                        "config_id": ctx.metadata.get("config_id"),
                        "input_id": index % len(ctx.observations),
                        "t0": ctx.options.get("t0", False),
                        "eval_mode": ctx.options.get("eval_mode", True)})
        rows.extend(call_rows)
        cuda_sum = sum(r["cuda_ms"] for r in call_rows)
        calls.append({"call_id": index, "wall_ms": wall_ms, "leaf_cuda_ms": cuda_sum,
                      "input_id": index % len(ctx.observations), "valid": valid,
                      "monotonic_start_ns": start, "monotonic_end_ns": end,
                      "unaccounted_wall_ms": wall_ms - cuda_sum,
                      "clean_wall_ms": clean_ms[index],
                      "instrumentation_overhead_ms": wall_ms - clean_ms[index]})
        # Persist after each call so interrupted interactive sessions retain work.
        write_csv(ctx.output_dir / "stages.csv", rows)
        write_csv(ctx.output_dir / "stage_calls.csv", calls)
        if not valid:
            raise RuntimeError("Nonfinite action in stage capture; raw invalid call preserved")
    summary = {
        "status": "complete", "compile": False, "execution_mode": "eager",
        "measurement_kind": "in_call_stage", "main_groups": MAIN_GROUPS,
        "wall_ms": stats([r["wall_ms"] for r in calls]),
        "clean_reference_wall_ms": stats(clean_ms), "logical_calls_per_decision": expected,
        "inactive_stages": (["prior_policy", "prior_dynamics"] if not ctx.agent.cfg.num_pi_trajs else [])
            + (["rollout_termination"] if not ctx.agent.cfg.episodic else []),
        "q_instrumentation": "terminal_q includes full original Q and final return assembly; no Q split",
        "timing_caveat": "Event intervals include GPU idle/launch gaps; host and CUDA times are different clock domains. Leaves alone are additive.",
    }
    atomic_json(ctx.output_dir / "stages_summary.json", summary)
    return summary
