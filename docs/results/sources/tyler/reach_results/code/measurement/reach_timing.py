"""Nested wall timings; an optional clock can synchronize CUDA boundaries."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from functools import wraps
import time

import numpy as np


class StageTimings:
    def __init__(self, clock=None):
        self.clock = clock or time.perf_counter
        self.samples = defaultdict(list)
        self.stack = []

    @contextmanager
    def measure(self, name):
        frame = {"start": self.clock(), "children": 0.0}
        self.stack.append(frame)
        try:
            yield
        finally:
            elapsed = self.clock() - frame["start"]
            self.stack.pop()
            self.samples[name].append((elapsed, max(0.0, elapsed - frame["children"])))
            if self.stack:
                self.stack[-1]["children"] += elapsed

    def report(self):
        stages = {}
        for name, samples in self.samples.items():
            inclusive, own = np.asarray(samples, dtype=np.float64).T
            stages[name] = {
                "calls": len(samples),
                "total_seconds": float(inclusive.sum()),
                "self_seconds": float(own.sum()),
                "mean_seconds": float(inclusive.mean()),
                "p50_seconds": float(np.percentile(inclusive, 50)),
                "p95_seconds": float(np.percentile(inclusive, 95)),
            }
        return stages


def measure_stage(timings, name):
    return timings.measure(name) if timings is not None else nullcontext()


@contextmanager
def profile_model_calls(model, timings):
    """Time actual calls inside rollout, restoring instance methods afterward.

    Used by the single-threaded runner. CUDA callers supply a synchronized clock.
    This does not replace rollout
    or run a second standalone benchmark; the normal computation runs once.
    """
    if timings is None:
        yield
        return
    methods = (
        ("encode_obs", "encode_observation"),
        ("encode_proprio", "encode_proprioception"),
        ("encode_act", "encode_actions"),
        ("predict", "predict_window"),
    )
    saved = []

    def wrap(method, label):
        @wraps(method)
        def measured(*args, **kwargs):
            with timings.measure(label):
                return method(*args, **kwargs)
        return measured

    try:
        for name, label in methods:
            method = getattr(model, name, None)
            if method is None:
                continue
            saved.append((name, name in model.__dict__, model.__dict__.get(name)))
            setattr(model, name, wrap(method, label))
        yield
    finally:
        for name, had_instance_value, original in reversed(saved):
            if had_instance_value:
                setattr(model, name, original)
            else:
                delattr(model, name)
