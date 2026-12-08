"""Timing helpers shared by experiments 03 and 04."""

import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from results_log import power_state  # noqa: E402,F401  (re-exported)


def pin_memory():
    """Keep the model's memory wired for the life of the process.

    By default mlx-lm raises the wired limit for each generation and lowers it
    again afterwards, which makes the first call after a pause slow
    (see 04_idle_penalty.py).
    """
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])


def wait(seconds, keep_warm=False):
    """Sleep, optionally running a tiny GPU job every 20 ms so the GPU stays awake."""
    if not keep_warm:
        time.sleep(seconds)
        return
    x = mx.random.uniform(shape=(256, 256))
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        mx.eval(x @ x)
        time.sleep(0.02)


def timed(fn):
    """Run fn and return (milliseconds, result)."""
    start = time.perf_counter()
    result = fn()
    return (time.perf_counter() - start) * 1000, result


def median(values):
    return round(statistics.median(values), 1)
