"""Experiment shared_gpu/01 (decision D5): can the three models share one GPU?

The cascade runs speech-to-text all the time, and the LLM and text-to-speech
while it replies. mlx-lm and moshi_mlx need different MLX versions, so each
model runs in its own process, as it would in the buddy. Every scenario starts
the workers it needs, waits until all have loaded, then lets them run together.

What to read in the table:
  - speech-to-text is paced like a microphone: a step must finish within 80 ms,
    and "lag" is how far behind real time it fell;
  - text-to-speech must produce a frame at least every 80 ms on average;
  - the LLM's decoding speed, and its first token after 5 s of doing nothing.

Run from the project root:
    uv run python experiments/shared_gpu/01_contention.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from results_log import ResultLog  # noqa: E402

PYTHON = {
    "root": ROOT / ".venv/bin/python",
    "moshi": ROOT / "experiments/moshi/.venv/bin/python",
}
# name -> (environment, script, extra arguments)
WORKERS = {
    "stt": ("moshi", "stt_worker.py", []),
    "tts": ("moshi", "tts_worker.py", []),
    "llm_decode": ("root", "qwen_worker.py", ["decode"]),
    "llm_wake": ("root", "qwen_worker.py", ["wake"]),
}
SECONDS = 20
SCENARIOS = [
    ["stt"],
    ["tts"],
    ["llm_decode"],
    ["llm_wake"],
    ["stt", "llm_decode"],
    ["stt", "tts"],
    ["stt", "llm_wake"],
    ["stt", "tts", "llm_decode"],
]


def read_until(proc, prefix):
    """Read the worker's stdout until a line starts with `prefix`; return the rest of it."""
    for line in proc.stdout:
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    raise RuntimeError(f"worker exited with code {proc.wait()} before printing {prefix}")


def run_scenario(names):
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}  # every model is already downloaded
    procs = {}
    for name in names:
        environment, script, extra = WORKERS[name]
        procs[name] = subprocess.Popen(
            [str(PYTHON[environment]), str(HERE / script), str(SECONDS), *extra],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
        )
    try:
        for proc in procs.values():
            read_until(proc, "READY")
        for proc in procs.values():
            proc.stdin.write("go\n")
            proc.stdin.flush()
        results = {name: json.loads(read_until(proc, "RESULT ")) for name, proc in procs.items()}
    finally:
        # Workers exit on their own after reporting; this only cleans up after a failure.
        for proc in procs.values():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    return results


def describe(name, r):
    if name == "stt":
        return (f"stt: step {r['step_mean_ms']} ms mean, {r['step_p95_ms']} ms p95, "
                f"{r['steps_over_80ms']}/{r['steps']} over 80 ms, worst lag {r['worst_lag_ms']} ms")
    if name == "tts":
        return (f"tts: frame every {r['frame_gap_mean_ms']} ms mean, {r['frame_gap_p95_ms']} ms p95 "
                f"({r['realtime_factor']}x real time), first frame {r['first_frame_median_ms']} ms")
    if name == "llm_decode":
        return f"llm: {r['gen_tps_mean']} tok/s mean, {r['gen_tps_min']} min"
    return f"llm: first token after 5 s idle {r['wake_ttft_ms']} ms"


def main():
    log = ResultLog("shared_gpu_01_contention")
    for names in SCENARIOS:
        label = " + ".join(names)
        print(f"\n=== {label} ===", flush=True)
        try:
            results = run_scenario(names)
        except RuntimeError as error:
            print(f"failed: {error}")
            log.write(part="scenario", workers=names, error=str(error))
            continue
        for name in names:
            print("  " + describe(name, results[name]))
        log.write(part="scenario", workers=names, seconds=SECONDS, **results)
    print(f"\nraw records: {log.path}")


if __name__ == "__main__":
    main()
