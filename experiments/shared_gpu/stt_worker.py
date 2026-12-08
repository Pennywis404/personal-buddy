"""Worker: Kyutai speech-to-text, paced like a live microphone.

Started by 01_contention.py with the experiments/moshi environment. It loads
the model, prints READY, waits for a line on stdin, transcribes for the given
number of seconds, then prints its timings as one RESULT line.
"""

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "moshi"))
from common import (  # noqa: E402
    SAMPLE_RATE, english_voice, join, load_lm, run_frames, say, silence, step_stats,
)

SENTENCE = "Can you open the MLX documentation website in Safari and then tell me which app I had in front of me?"


def main():
    seconds = float(sys.argv[1])
    lm = load_lm("kyutai/stt-1b-en_fr-candle")
    unit = join(say(SENTENCE, english_voice()), silence(1.0))
    repeats = int(seconds * SAMPLE_RATE / unit.shape[-1]) + 1
    pcm = join(*[unit] * repeats)[:, : int(seconds * SAMPLE_RATE)]

    print("READY", flush=True)
    sys.stdin.readline()
    result = run_frames(lm, pcm, text_temp=0, realtime=True)
    stats = step_stats(result["total_ms"])
    print("RESULT " + json.dumps({
        "steps": result["steps"],
        "step_mean_ms": stats["mean_ms"],
        "step_p95_ms": stats["p95_ms"],
        "step_max_ms": stats["max_ms"],
        "steps_over_80ms": stats["steps_over_80ms"],
        "model_mean_ms": round(statistics.mean(result["model_ms"]), 1),
        "encode_mean_ms": round(statistics.mean(result["encode_ms"]), 1),
        "worst_lag_ms": round(max(result["late_ms"]), 1),
        "lag_at_end_ms": round(result["late_ms"][-1], 1),
    }), flush=True)


if __name__ == "__main__":
    main()
