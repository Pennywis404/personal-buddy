"""Worker: Kyutai text-to-speech (8-bit), synthesizing replies back to back.

Started by 01_contention.py with the experiments/moshi environment. Same
READY / go / RESULT protocol as the other workers.
"""

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "moshi"))
from common import FRAME_MS  # noqa: E402
from tts_helpers import REPLIES, load_tts, synthesize  # noqa: E402


def main():
    seconds = float(sys.argv[1])
    text, voice = REPLIES["english"]
    tts = load_tts(8)
    synthesize(tts, text, voice)  # the first synthesis includes one-off setup

    print("READY", flush=True)
    sys.stdin.readline()
    gaps, first_frames = [], []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        timings, _, run_gaps = synthesize(tts, text, voice)
        gaps += run_gaps
        first_frames.append(timings["first_frame_ms"])
    print("RESULT " + json.dumps({
        "replies": len(first_frames),
        "frames": len(gaps),
        "frame_gap_mean_ms": round(statistics.mean(gaps), 1),
        "frame_gap_p95_ms": round(sorted(gaps)[int(0.95 * (len(gaps) - 1))], 1),
        "frame_gaps_over_80ms": sum(g > FRAME_MS for g in gaps),
        "first_frame_median_ms": round(statistics.median(first_frames)),
        "realtime_factor": round(FRAME_MS / statistics.mean(gaps), 2),
    }), flush=True)


if __name__ == "__main__":
    main()
