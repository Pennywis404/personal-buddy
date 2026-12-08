"""Worker: the interaction LLM (Qwen), in one of two modes.

  decode  generate long replies back to back for the given number of seconds
  wake    three times: do nothing for 5 s, then time the first token

Started by 01_contention.py with the project root environment. Same READY /
go / RESULT protocol as the other workers. The wired memory limit is pinned,
and the prompt is already in the cache, so `wake` measures only the wake-up.
"""

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen"))
from common import Session, encode_chat, load_model, warm_up  # noqa: E402
from timing import pin_memory  # noqa: E402

MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain in detail, in several paragraphs, how a key-value "
                                "cache speeds up text generation in a transformer."},
]


def main():
    seconds, mode = float(sys.argv[1]), sys.argv[2]
    model, tokenizer = load_model()
    pin_memory()
    warm_up(model, tokenizer)
    ids = encode_chat(tokenizer, MESSAGES)
    session = Session(model, tokenizer)
    session.append(ids[:-1])

    print("READY", flush=True)
    sys.stdin.readline()
    if mode == "wake":
        ttft = []
        for _ in range(3):
            time.sleep(5)
            ttft.append(session.feed_and_generate(ids[-1:], max_tokens=6)["ttft_ms"])
            session.sync(ids[:-1])
        result = {"wake_ttft_ms": ttft, "wake_ttft_median_ms": statistics.median(ttft)}
    else:
        speeds, ttft = [], []
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            m = session.feed_and_generate(ids[-1:], max_tokens=150)
            speeds.append(m["gen_tps"])
            ttft.append(m["ttft_ms"])
            session.sync(ids[:-1])
        result = {
            "replies": len(speeds),
            "gen_tps_mean": round(statistics.mean(speeds), 1),
            "gen_tps_min": min(speeds),
            "ttft_median_ms": statistics.median(ttft),
        }
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
