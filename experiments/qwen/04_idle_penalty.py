"""Experiment 04 (decisions D2 and D3): what does an idle GPU cost?

In a conversation the model does nothing while the user speaks. This measures
the time to first token after a pause of varying length, in four conditions:

  default          stock mlx-lm behaviour
  keep_warm        a tiny GPU job runs every 20 ms during the pause
  wired            the wired memory limit is set once for the whole process,
                   instead of being raised and lowered around each generation
  wired_keep_warm  both

The cache already holds the whole conversation and one token is left to read,
so the number is almost purely the cost of waking up.

Run from the project root:
    uv run python experiments/qwen/04_idle_penalty.py
"""

from common import SYSTEM_PROMPT, Log, Session, encode_chat, load_model, warm_up
from timing import median, pin_memory, power_state, wait

PAUSES = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]
REPEATS = 4


def measure(session, ids, pause, keep_warm):
    times = []
    for _ in range(REPEATS):
        wait(pause, keep_warm)
        times.append(session.feed_and_generate(ids[-1:], max_tokens=6)["ttft_ms"])
        session.sync(ids[:-1])  # rewind to the state before the last token
    return times


def main():
    model, tokenizer = load_model()
    log = Log("04_idle_penalty")
    log.write(part="power", **power_state())
    warm_up(model, tokenizer)

    ids = encode_chat(tokenizer, [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Which app am I looking at right now?"},
    ])
    session = Session(model, tokenizer)
    session.append(ids[:-1])

    # (name, wired limit pinned, GPU kept awake)
    conditions = [("default", False, False), ("keep_warm", False, True),
                  ("wired", True, False), ("wired_keep_warm", True, True)]
    for name, wired, keep_warm in conditions:
        if wired:
            pin_memory()
        print(f"\n=== {name} ===")
        print("pause_s  median_ms  min_ms  max_ms")
        for pause in PAUSES:
            times = measure(session, ids, pause, keep_warm)
            print(f"{pause:>7}  {median(times):>9}  {min(times):>6}  {max(times):>6}")
            log.write(part="idle", condition=name, pause_s=pause, ttft_ms=times,
                      median_ms=median(times))
    print(f"\nraw records: {log.path}")


if __name__ == "__main__":
    main()
