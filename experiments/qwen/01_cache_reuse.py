"""Experiment 01 (decision D2): what does keeping the KV cache between turns buy?

Part 1 runs the same six-turn conversation twice:
  - "fresh": a new cache every turn, so the whole prompt is prefilled again;
  - "reuse": one cache for the session, so only the new tokens are prefilled.
It also checks that the chat template keeps earlier turns byte-identical
(dropped_tokens stays 0), which is what makes reuse possible.

Part 2 moves the screen description around and shows how much of the cache
each placement keeps.

Run from the project root:
    uv run python experiments/qwen/01_cache_reuse.py
"""

import statistics

import mlx.core as mx

from common import (
    SYSTEM_PROMPT,
    Log,
    Session,
    encode_chat,
    kv_bytes_per_token,
    load_model,
    warm_up,
)
from timing import power_state

REPEATS = 3
USER_TURNS = [
    "Hey, what can you do for me?",
    "What's a good way to stay focused when I'm coding?",
    "Open Safari for me.",
    "Can you remind me what I asked you first?",
    "Go to github.com.",
    "Thanks. What did you just open?",
]

SCREENS = [
    "App: Cursor\nWindow: 01_cache_reuse.py - personal-buddy\nOpen apps: Cursor, Safari, Terminal",
    "App: Safari\nWindow: ml-explore/mlx-lm: Run LLMs with MLX\nOpen apps: Cursor, Safari, Terminal",
    "App: Terminal\nWindow: uv run python experiments/qwen/01_cache_reuse.py\nOpen apps: Cursor, Safari, Terminal",
    "App: Safari\nWindow: kyutai-labs/moshi - GitHub\nOpen apps: Cursor, Safari, Terminal, Notes",
    "App: Notes\nWindow: Buddy decisions\nOpen apps: Cursor, Safari, Terminal, Notes",
]
SCREEN_TURNS = [
    "What am I looking at?",
    "Which project is this page about?",
    "Is my script still running?",
    "Switch to my notes.",
    "What was the first app I had in front?",
]


def with_screen(screen, utterance):
    return f"[screen]\n{screen}\n[/screen]\n{utterance}"


def run_reuse(model, tokenizer):
    """One kept cache for the whole conversation."""
    session = Session(model, tokenizer)
    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    prompts, rows = [], []
    for user in USER_TURNS:
        ids = encode_chat(tokenizer, history + [{"role": "user", "content": user}])
        m = session.generate(ids, max_tokens=48)
        prompts.append(ids)
        rows.append(m)
        history += [
            {"role": "user", "content": user},
            {"role": "assistant", "content": m["text"]},
        ]
    return prompts, rows


def run_fresh(model, tokenizer, prompts):
    """The same prompts, each one read from scratch into a new cache."""
    return [Session(model, tokenizer).generate(ids, max_tokens=48) for ids in prompts]


def run_screen(model, tokenizer, strategy):
    """Five turns where the screen changes every turn."""
    session = Session(model, tokenizer)
    past, rows = [], []
    for screen, utterance in zip(SCREENS, SCREEN_TURNS):
        system = SYSTEM_PROMPT
        current = utterance
        if strategy == "system":
            system = f"{SYSTEM_PROMPT}\n\n[screen]\n{screen}\n[/screen]"
        else:
            current = with_screen(screen, utterance)
        messages = [{"role": "system", "content": system}] + past
        messages.append({"role": "user", "content": current})
        m = session.generate(encode_chat(tokenizer, messages), max_tokens=32)
        rows.append(m)
        # "end_frozen" stores the user turn exactly as it was sent. The other
        # two store the bare utterance, which rewrites a turn already cached.
        stored = current if strategy == "end_frozen" else utterance
        past += [
            {"role": "user", "content": stored},
            {"role": "assistant", "content": m["text"]},
        ]
    return rows


def median_ttft(runs, turn):
    return round(statistics.median(r[turn]["ttft_ms"] for r in runs), 1)


def main():
    model, tokenizer = load_model()
    log = Log("01_cache_reuse")
    log.write(part="power", **power_state())
    per_token = kv_bytes_per_token(model)
    print(f"KV cache: {per_token / 1024:.0f} KB per token (fp16 keys and values, all layers)")
    warm_up(model, tokenizer)

    reuse_runs, fresh_runs = [], []
    for rep in range(REPEATS):
        mx.reset_peak_memory()
        prompts, reuse = run_reuse(model, tokenizer)
        mx.reset_peak_memory()
        fresh = run_fresh(model, tokenizer, prompts)
        reuse_runs.append(reuse)
        fresh_runs.append(fresh)
        for mode, rows in (("reuse", reuse), ("fresh", fresh)):
            for turn, m in enumerate(rows, start=1):
                log.write(part="conversation", mode=mode, repeat=rep, turn=turn, **m)

    print("\nPart 1: fresh cache every turn vs one kept cache (median of 3 runs)")
    print("turn  prompt  cached  prefilled  dropped  ttft_fresh  ttft_reuse  same_reply")
    for t in range(len(USER_TURNS)):
        r, f = reuse_runs[0][t], fresh_runs[0][t]
        print(
            f"{t + 1:>4}  {r['prompt_tokens']:>6}  {r['cached_tokens']:>6}  "
            f"{r['prefill_tokens']:>9}  {r['dropped_tokens']:>7}  "
            f"{median_ttft(fresh_runs, t):>8} ms  {median_ttft(reuse_runs, t):>8} ms  "
            f"{r['text'] == f['text']}"
        )
    last = reuse_runs[0][-1]
    print(
        f"cache offset equals tracked ids on every turn: "
        f"{all(m['offset_matches_ids'] for m in reuse_runs[0])}"
    )
    print(
        f"after the last turn: {last['offset_after']} tokens in cache, "
        f"{last['offset_after'] * per_token / 1e6:.0f} MB estimated, "
        f"{last['cache_mb']:.0f} MB allocated, peak memory {last['peak_memory_gb']} GB"
    )
    print(
        f"decode speed (reuse, last turn): {last['gen_tps']} tok/s; "
        f"prefill speed (fresh, last turn): {fresh_runs[0][-1]['prompt_tps']} tok/s"
    )

    print("\nPart 2: where the screen description sits (median of 3 runs)")
    print("strategy       turn  prompt  cached  prefilled  dropped   ttft")
    for strategy in ("end_frozen", "end_stripped", "system"):
        runs = []
        for rep in range(REPEATS):
            rows = run_screen(model, tokenizer, strategy)
            runs.append(rows)
            for turn, m in enumerate(rows, start=1):
                log.write(part="screen", mode=strategy, repeat=rep, turn=turn, **m)
        for t in range(len(SCREEN_TURNS)):
            m = runs[0][t]
            print(
                f"{strategy:<13}  {t + 1:>4}  {m['prompt_tokens']:>6}  {m['cached_tokens']:>6}  "
                f"{m['prefill_tokens']:>9}  {m['dropped_tokens']:>7}  {median_ttft(runs, t):>5} ms"
            )
    print(f"\nraw records: {log.path}")


if __name__ == "__main__":
    main()
