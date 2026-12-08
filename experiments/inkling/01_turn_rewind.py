"""Experiment inkling/01: what does a conversation turn cost on this Mac, today
and with checkpoints?

Model: mlx-community/Inkling-2-Mini-4bit (17.3 GB) with mlx-lm pull request
#2086. Every reply is prefilled with the answer channel
(<|message_model|><|content_text|>) at thinking effort 0, so it answers directly.

  A. Cache anatomy: live bytes of the full-attention KV, the sliding-window KV
     and the convolution state after N tokens.
  B. Cold prefill: time to first token for a prompt of N tokens, from an empty
     cache. This is what every cache miss costs.
  C. Turns on a conversation of H tokens, for each mode:
       stock       what mlx-lm can do today (no trim, so a divergent prompt is
                   prefilled from scratch)
       checkpoint  rewind.Checkpoint after every prefill and every reply
     and each kind of turn:
       append      a new user turn after the reply
       edit        the last user turn rewritten
       interrupt   the user cuts the reply after 8 tokens and speaks again
  D. Checkpoint price: bytes one checkpoint keeps alive, time to take one, and
     time to restore one.
  E. Exactness on the real model: after rewinding a conversation longer than the
     window, the logits must equal those of a cache that never left the prefix,
     fed in the same chunks. (C's reply comparison is weaker: its two modes
     prefill in different chunks, which already changes GPU rounding.)

The wired memory limit is pinned for the whole run (see qwen/04_idle_penalty.py).

Run from experiments/inkling, on AC power:
    uv run python 01_turn_rewind.py
"""

import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from results_log import ResultLog  # noqa: E402
from rewind import Checkpoint, Session, cache_bytes_by_part  # noqa: E402

MODEL_ID = "mlx-community/Inkling-2-Mini-4bit"
SYSTEM_PROMPT = (
    "You are Buddy, a voice assistant running locally on the user's Mac. Your replies "
    "are spoken aloud, so answer in one or two short sentences with no lists or markdown."
)
EFFORT = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
ANSWER = "<|message_model|><|content_text|>"
END = "<|end_message|>"
STOP = "<|content_model_end_sampling|>"

QA = [
    ("Which app is in front of me right now?", "Safari is in front, on the mlx-lm GitHub page."),
    ("Open the MLX documentation for me.", "Opening the MLX documentation in Safari."),
    ("What is a KV cache, in one sentence?",
     "It stores the keys and values of every token already read, so they are not recomputed."),
    ("Switch to the terminal.", "Switching to Terminal."),
    ("How long is a sliding attention window here?", "This model's sliding layers look back 1,024 tokens."),
    ("Remind me what I asked you first.", "You asked which app was in front of you."),
]
EDITED = "Actually, open the Python documentation instead."
INTERRUPT = "Stop, that's enough. Go to huggingface.co."
HISTORY_TOKENS = [1000, 2000, 4000, 8000]
COLD_TOKENS = [256, 512, 1024, 2048, 4096, 8192]
REPLY_TOKENS = 24
SPOKEN_BEFORE_INTERRUPT = 8


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def user_turn(text):
    return f"<|message_user|><|content_text|>{text}{END}"


def history(tokenizer, target_tokens):
    """System prompt and finished Q&A turns until about target_tokens."""
    text = f"<|message_system|><|content_text|>{SYSTEM_PROMPT}{END}{EFFORT}"
    i = 0
    while len(encode(tokenizer, text)) < target_tokens:
        q, a = QA[i % len(QA)]
        text += user_turn(f"{q} (turn {i})") + f"{ANSWER}{a}{END}{STOP}"
        i += 1
    return encode(tokenizer, text)


def pin_memory():
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])


def gb(n):
    return round(n / 1e9, 3)


def part_a_b(model, tokenizer, log):
    print("\n=== A + B. cache anatomy and cold prefill ===")
    print("tokens  ttft_ms  tok/s   full_kv_MB  sliding_kv_MB  conv_MB  peak_GB")
    filler = encode(tokenizer, (SYSTEM_PROMPT + " ") * 400)
    for n in COLD_TOKENS:
        s = Session(model, mode="stock")
        mx.reset_peak_memory()
        start = time.perf_counter()
        s.append(filler[:n])
        ms = (time.perf_counter() - start) * 1000
        parts = cache_bytes_by_part(s.cache)
        peak = mx.get_peak_memory()
        print(f"{n:>6}  {ms:>7.0f}  {n / ms * 1000:>5.0f}   {parts['full_kv'] / 1e6:>10.1f}  "
              f"{parts['sliding_kv'] / 1e6:>13.1f}  {parts['conv'] / 1e6:>7.2f}  {gb(peak):>7}")
        log.write(part="cold_prefill", tokens=n, ttft_ms=round(ms, 1),
                  prompt_tps=round(n / ms * 1000, 1), peak_memory_gb=gb(peak),
                  **{f"{k}_bytes": v for k, v in parts.items()})
        del s
        mx.clear_cache()


def one_turn(model, tokenizer, mode, base, kind):
    """Warm a session on base + one reply, then time the next turn of `kind`."""
    stop = encode(tokenizer, STOP)[0]
    s = Session(model, mode=mode)
    s.append(base)  # the conversation so far, already read in earlier turns
    first_user = encode(tokenizer, user_turn(QA[1][0]) + ANSWER)
    prompt1 = base + first_user
    r1 = s.generate(prompt1, max_tokens=REPLY_TOKENS, stop_ids={stop})
    reply = r1["out_ids"]
    closing = "" if reply[-1] == stop else END + STOP

    if kind == "append":
        target = s.ids + reply[-1:] + encode(tokenizer, closing + user_turn(QA[3][0]) + ANSWER)
    elif kind == "edit":
        target = base + encode(tokenizer, user_turn(EDITED) + ANSWER)
    elif kind == "interrupt":
        spoken = reply[:SPOKEN_BEFORE_INTERRUPT]
        target = prompt1 + spoken + encode(tokenizer, END + STOP + user_turn(INTERRUPT) + ANSWER)
    r2 = s.generate(target, max_tokens=REPLY_TOKENS, stop_ids={stop})
    r2["reply"] = tokenizer.decode(r2.pop("out_ids"))
    r2["checkpoints_held"] = len(s.checkpoints)
    r2["checkpoint_bytes"] = sum(c.nbytes() for c in s.checkpoints.values())
    return r2


def part_c(model, tokenizer, log):
    print("\n=== C. turns on a conversation of H tokens ===")
    print("history  kind       mode        prefill  cached  ttft_ms  reply")
    for h in HISTORY_TOKENS:
        base = history(tokenizer, h)
        replies = {}
        for kind in ("append", "edit", "interrupt"):
            for mode in ("stock", "checkpoint"):
                r = one_turn(model, tokenizer, mode, base, kind)
                replies[(kind, mode)] = r["reply"]
                print(f"{len(base):>7}  {kind:<9}  {mode:<10}  {r['prefill_tokens']:>7}  "
                      f"{r['cached_tokens']:>6}  {r['ttft_ms']:>7.0f}  {r['reply'][:48]!r}")
                log.write(part="turn", history_tokens=len(base), kind=kind, mode=mode, **r)
                mx.clear_cache()
            same = replies[(kind, "stock")] == replies[(kind, "checkpoint")]
            log.write(part="turn_agreement", history_tokens=len(base), kind=kind, same_reply=same)
            if not same:
                print(f"         {kind}: replies differ between modes")


def part_d(model, tokenizer, log):
    print("\n=== D. price of one checkpoint ===")
    print("tokens  held_MB  take_ms  restore_ms")
    filler = encode(tokenizer, (SYSTEM_PROMPT + " ") * 400)
    for n in [512, 1024, 2048, 4096]:
        s = Session(model, mode="stock")
        s.append(filler[:n])
        start = time.perf_counter()
        cp = Checkpoint(s.cache)
        take_ms = (time.perf_counter() - start) * 1000
        s.append(filler[n : n + 64])
        start = time.perf_counter()
        cp.restore(s.cache)
        restore_ms = (time.perf_counter() - start) * 1000
        print(f"{n:>6}  {cp.nbytes() / 1e6:>7.1f}  {take_ms:>7.2f}  {restore_ms:>10.2f}")
        log.write(part="checkpoint_price", tokens=n, held_bytes=cp.nbytes(),
                  take_ms=round(take_ms, 3), restore_ms=round(restore_ms, 3))
        del s, cp
        mx.clear_cache()


def part_e(model, tokenizer, log):
    print("\n=== E. exactness after a rewind on the real model ===")
    print("history  rewritten  decoded  max_abs_diff  same_argmax")
    stop = encode(tokenizer, STOP)[0]
    for h in [600, 1500, 3000]:
        base = history(tokenizer, h)
        branch_a = encode(tokenizer, user_turn(QA[1][0]) + ANSWER)
        branch_b = encode(tokenizer, user_turn(EDITED) + ANSWER)

        uninterrupted = Session(model, mode="stock")
        uninterrupted.append(base)
        want = uninterrupted.append(branch_b)

        s = Session(model, mode="checkpoint")
        s.append(base)
        s.generate(base + branch_a, max_tokens=16, stop_ids={stop})
        decoded = len(s.ids) - len(base) - len(branch_a)
        suffix, kept, _ = s.sync(base + branch_b)
        assert kept == len(base), (kept, len(base))
        got = s.append(suffix)

        diff = mx.abs(got - want).max().item()
        same = bool((mx.argmax(got, -1) == mx.argmax(want, -1)).item())
        print(f"{len(base):>7}  {len(branch_b):>9}  {decoded:>7}  {diff:>12.2e}  {same}")
        log.write(part="exactness", history_tokens=len(base), rewritten_tokens=len(branch_b),
                  decoded_before_rewind=decoded, max_abs_diff=diff, same_argmax=same)
        del uninterrupted, s
        mx.clear_cache()


def main():
    log = ResultLog("inkling_01_turn_rewind")
    pin_memory()
    start = time.perf_counter()
    model, tokenizer = load(MODEL_ID)
    load_s = round(time.perf_counter() - start, 1)
    info = mx.device_info()
    print(f"loaded {MODEL_ID} in {load_s} s, active {gb(mx.get_active_memory())} GB, "
          f"limit {gb(info['max_recommended_working_set_size'])} GB")
    log.write(part="load", model=MODEL_ID, load_s=load_s, active_gb=gb(mx.get_active_memory()),
              limit_gb=gb(info["max_recommended_working_set_size"]))

    probe = encode(tokenizer, ANSWER + END)
    assert len(probe) == 3, f"special tokens are not single ids: {probe}"
    Session(model).generate(encode(tokenizer, user_turn("Hi") + ANSWER), max_tokens=4)

    part_e(model, tokenizer, log)
    part_a_b(model, tokenizer, log)
    part_c(model, tokenizer, log)
    part_d(model, tokenizer, log)


if __name__ == "__main__":
    main()
