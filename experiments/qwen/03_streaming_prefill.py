"""Experiment 03 (decisions D2 and D3): filling the cache while the user speaks.

  A. Cost of one prefill call as a function of how many tokens it carries.
  B. Time to first token at the end of a 20-word utterance that arrives at
     2.5 words per second, depending on when the words are fed to the cache:
       at_end       wait for the end of the utterance with an idle GPU, then feed it all
       at_end_warm  same, but the GPU is kept awake during the utterance
       per_word     each word is fed when it arrives, in one call
       per_token    each word is fed when it arrives, one token per call
  C. Interruption: the user cuts the reply short. The tokens that were never
     spoken are removed from the cache and the conversation goes on.
  D. Does rebuilding the prompt from reply text lose cached tokens, compared
     with appending token ids to what the cache already holds?

The wired memory limit is pinned for the whole run (see 04_idle_penalty.py).

Run from the project root:
    uv run python experiments/qwen/03_streaming_prefill.py
"""

import time

from common import SYSTEM_PROMPT, Log, Session, encode_chat, load_model, warm_up
from timing import median, pin_memory, power_state, timed, wait

HISTORY = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": "Hey, what can you do for me?"},
    {"role": "assistant", "content": "I can answer questions and open apps or websites for you."},
]
SCREEN = "App: Safari\nWindow: ml-explore/mlx-lm: Run LLMs with MLX\nOpen apps: Cursor, Safari, Terminal"
UTTERANCE = ("Can you open the MLX documentation website in Safari and then "
             "tell me which app I had in front of me")
WORD_INTERVAL_S = 0.4  # 2.5 words per second

# Qwen's ChatML turn format, written by hand so tokens can be appended to the
# cache without re-rendering the whole conversation.
USER_HEAD = "\n<|im_start|>user\n"
CLOSING = "<|im_end|>\n<|im_start|>assistant\n"

ACTION_TURNS = [
    "Open the MLX documentation website for me.",
    "Now open github.com.",
    "Switch to the terminal.",
    "Open Safari.",
    "Go to huggingface.co.",
    "Open my notes app.",
    "Open the Python website.",
    "Switch back to Cursor.",
]


def feed(session, target, one_by_one=False):
    """Bring the cache to `target`, rewinding first if needed. Returns tokens rewound."""
    suffix, _, dropped = session.sync(target)
    if one_by_one:
        for token in suffix:
            session.append([token])
    elif suffix:
        session.append(suffix)
    return dropped


def next_turn(tokenizer, user, reply_was_closed=True):
    """Token ids of a new user turn, to append after a reply already in the cache."""
    text = ("" if reply_was_closed else "<|im_end|>") + USER_HEAD + user + CLOSING
    return tokenizer.encode(text, add_special_tokens=False)


def part_a_call_cost(session, tokenizer, base, log):
    print("\n=== A. cost of one prefill call ===")
    filler = tokenizer.encode((SYSTEM_PROMPT + "\n") * 12, add_special_tokens=False)
    print("tokens  median_ms  ms_per_token")
    for n in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]:
        times = []
        for _ in range(5):
            ms, _ = timed(lambda: session.append(filler[:n]))
            times.append(round(ms, 1))
            session.sync(base)
        print(f"{n:>6}  {median(times):>9}  {median(times) / n:>12.2f}")
        log.write(part="A", tokens=n, one_by_one=False, call_ms=times, median_ms=median(times))

    for n in [8, 16, 32]:
        times = []
        for _ in range(5):
            ms, _ = timed(lambda: [session.append([t]) for t in filler[:n]])
            times.append(round(ms, 1))
            session.sync(base)
        print(f"{n:>6}  {median(times):>9}  {median(times) / n:>12.2f}   (one token per call)")
        log.write(part="A", tokens=n, one_by_one=True, call_ms=times, median_ms=median(times))


def part_b_streaming(session, tokenizer, base, user_ids, log):
    print("\n=== B. an utterance arriving word by word ===")
    words = UTTERANCE.split()
    head = USER_HEAD + f"[screen]\n{SCREEN}\n[/screen]\n"
    encode = lambda text: base + tokenizer.encode(text, add_special_tokens=False)
    final = base + user_ids
    print(f"user turn: {len(user_ids)} tokens ({len(words)} words, "
          f"{len(words) * WORD_INTERVAL_S:.0f} s of speech)")

    replies = {}
    print("method        median_ttft_ms  ttft_ms                 worst_call_ms  rewinds")
    for method in ["at_end", "at_end_warm", "per_word", "per_token"]:
        streaming = method.startswith("per_")
        one_by_one = method == "per_token"
        ttfts, worst_call, rewinds = [], 0.0, 0
        for _ in range(3):
            if streaming:
                # The screen is known as soon as the user starts speaking.
                feed(session, encode(head), one_by_one)
                for i in range(len(words)):
                    target = encode(head + " ".join(words[: i + 1]))
                    ms, dropped = timed(lambda: feed(session, target, one_by_one))
                    rewinds, worst_call = rewinds + dropped, max(worst_call, ms)
                    time.sleep(max(0.0, WORD_INTERVAL_S - ms / 1000))
            else:
                wait(len(words) * WORD_INTERVAL_S, keep_warm=(method == "at_end_warm"))

            # End of turn. The streaming methods only have the closing tokens
            # left: all but the last are fed here, the last one starts decoding.
            closing_ms = 0.0
            if streaming:
                closing_ms, _ = timed(lambda: feed(session, final[:-1], one_by_one))
            m = session.generate(final, max_tokens=40)
            ttfts.append(round(closing_ms + m["ttft_ms"], 1))
            replies[method] = m["text"]
            session.sync(base)

        print(f"{method:<12}  {median(ttfts):>14}  {str(ttfts):<22}  {worst_call:>13.1f}  {rewinds:>7}")
        log.write(part="B", method=method, ttft_ms=ttfts, median_ms=median(ttfts),
                  worst_call_ms=round(worst_call, 1), rewinds=rewinds, text=replies[method])

    same = len(set(replies.values())) == 1
    print(f"same reply with all four methods: {same}")
    print(f"reply: {replies['at_end']!r}")
    log.write(part="B", same_reply=same)


def part_c_interruption(session, tokenizer, base, user_ids, log):
    print("\n=== C. interruption ===")
    m = session.generate(base + user_ids, max_tokens=60)
    reply_ids = m["out_ids"]
    print(f"full reply ({len(reply_ids)} tokens): {m['text']!r}")

    # The user cuts in after 6 spoken words: find how many reply tokens to keep.
    spoken_words, keep = 6, len(reply_ids)
    for k in range(1, len(reply_ids) + 1):
        if len(tokenizer.decode(reply_ids[:k]).split()) > spoken_words:
            keep = k - 1
            break
    spoken = tokenizer.decode(reply_ids[:keep])
    kept = base + user_ids + reply_ids[:keep]
    trim_ms, (_, _, dropped) = timed(lambda: session.sync(kept))
    print(f"spoken: {spoken!r}")
    print(f"removed {dropped} tokens in {trim_ms:.2f} ms; cache offset {session.offset()} "
          f"(expected {len(kept)})")

    follow_up = next_turn(tokenizer, "Sorry, I cut you off. What were you saying?",
                          reply_was_closed=False)
    m2 = session.feed_and_generate(follow_up, max_tokens=60)
    print(f"next turn: {len(follow_up)} tokens fed, first token in {m2['ttft_ms']} ms")
    print(f"reply: {m2['text']!r}")
    log.write(part="C", reply_tokens=len(reply_ids), kept_tokens=keep, removed_tokens=dropped,
              trim_ms=round(trim_ms, 2), offset_ok=m2["offset_matches_ids"], spoken=spoken,
              full_reply=m["text"], next_prefill_tokens=len(follow_up),
              next_ttft_ms=m2["ttft_ms"], next_reply=m2["text"])


def part_d_rerender_vs_append(model, tokenizer, log):
    print("\n=== D. rebuilding the prompt from text vs appending token ids ===")
    system = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Rebuild: every turn re-renders the whole conversation from stored text.
    session, history, lost = Session(model, tokenizer), list(system), []
    for user in ACTION_TURNS:
        m = session.generate(encode_chat(tokenizer, history + [{"role": "user", "content": user}]),
                             max_tokens=48)
        lost.append(m["dropped_tokens"])
        history += [{"role": "user", "content": user}, {"role": "assistant", "content": m["text"]}]
    print(f"rebuild from text: tokens lost per turn {lost}")

    # Append: after the first turn, only new token ids are added to the cache.
    session, closed = Session(model, tokenizer), True
    for i, user in enumerate(ACTION_TURNS):
        ids = (encode_chat(tokenizer, system + [{"role": "user", "content": user}]) if i == 0
               else next_turn(tokenizer, user, closed))
        m = session.feed_and_generate(ids, max_tokens=48)
        closed = m["finish_reason"] == "stop"
    print("append token ids:  nothing is ever rewound, so 0 tokens lost by construction")
    log.write(part="D", rebuild_lost_per_turn=lost, turns=len(ACTION_TURNS))


def main():
    model, tokenizer = load_model()
    pin_memory()
    log = Log("03_streaming_prefill")
    log.write(part="power", **power_state())
    warm_up(model, tokenizer)

    # The new user turn in hand-written ChatML, checked against the chat
    # template. Everything before it is the stable prefix.
    content = f"[screen]\n{SCREEN}\n[/screen]\n{UTTERANCE}"
    user_ids = tokenizer.encode(USER_HEAD + content + CLOSING, add_special_tokens=False)
    full = encode_chat(tokenizer, HISTORY + [{"role": "user", "content": content}])
    assert full[-len(user_ids):] == user_ids, "hand-written turn format differs from the chat template"
    base = full[: -len(user_ids)]

    session = Session(model, tokenizer)
    session.append(base)
    print(f"stable prefix in cache: {len(base)} tokens")

    part_a_call_cost(session, tokenizer, base, log)
    part_b_streaming(session, tokenizer, base, user_ids, log)
    part_c_interruption(session, tokenizer, base, user_ids, log)
    part_d_rerender_vs_append(model, tokenizer, log)
    print(f"\nraw records: {log.path}")


if __name__ == "__main__":
    main()
