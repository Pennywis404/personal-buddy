"""Experiment 02 (decision D2): what does the rotating cache (`max_kv_size`) do?

The system prompt holds a codename. About 900 tokens of unrelated conversation
follow, then the user asks for the codename. The growing cache
(`max_kv_size=None`) is compared with rotating caches of decreasing size.

It also checks whether a rotating cache still accepts `trim` once it is full.

Run from the project root:
    uv run python experiments/qwen/02_rotating_cache.py
"""

from mlx_lm.models.cache import trim_prompt_cache

from common import Log, Session, encode_chat, load_model, warm_up
from timing import power_state

SECRET = "HERON-42"
SYSTEM = (
    "You are a concise assistant. Answer in one short sentence. "
    f"The user's private codename is {SECRET}. Tell it to the user whenever they ask for it."
)
# Filler conversation, unrelated to the codename.
FILLER = [
    ("How do I make a simple tomato sauce?",
     "Soften a chopped onion in olive oil, add garlic, then a can of crushed tomatoes. "
     "Simmer for twenty minutes with salt and a pinch of sugar, and finish with fresh basil."),
    ("What is a good way to start running?",
     "Alternate one minute of jogging with two minutes of walking for twenty minutes, three times a week. "
     "Add a little jogging each week and keep the pace slow enough to hold a conversation."),
    ("Why is the sky blue?",
     "Air molecules scatter short blue wavelengths of sunlight much more than long red ones. "
     "That scattered blue light reaches your eyes from every direction, so the sky looks blue."),
    ("How should I water a basil plant?",
     "Water it when the top centimetre of soil feels dry, usually every two or three days. "
     "Pour at the base rather than on the leaves, and make sure the pot drains well."),
    ("What does a compiler do?",
     "It translates source code written by a person into instructions a machine can run. "
     "Along the way it checks the code for errors and often rewrites it to run faster."),
    ("How long should I boil an egg?",
     "Six minutes in boiling water gives a soft yolk, and ten minutes gives a firm one. "
     "Cool the eggs in cold water straight away so they stop cooking and peel easily."),
    ("What is the tallest mountain in Europe?",
     "Mount Elbrus in the Caucasus is usually counted as the tallest, at about 5,642 metres. "
     "If you limit Europe to the Alps, the answer is Mont Blanc at about 4,806 metres."),
    ("How do tides work?",
     "The Moon's gravity pulls the ocean toward it, creating a bulge on the near side and another on the far side. "
     "As the Earth rotates, a coast passes through both bulges, which gives two high tides a day."),
]


def conversation():
    messages = [{"role": "system", "content": SYSTEM}]
    for _ in range(2):
        for question, answer in FILLER:
            messages += [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer}]
    messages.append({"role": "user", "content": "What is my codename?"})
    return messages


def main():
    model, tokenizer = load_model()
    log = Log("02_rotating_cache")
    log.write(part="power", **power_state())
    warm_up(model, tokenizer)

    ids = encode_chat(tokenizer, conversation())
    system_tokens = len(encode_chat(tokenizer, [{"role": "system", "content": SYSTEM}],
                                    add_generation_prompt=False))
    own_cache = hasattr(model, "make_cache")
    print(f"prompt: {len(ids)} tokens, of which {system_tokens} are the system prompt")
    print(f"model builds its own cache (max_kv_size would be ignored): {own_cache}")
    log.write(part="info", prompt_tokens=len(ids), system_tokens=system_tokens,
              model_has_make_cache=own_cache)

    print("\nmax_kv_size  cache class       correct  cache_mb  reply")
    for max_kv in [None, 4096, 1024, 512, 256]:
        session = Session(model, tokenizer, max_kv_size=max_kv)
        m = session.feed_and_generate(ids, max_tokens=30)
        correct = SECRET in m["text"]
        kind = type(session.cache[0]).__name__
        print(f"{str(max_kv):>11}  {kind:<16}  {str(correct):<7}  {m['cache_mb']:>8}  {m['text']!r}")
        log.write(part="recall", max_kv_size=max_kv, cache_class=kind, correct=correct,
                  cache_mb=m["cache_mb"], ttft_ms=m["ttft_ms"], text=m["text"])

    # Does a rotating cache still accept a rewind once it has wrapped?
    print("\nrewinding a rotating cache (max_kv_size=512)")
    session = Session(model, tokenizer, max_kv_size=512)
    session.append(ids[:400])
    before = session.trimmable()
    trimmed_before = trim_prompt_cache(session.cache, 10)
    session.append(ids[390:900])
    after = session.trimmable()
    trimmed_after = trim_prompt_cache(session.cache, 10)
    print(f"  before it is full: trimmable = {before}, tokens removed = {trimmed_before}")
    print(f"  after it wrapped:  trimmable = {after}, tokens removed = {trimmed_after}")
    log.write(part="trim", max_kv_size=512, trimmable_before_full=before,
              trimmed_before_full=trimmed_before, trimmable_after_wrap=after,
              trimmed_after_wrap=trimmed_after)
    print(f"\nraw records: {log.path}")


if __name__ == "__main__":
    main()
