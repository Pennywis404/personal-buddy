"""Experiment inkling/00: does a restored checkpoint give the same logits as a
cold prefill?

Runs on the tiny looped model from the pull request's tests (8 layers, the
middle 3 looped three times, 14 layer visits, an 8-token sliding window), so the
window wraps within a few dozen tokens and nothing has to be downloaded.

For each case, the cache reads a shared prefix, takes a checkpoint, reads one
continuation and decodes a few tokens (the in-place write path), then goes back
to the checkpoint and reads a different continuation. The logits are compared
with one cold forward pass over prefix + second continuation.

  no_rewind         control: prefix + second continuation fed in the same
                    chunks, never touching the first one
  restore           the Checkpoint in rewind.py
  restore_again     the same checkpoint used a second time
  trim_kv_only      negative control: move every offset back, keep the
                    convolution state of the abandoned branch (what a naive
                    trim of this model would do)

Runs on the CPU by default. On the GPU the pull request's Metal kernels round
differently between one-pass and chunked prefill, and in this random-weight
model that flips near-tied expert choices, so even no_rewind misses the cold
logits there. Pass --gpu to check that restore still equals no_rewind exactly.

Run from experiments/inkling:
    uv run python 00_rewind_correctness.py [--gpu]
"""

import sys
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "mlx-lm-pr" / "tests" / "models"))
sys.path.insert(0, str(HERE.parent))

from mlx_lm.models.cache import RotatingKVCache, can_trim_prompt_cache  # noqa: E402
from results_log import ResultLog  # noqa: E402
from rewind import Checkpoint  # noqa: E402
from test_inkling2 import LOOP_CONFIG, UNPADDED_VOCAB, create_model  # noqa: E402

WINDOW = LOOP_CONFIG["text_config"]["sliding_window_size"]
METHODS = ("no_rewind", "restore", "restore_again", "trim_kv_only")
# (prefix, continuation, decode steps, prefill chunk)
CASES = [(3, 4, 0, 1), (5, 2, 3, 2), (12, 5, 0, 3), (20, 6, 4, 4), (31, 9, 6, 16), (60, 12, 8, 7)]
TOLERANCE = 1e-4


def feed(model, cache, tokens, step):
    out = []
    for i in range(0, len(tokens), step):
        out.append(model(mx.array(tokens[i : i + step])[None], cache=cache))
    return mx.concatenate(out, axis=1)


def decode(model, cache, token, n):
    for _ in range(n):
        token = int(mx.argmax(model(mx.array([[token]]), cache=cache)[0, -1]).item())


def trim_kv_only(cache, n):
    for visit in cache:
        kv = visit[0]
        kv.offset -= n
        if isinstance(kv, RotatingKVCache):
            kv._idx -= n


def warm_logits(model, prefix, branch_a, branch_b, decode_steps, step, method):
    cache = model.make_cache()
    feed(model, cache, prefix, step)
    if method == "no_rewind":
        return feed(model, cache, branch_b, step)
    checkpoint = Checkpoint(cache)
    feed(model, cache, branch_a, step)
    decode(model, cache, branch_a[-1], decode_steps)
    if method == "trim_kv_only":
        trim_kv_only(cache, len(branch_a) + decode_steps)
    else:
        checkpoint.restore(cache)
        if method == "restore_again":
            feed(model, cache, branch_a, step)
            checkpoint.restore(cache)
    return feed(model, cache, branch_b, step)


def compare(a, b):
    return (round(mx.abs(a - b).max().item(), 7),
            round(mx.mean(mx.argmax(a, -1) == mx.argmax(b, -1)).item(), 3))


def main():
    device = "gpu" if "--gpu" in sys.argv else "cpu"
    mx.set_default_device(mx.gpu if device == "gpu" else mx.cpu)
    log = ResultLog(f"inkling_00_rewind_correctness_{device}")
    model = create_model(config=LOOP_CONFIG)

    cache = model.make_cache()
    kinds = sorted({f"{type(v[0]).__name__} + {type(v[1]).__name__}" for v in cache})
    blocking = sorted({type(c).__name__ for v in cache for c in v.caches if not c.is_trimmable()})
    print(f"device {device}; {len(cache)} layer visits; parts: {kinds}")
    print(f"can_trim_prompt_cache on an empty cache: {can_trim_prompt_cache(cache)} "
          f"(not trimmable: {blocking})")
    log.write(part="anatomy", device=device, visits=len(cache), kinds=kinds,
              can_trim=can_trim_prompt_cache(cache), not_trimmable=blocking)

    print(f"\nsliding window {WINDOW} tokens; vs cold = max |logit diff| against one cold pass; "
          f"vs no_rewind = same against the uninterrupted cache")
    print(f"{'method':<14} {'prefix':>6} {'branch':>6} {'decode':>6} {'chunk':>5}  "
          f"{'vs cold':>9} {'argmax':>6}  {'vs no_rewind':>12}")
    failures = 0
    for prefix_len, branch_len, decode_steps, step in CASES:
        mx.random.seed(prefix_len * 100 + branch_len)
        prefix = mx.random.randint(0, UNPADDED_VOCAB, (prefix_len,)).tolist()
        branch_a = mx.random.randint(0, UNPADDED_VOCAB, (branch_len,)).tolist()
        branch_b = mx.random.randint(0, UNPADDED_VOCAB, (branch_len,)).tolist()
        cold = model(mx.array(prefix + branch_b)[None])[:, prefix_len:]
        reference = None
        for method in METHODS:
            warm = warm_logits(model, prefix, branch_a, branch_b, decode_steps, step, method)
            reference = warm if method == "no_rewind" else reference
            diff_cold, argmax = compare(warm, cold)
            diff_ref, _ = compare(warm, reference)
            ok = diff_cold < TOLERANCE if device == "cpu" else diff_ref == 0
            if method != "trim_kv_only" and not ok:
                failures += 1
            log.write(part="case", device=device, method=method, prefix_len=prefix_len,
                      branch_len=branch_len, decode_steps=decode_steps, prefill_chunk=step,
                      window_wrapped=prefix_len >= WINDOW, max_abs_diff_vs_cold=diff_cold,
                      argmax_agreement_vs_cold=argmax, max_abs_diff_vs_no_rewind=diff_ref,
                      ok=ok)
            print(f"{method:<14} {prefix_len:>6} {branch_len:>6} {decode_steps:>6} {step:>5}  "
                  f"{diff_cold:>9.2e} {argmax:>6.3f}  {diff_ref:>12.2e}")
        print()
    print(f"failures (excluding the trim_kv_only control): {failures}")
    log.write(part="summary", device=device, failures=failures)
    return failures


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
