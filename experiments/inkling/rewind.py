"""Rewinding Inkling 2 Mini's cache to an earlier position.

The model runs 48 layer visits per token (6 + 12 x 3 + 6) and each visit has
its own CacheList of two parts:

  [0] keys and values. KVCache on the full-attention visits; RotatingKVCache
      with a 1,024-token window on the sliding ones.
  [1] ArraysCache(4): the last kernel_size - 1 inputs of each of the layer's
      four short convolutions.

mlx-lm can trim [0] only while a window has not wrapped, and cannot trim [1]
at all, so `can_trim_prompt_cache` is always False for this model. The
convolution state also cannot be rebuilt by re-running a few tokens: its inputs
come out of every earlier visit at earlier positions.

A Checkpoint keeps the parts that cannot be trimmed as they were at one
position. Restoring it puts them back and moves the full caches' offsets back,
which is a valid trim because those buffers are only ever written past the
offset.
"""

import time

import mlx.core as mx
from mlx_lm.models.cache import KVCache, RotatingKVCache, can_trim_prompt_cache


def _hold(x):
    # A decode step writes into the sliding window in place; x[...] is a separate
    # array that keeps the values it had when it was taken.
    return None if x is None else x[...]


def offset(cache):
    return cache[0][0].offset


class Checkpoint:
    def __init__(self, cache):
        self.offset = offset(cache)
        self.parts = []
        for visit in cache:
            kv, conv = visit[0], visit[1]
            if isinstance(kv, RotatingKVCache):
                kv_state = (_hold(kv.keys), _hold(kv.values), kv.offset, kv._idx)
            else:
                kv_state = kv.offset
            self.parts.append((kv_state, list(conv.cache)))

    def restore(self, cache):
        if offset(cache) < self.offset:
            raise ValueError("can only rewind to a checkpoint at or before the cache's position")
        for visit, (kv_state, conv_state) in zip(cache, self.parts):
            kv, conv = visit[0], visit[1]
            if isinstance(kv, RotatingKVCache):
                keys, values, kv.offset, kv._idx = kv_state
                kv.keys, kv.values = _hold(keys), _hold(values)
            else:
                kv.offset = kv_state
            conv.cache = list(conv_state)

    def nbytes(self):
        """Bytes this checkpoint keeps alive once the live cache has moved on."""
        total = 0
        for kv_state, conv_state in self.parts:
            if isinstance(kv_state, tuple):
                total += sum(a.nbytes for a in kv_state[:2] if a is not None)
            total += sum(a.nbytes for a in conv_state if a is not None)
        return total


def cache_bytes_by_part(cache):
    """Live bytes split into full KV, sliding KV, and convolution state."""
    full = sliding = conv = 0
    for visit in cache:
        kv, c = visit[0], visit[1]
        n = sum(a.nbytes for a in (kv.keys, kv.values) if a is not None)
        if isinstance(kv, RotatingKVCache):
            sliding += n
        elif isinstance(kv, KVCache):
            full += n
        conv += sum(a.nbytes for a in c.cache if a is not None)
    return {"full_kv": full, "sliding_kv": sliding, "conv": conv}


class Session:
    """One conversation whose cache is kept between turns.

    mode "stock": what mlx-lm can do today. A prompt that does not extend the
    cache exactly is prefilled from scratch, because the cache cannot be trimmed.
    mode "checkpoint": a checkpoint is taken after every append, and a prompt that
    diverges goes back to the latest checkpoint inside the shared prefix.
    """

    def __init__(self, model, mode="checkpoint", prefill_step=2048):
        self.model = model
        self.mode = mode
        self.prefill_step = prefill_step
        self.reset()

    def reset(self):
        self.cache = self.model.make_cache()
        self.ids = []
        self.checkpoints = {}

    def sync(self, target_ids):
        """Bring the cache to the longest usable prefix of target_ids.

        Returns (suffix still to feed, tokens kept, tokens dropped)."""
        common = 0
        for a, b in zip(self.ids, target_ids):
            if a != b:
                break
            common += 1
        if common == len(target_ids):
            common -= 1  # the model needs at least one new token to produce logits
        if common == len(self.ids):
            return target_ids[common:], common, 0

        dropped = len(self.ids)
        keep = 0
        if self.mode == "checkpoint":
            usable = [p for p in self.checkpoints if p <= common]
            keep = max(usable, default=0)
        if keep:
            self.checkpoints[keep].restore(self.cache)
            self.ids = self.ids[:keep]
            self.checkpoints = {p: c for p, c in self.checkpoints.items() if p <= keep}
        else:
            assert not can_trim_prompt_cache(self.cache)
            self.reset()
        return target_ids[keep:], keep, dropped - keep

    def append(self, new_ids):
        """Prefill tokens and return the logits of the last one."""
        logits = None
        for i in range(0, len(new_ids), self.prefill_step):
            chunk = new_ids[i : i + self.prefill_step]
            logits = self.model(mx.array(chunk)[None], cache=self.cache)[:, -1, :]
            mx.eval(logits, [v.state for v in self.cache])
            self.ids.extend(chunk)
        if self.mode == "checkpoint":
            self.checkpoints[len(self.ids)] = Checkpoint(self.cache)
        return logits

    def generate(self, target_ids, max_tokens=32, stop_ids=()):
        """Greedy reply to target_ids, reusing whatever prefix the cache allows."""
        before = len(self.ids)
        start = time.perf_counter()
        suffix, kept, dropped = self.sync(target_ids)
        logits = self.append(suffix)
        token = int(mx.argmax(logits, axis=-1).item())
        ttft = time.perf_counter() - start

        out = [token]
        decode_start = time.perf_counter()
        while len(out) < max_tokens and token not in stop_ids:
            logits = self.model(mx.array([[token]]), cache=self.cache)[:, -1, :]
            self.ids.append(token)
            token = int(mx.argmax(logits, axis=-1).item())
            out.append(token)
        decode_s = time.perf_counter() - decode_start
        if self.mode == "checkpoint":
            self.checkpoints[len(self.ids)] = Checkpoint(self.cache)
        return {
            "prompt_tokens": len(target_ids),
            "cache_tokens_before": before,
            "cached_tokens": kept,
            "dropped_tokens": dropped,
            "prefill_tokens": len(suffix),
            "ttft_ms": round(ttft * 1000, 1),
            "gen_tokens": len(out),
            "gen_tps": round((len(out) - 1) / decode_s, 1) if len(out) > 1 else None,
            "out_ids": out,
        }
