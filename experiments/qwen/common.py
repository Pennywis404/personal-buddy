"""Shared helpers for the Qwen KV-cache experiments.

The one idea to keep in mind: the KV cache is the stored result of having read
an exact sequence of token ids. `Session.ids` mirrors that sequence, so we can
always tell which part of a new prompt is already in the cache.
"""

import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.generate import generation_stream
from mlx_lm.models.cache import (
    can_trim_prompt_cache,
    make_prompt_cache,
    trim_prompt_cache,
)

MODEL_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

SYSTEM_PROMPT = """You are Buddy, a voice assistant running locally on the user's Mac.
You hear the user through a speech-to-text model and your replies are spoken aloud, so keep every reply to one or two short sentences with no lists, no markdown and no emoji.

You can see a short description of the screen when it is provided between [screen] and [/screen]. Use it when the user refers to what is in front of them, and never read it back in full.

You can act on the Mac. When an action is needed, say one short sentence first and then output exactly one action on its own line in this format:
<action>{"name": "open_app", "app": "Safari"}</action>
The available actions are:
- open_app: open an application by name.
- switch_app: bring an already open application to the front.
- open_url: open an http or https address in the default browser.
If no action is needed, do not output an action. Never invent an action that is not in this list.

If a request is unclear, ask one short question. If you do not know something, say so."""


def load_model():
    model, tokenizer = load(MODEL_ID)
    return model, tokenizer


def encode_chat(tokenizer, messages, add_generation_prompt=True):
    """Render messages with the model's chat template and return token ids."""
    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=add_generation_prompt, tokenize=False
    )
    return tokenizer.encode(text, add_special_tokens=False)


def kv_bytes_per_token(model):
    """fp16 keys and values for one token across all layers."""
    a = model.args
    head_dim = getattr(a, "head_dim", None) or a.hidden_size // a.num_attention_heads
    return a.num_hidden_layers * a.num_key_value_heads * head_dim * 2 * 2


class Session:
    """One conversation with a KV cache that is kept between turns."""

    def __init__(self, model, tokenizer, max_kv_size=None):
        self.model = model
        self.tokenizer = tokenizer
        self.cache = make_prompt_cache(model, max_kv_size)
        self.ids = []  # exact token ids currently stored in the cache

    def offset(self):
        """How many tokens the cache says it has processed."""
        return self.cache[0].offset

    def cache_mb(self):
        return sum(c.nbytes for c in self.cache) / 1e6

    def trimmable(self):
        return can_trim_prompt_cache(self.cache)

    def sync(self, target_ids):
        """Rewind the cache to the longest prefix it shares with target_ids.

        Returns (suffix still to feed, tokens kept, tokens dropped).
        """
        common = 0
        for a, b in zip(self.ids, target_ids):
            if a != b:
                break
            common += 1
        drop = len(self.ids) - common
        if drop:
            trimmed = trim_prompt_cache(self.cache, drop)
            if trimmed != drop:
                raise RuntimeError(f"wanted to trim {drop} tokens, cache trimmed {trimmed}")
            self.ids = self.ids[:common]
        return target_ids[common:], common, drop

    def append(self, new_ids):
        """Prefill tokens into the cache without generating anything."""
        with mx.stream(generation_stream):
            self.model(mx.array(new_ids)[None], cache=self.cache)
            mx.eval([c.state for c in self.cache])
        self.ids.extend(new_ids)

    def feed_and_generate(self, suffix_ids, max_tokens=64):
        """Prefill suffix_ids, then decode. The cache keeps prompt and reply."""
        if not suffix_ids:
            raise ValueError("nothing new to feed; the model needs at least one token")
        start = time.perf_counter()
        ttft = None
        out_ids, text, last = [], "", None
        for r in stream_generate(
            self.model,
            self.tokenizer,
            mx.array(suffix_ids),
            max_tokens=max_tokens,
            prompt_cache=self.cache,
        ):
            if ttft is None:
                ttft = time.perf_counter() - start
            out_ids.append(r.token)
            text += r.text
            last = r
        # Every yielded token, including the final stop token, was fed back
        # into the model, so it is in the cache too.
        self.ids.extend(suffix_ids)
        self.ids.extend(out_ids)
        return {
            "prefill_tokens": len(suffix_ids),
            "ttft_ms": round(ttft * 1000, 1),
            "prompt_tps": round(last.prompt_tps, 1),
            "gen_tokens": last.generation_tokens,
            "gen_tps": round(last.generation_tps, 1),
            "peak_memory_gb": round(last.peak_memory, 3),
            "finish_reason": last.finish_reason,
            "offset_after": self.offset(),
            "offset_matches_ids": self.offset() == len(self.ids),
            "cache_mb": round(self.cache_mb(), 1),
            "out_ids": out_ids,
            "text": text,
        }

    def generate(self, target_ids, max_tokens=64):
        """Reuse whatever prefix of target_ids is cached, feed the rest, decode."""
        total_before = len(self.ids)
        suffix, kept, dropped = self.sync(target_ids)
        m = self.feed_and_generate(suffix, max_tokens=max_tokens)
        m.update(
            prompt_tokens=len(target_ids),
            cached_tokens=kept,
            dropped_tokens=dropped,
            cache_tokens_before=total_before,
        )
        return m


class Log:
    """Write one JSON object per line to experiments/results/<name>.jsonl."""

    def __init__(self, name):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        self.path = RESULTS_DIR / f"{name}.jsonl"
        self.path.write_text("")

    def write(self, **record):
        record.pop("out_ids", None)
        with self.path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def warm_up(model, tokenizer):
    """Run one tiny generation so first-call setup does not pollute timings."""
    s = Session(model, tokenizer)
    s.generate(encode_chat(tokenizer, [{"role": "user", "content": "Hi"}]), max_tokens=4)
    mx.reset_peak_memory()
