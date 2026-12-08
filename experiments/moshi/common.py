"""Shared helpers for the Moshi and Kyutai speech experiments.

Every Kyutai model here runs on the same clock: audio is cut into 80 ms frames
(1,920 samples at 24 kHz) and the model takes one step per frame.
"""

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import rustymimi
import sentencepiece
import sphn
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from moshi_mlx import models, utils

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from results_log import RESULTS_DIR, ResultLog  # noqa: E402,F401  (re-exported)

SAMPLE_RATE = 24000
FRAME = 1920  # samples in one 80 ms frame
FRAME_MS = 80.0
AUDIO_DIR = RESULTS_DIR / "audio"


def pick_voice(preferences):
    """First macOS speech voice from `preferences` that is installed."""
    installed = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    for voice in preferences:
        if any(line.startswith(voice + " ") for line in installed.splitlines()):
            return voice
    raise RuntimeError(f"none of these voices is installed: {preferences}")


def english_voice():
    return pick_voice(["Samantha", "Daniel", "Flo (English (US))"])


def french_voice():
    return pick_voice(["Thomas", "Amélie", "Flo (French (France))"])


def say(text, voice):
    """Synthesize `text` with macOS `say` and return it as 24 kHz mono samples."""
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    path = AUDIO_DIR / "_say_tmp.wav"
    subprocess.run(["say", "-v", voice, "-o", str(path), "--data-format=LEI16@24000", text],
                   check=True)
    pcm, _ = sphn.read(str(path), sample_rate=SAMPLE_RATE)
    path.unlink()
    if pcm.shape[-1] == 0:
        raise RuntimeError("`say` produced an empty file")
    return pcm[:1].astype(np.float32)


def silence(seconds):
    return np.zeros((1, int(seconds * SAMPLE_RATE)), dtype=np.float32)


def join(*parts):
    return np.concatenate(parts, axis=-1)


def save_wav(name, pcm):
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    path = AUDIO_DIR / f"{name}.wav"
    sphn.write_wav(str(path), np.clip(pcm, -1, 1), SAMPLE_RATE)
    return path


def load_lm(hf_repo):
    """Load a Kyutai model (Moshi or speech-to-text) the way moshi_mlx does."""
    try:
        with open(hf_hub_download(hf_repo, "config.json")) as f:
            raw = json.load(f)
        config = models.LmConfig.from_config_dict(raw)
        names = (raw["mimi_name"], raw.get("moshi_name", "model.safetensors"), raw["tokenizer_name"])
    except EntryNotFoundError:
        # The first Moshi releases ship no config file: moshi_mlx.local
        # hard-codes their architecture and file names, and so do we.
        raw, config = {}, models.config_v0_1()
        bits = hf_repo.rsplit("-", 1)[-1]  # "q4", "q8" or "bf16"
        names = ("tokenizer-e351c8d8-checkpoint125.safetensors",
                 "model.safetensors" if bits == "bf16" else f"model.{bits}.safetensors",
                 "tokenizer_spm_32k_3.model")
    mimi_weights, weights, tokenizer = (hf_hub_download(hf_repo, name) for name in names)

    model = models.Lm(config)
    model.set_dtype(mx.bfloat16)
    if weights.endswith(".q4.safetensors"):
        nn.quantize(model, bits=4, group_size=32)
    elif weights.endswith(".q8.safetensors"):
        nn.quantize(model, bits=8, group_size=64)
    if hf_repo.endswith("-candle"):
        model.load_pytorch_weights(weights, config, strict=True)
    else:
        model.load_weights(weights, strict=True)

    condition = None
    if model.condition_provider is not None:
        condition = model.condition_provider.condition_tensor("description", "very_good")
    model.warmup(condition)
    return {
        "model": model,
        "config": config,
        "raw_config": raw,
        "condition": condition,
        "mimi_weights": mimi_weights,
        "text_tokenizer": sentencepiece.SentencePieceProcessor(tokenizer),
    }


def reset_context(lm):
    """Empty the model's attention cache.

    moshi_mlx keeps this cache on the model object, not on the generator, so a
    second run in the same process would otherwise continue the first one's
    conversation.
    """
    for layer_cache in lm["model"].transformer_cache:
        layer_cache.reset()


def run_frames(lm, pcm, text_temp=0.8, audio_temp=0.8, with_heads=False, realtime=False):
    """Step the model over `pcm` one 80 ms frame at a time and time every step.

    Returns a dict with the per-step timings in milliseconds, the text pieces
    the model emitted as (step, piece), the audio it generated (if it generates
    any), and the extra-head outputs per step when `with_heads` is set.

    With `realtime`, each frame is only processed once its 80 ms slot has
    come, as with a live microphone, and `late_ms` records how far behind
    schedule each step started.
    """
    reset_context(lm)
    config = lm["config"]
    codebooks = max(config.generated_codebooks, config.other_codebooks)
    # A new codec per run: its streaming state must start from silence.
    codec = rustymimi.Tokenizer(lm["mimi_weights"], num_codebooks=codebooks)
    steps = pcm.shape[-1] // FRAME
    gen = models.LmGen(
        model=lm["model"],
        max_steps=steps,
        text_sampler=utils.Sampler(top_k=25, temp=text_temp),
        audio_sampler=utils.Sampler(top_k=250, temp=audio_temp),
        check=False,
    )

    encode_ms, model_ms, decode_ms, late_ms = [], [], [], []
    pieces, out_pcm, heads = [], [], []
    clock = time.perf_counter()
    for idx in range(steps):
        if realtime:
            wait = clock + idx * FRAME_MS / 1000 - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            late_ms.append(max(0.0, -wait * 1000))
        t0 = time.perf_counter()
        block = pcm[:, idx * FRAME:(idx + 1) * FRAME]
        tokens = mx.array(codec.encode_step(block[None, 0:1]))
        tokens = tokens.transpose(0, 2, 1)[:, :, :config.other_codebooks]
        t1 = time.perf_counter()

        if with_heads:
            text_token, extra = gen.step_with_extra_heads(tokens[0], lm["condition"])
            heads.append([h[0, 0].tolist() for h in extra])
        else:
            text_token = gen.step(tokens[0], lm["condition"])
        text_token = text_token[0].item()
        audio_tokens = gen.last_audio_tokens()
        if audio_tokens is not None and config.generated_codebooks > 0:
            audio_tokens = np.array(audio_tokens[:, :, None]).astype(np.uint32)
        t2 = time.perf_counter()

        if audio_tokens is not None and config.generated_codebooks > 0:
            out_pcm.append(codec.decode_step(audio_tokens))
        t3 = time.perf_counter()

        # Text tokens 0 and 3 are padding.
        if text_token not in (0, 3):
            piece = lm["text_tokenizer"].id_to_piece(text_token).replace("▁", " ")
            pieces.append((idx, piece))
        encode_ms.append((t1 - t0) * 1000)
        model_ms.append((t2 - t1) * 1000)
        decode_ms.append((t3 - t2) * 1000)

    total_ms = [e + m + d for e, m, d in zip(encode_ms, model_ms, decode_ms)]
    return {
        "steps": steps,
        "encode_ms": encode_ms,
        "model_ms": model_ms,
        "decode_ms": decode_ms,
        "total_ms": total_ms,
        "late_ms": late_ms,
        "pieces": pieces,
        "text": "".join(piece for _, piece in pieces).strip(),
        "audio": np.concatenate(out_pcm, axis=-1)[0] if out_pcm else None,
        "heads": heads,
    }


def run_pipelined(lm, pcm):
    """Moshi over `pcm` with the codec in its own threads, as in moshi_mlx.local.

    `run_frames` does encode, model and decode one after the other, so their
    times add up. The real client overlaps them. Here every frame is queued at
    once and we measure how fast the whole pipeline drains, which gives its
    maximum throughput. Only for the original Moshi (8 codebooks each way).
    """
    reset_context(lm)
    codec = rustymimi.StreamTokenizer(lm["mimi_weights"])
    steps = pcm.shape[-1] // FRAME
    gen = models.LmGen(
        model=lm["model"],
        max_steps=steps + 5,
        text_sampler=utils.Sampler(),
        audio_sampler=utils.Sampler(),
        check=False,
    )
    start = time.perf_counter()
    for idx in range(steps):
        codec.encode(pcm[0, idx * FRAME:(idx + 1) * FRAME])

    stepped = sent = decoded = 0
    while stepped < steps or decoded < sent:
        idle = True
        if codec.get_decoded() is not None:
            decoded, idle = decoded + 1, False
        data = codec.get_encoded() if stepped < steps else None
        if data is not None:
            tokens = mx.array(data).transpose(1, 0)[:, :8]
            gen.step(tokens)[0].item()
            audio_tokens = gen.last_audio_tokens()
            if audio_tokens is not None:
                codec.decode(np.array(audio_tokens).astype(np.uint32))
                sent += 1
            stepped, idle = stepped + 1, False
        if idle:
            time.sleep(0.0005)
    wall_s = time.perf_counter() - start
    return {
        "steps": steps,
        "wall_s": round(wall_s, 2),
        "ms_per_step": round(wall_s * 1000 / steps, 1),
        "realtime_factor": round(steps * FRAME_MS / 1000 / wall_s, 2),
    }


def step_stats(total_ms):
    """Summary of per-step times against the 80 ms real-time budget."""
    ordered = sorted(total_ms)
    return {
        "mean_ms": round(statistics.mean(total_ms), 1),
        "median_ms": round(statistics.median(total_ms), 1),
        "p95_ms": round(ordered[int(0.95 * (len(ordered) - 1))], 1),
        "max_ms": round(max(total_ms), 1),
        "steps_over_80ms": sum(t > FRAME_MS for t in total_ms),
        "realtime_factor": round(FRAME_MS / statistics.mean(total_ms), 2),
    }
