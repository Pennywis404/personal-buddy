"""Loading and timing Kyutai text-to-speech, shared by 04_tts.py and the shared-GPU experiment."""

import json
import statistics
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import sentencepiece
from moshi_mlx import models
from moshi_mlx.models.tts import DEFAULT_DSM_TTS_REPO, DEFAULT_DSM_TTS_VOICE_REPO, TTSModel
from moshi_mlx.utils.loaders import hf_get

from common import FRAME_MS

TTS_REPO = DEFAULT_DSM_TTS_REPO
# (text to speak, voice from kyutai/tts-voices)
REPLIES = {
    "english": ("Sure, I'm opening the MLX documentation in Safari now. "
                "You had Cursor in front of you a moment ago.",
                "expresso/ex03-ex01_happy_001_channel1_334s.wav"),
    "french": ("D'accord, j'ouvre la documentation de MLX dans Safari. "
               "Tu avais Cursor devant toi il y a un instant.",
               "cml-tts/fr/10087_11650_000028-0002_enhanced.wav"),
}


def load_tts(quantize):
    """Load Kyutai TTS the way Kyutai's tts_mlx.py script does."""
    with open(hf_get("config.json", TTS_REPO)) as f:
        raw = json.load(f)
    mimi_weights = hf_get(raw["mimi_name"], TTS_REPO)
    weights = hf_get(raw.get("moshi_name", "model.safetensors"), TTS_REPO)
    tokenizer = hf_get(raw["tokenizer_name"], TTS_REPO)

    config = models.LmConfig.from_config_dict(raw)
    # Workaround from Kyutai's script for a ring-cache bug in moshi_mlx <= 0.3.0.
    config.transformer.max_seq_len = config.transformer.context
    model = models.Lm(config)
    model.set_dtype(mx.bfloat16)
    model.load_pytorch_weights(str(weights), config, strict=True)
    if quantize is not None:
        nn.quantize(model.depformer, bits=quantize)
        for layer in model.transformer.layers:
            nn.quantize(layer.self_attn, bits=quantize)
            nn.quantize(layer.gating, bits=quantize)

    codec = models.mimi.Mimi(models.mimi_202407(config.generated_codebooks))
    codec.load_pytorch_weights(str(mimi_weights), strict=True)
    return TTSModel(
        model, codec, sentencepiece.SentencePieceProcessor(str(tokenizer)),
        voice_repo=DEFAULT_DSM_TTS_VOICE_REPO, temp=0.6, cfg_coef=1, max_padding=8,
        initial_padding=2, final_padding=2, padding_bonus=0, raw_config=raw,
    )


def synthesize(tts, text, voice):
    """Generate speech and record when each audio frame becomes available.

    Returns (timings, samples, gaps): a summary dict, the audio as a
    (1, samples) array, and the raw time between consecutive frames in ms.
    """
    conditioning, no_text, no_prefix = None, True, True
    if tts.valid_cfg_conditionings:  # the model was trained with CFG distillation
        conditioning, no_text, no_prefix = tts.cfg_coef, False, False
        tts.cfg_coef = 1.0
    entries = [tts.prepare_script([text])]
    voices = [tts.get_voice_path(voice)] if tts.multi_speaker else []
    attributes = [tts.make_condition_attributes(voices, conditioning)]

    frame_times, chunks = [], []

    def on_frame(frame):
        if (frame == -1).any():
            return
        pcm = tts.mimi.decode_step(frame[:, :, None])
        chunks.append(np.array(mx.clip(pcm[0, 0], -1, 1)))
        frame_times.append(time.perf_counter())

    start = time.perf_counter()
    tts.generate(entries, attributes, cfg_is_no_prefix=no_prefix, cfg_is_no_text=no_text,
                 on_frame=on_frame)
    total_s = time.perf_counter() - start
    gaps = [(b - a) * 1000 for a, b in zip(frame_times, frame_times[1:])]
    audio_s = len(chunks) * FRAME_MS / 1000
    timings = {
        "first_frame_ms": round((frame_times[0] - start) * 1000),
        "frame_gap_mean_ms": round(statistics.mean(gaps), 1),
        "frame_gap_p95_ms": round(sorted(gaps)[int(0.95 * (len(gaps) - 1))], 1),
        "frame_gaps_over_80ms": sum(g > FRAME_MS for g in gaps),
        "frames": len(chunks),
        "audio_s": round(audio_s, 1),
        "total_s": round(total_s, 2),
        "realtime_factor": round(audio_s / total_s, 2),
    }
    return timings, np.concatenate(chunks, axis=-1)[None], gaps
