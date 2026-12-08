"""Experiment moshi/04 (decisions D1 and D3): Kyutai streaming text-to-speech.

The cascade's voice. For an English and a French reply, with the model in
bf16 and quantized to 8 bits, this measures:
  - the time from the request to the first audio frame;
  - the time between frames, against the 80 ms a frame lasts when played;
  - the overall speed relative to real time, and the memory in use.

`TTSModel.generate` is given the whole sentence at once. The model can take
text as a stream, but that needs lower-level code and is not tested here.

Run from experiments/moshi:
    uv run python 04_tts.py
"""

import time

import mlx.core as mx

from common import ResultLog, save_wav
from tts_helpers import REPLIES, TTS_REPO, load_tts, synthesize


def main():
    log = ResultLog("moshi_04_tts")
    for quantize in [None, 8]:
        label = "bf16" if quantize is None else f"{quantize}-bit"
        mx.reset_peak_memory()
        start = time.perf_counter()
        tts = load_tts(quantize)
        load_s = round(time.perf_counter() - start, 1)
        print(f"\n=== {TTS_REPO}, {label}: loaded in {load_s} s ===")
        print("language  run  first_frame_ms  gap_mean_ms  gap_p95_ms  gaps>80ms  audio_s  speed")
        for language, (text, voice) in REPLIES.items():
            for run in (1, 2):  # the first run includes one-off setup
                mx.random.seed(299792458)
                m, pcm, _ = synthesize(tts, text, voice)
                print(f"{language:<8}  {run:>3}  {m['first_frame_ms']:>14}  {m['frame_gap_mean_ms']:>11}  "
                      f"{m['frame_gap_p95_ms']:>10}  {m['frame_gaps_over_80ms']:>9}  {m['audio_s']:>7}  "
                      f"{m['realtime_factor']}x")
                log.write(part="synthesis", quantize=label, language=language, run=run, text=text,
                          voice=voice, **m)
            save_wav(f"moshi_04_tts_{language}_{label}", pcm)
        # Weights are loaded lazily, so memory is only meaningful after a synthesis.
        active, peak = mx.get_active_memory() / 1e9, mx.get_peak_memory() / 1e9
        print(f"memory in use {active:.2f} GB, peak {peak:.2f} GB")
        log.write(part="load", quantize=label, load_s=load_s,
                  active_memory_gb=round(active, 2), peak_memory_gb=round(peak, 2))
        del tts
        mx.clear_cache()
    print(f"\nraw records: {log.path}")


if __name__ == "__main__":
    main()
