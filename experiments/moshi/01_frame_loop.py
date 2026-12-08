"""Experiment moshi/01 (decision D1): can Moshi keep its 80 ms clock on this Mac?

Moshi takes one step per 80 ms audio frame: encode the user's frame, run the
model, decode its own frame. If a step takes longer than 80 ms, the reply
falls behind real time. This runs Moshi over a spoken question made with macOS
`say` and times every step, split into codec encode, model, and codec decode.

A second, one-minute run checks whether steps get slower as the context fills.
A third run puts the codec in its own threads, as Moshi's own client does, to
measure the pipeline's real throughput.

Run from experiments/moshi:
    uv run python 01_frame_loop.py
"""

import statistics
import time

import mlx.core as mx

from common import (
    FRAME_MS, ResultLog, english_voice, join, load_lm, run_frames, run_pipelined,
    save_wav, say, silence, step_stats,
)

MOSHI_REPO = "kyutai/moshiko-mlx-q4"
QUESTION = "Hello! Can you tell me what the capital of France is?"


def mean(values):
    return round(statistics.mean(values), 1)


def report(name, result, log, **extra):
    stats = step_stats(result["total_ms"])
    print(f"\n=== {name}: {result['steps']} steps ({result['steps'] * FRAME_MS / 1000:.1f} s of audio) ===")
    print(f"per step: encode {mean(result['encode_ms'])} ms, model {mean(result['model_ms'])} ms, "
          f"decode {mean(result['decode_ms'])} ms")
    print(f"total per step: mean {stats['mean_ms']} ms, median {stats['median_ms']} ms, "
          f"p95 {stats['p95_ms']} ms, max {stats['max_ms']} ms")
    print(f"steps over 80 ms: {stats['steps_over_80ms']} of {result['steps']}; "
          f"speed: {stats['realtime_factor']}x real time")
    print(f"Moshi's words: {result['text']!r}")
    log.write(part=name, steps=result["steps"], encode_ms=mean(result["encode_ms"]),
              model_ms=mean(result["model_ms"]), decode_ms=mean(result["decode_ms"]),
              text=result["text"], pieces=result["pieces"], **stats, **extra)
    return stats


def main():
    log = ResultLog("moshi_01_frame_loop")
    voice = english_voice()

    start = time.perf_counter()
    lm = load_lm(MOSHI_REPO)
    load_s = round(time.perf_counter() - start, 1)
    print(f"loaded {MOSHI_REPO} in {load_s} s, memory in use {mx.get_active_memory() / 1e9:.2f} GB")
    log.write(part="load", repo=MOSHI_REPO, load_s=load_s,
              active_memory_gb=round(mx.get_active_memory() / 1e9, 2), say_voice=voice)

    # Run 1: one question, then silence so Moshi can answer.
    question = say(QUESTION, voice)
    lead = 1.0
    pcm = join(silence(lead), question, silence(10.0))
    save_wav("moshi_01_input", pcm)
    mx.random.seed(299792458)
    result = run_frames(lm, pcm)
    question_end = lead + question.shape[-1] / 24000
    after = [(step, piece) for step, piece in result["pieces"] if step * FRAME_MS / 1000 > question_end]
    reply_delay = round(after[0][0] * FRAME_MS / 1000 - question_end, 2) if after else None
    report("short", result, log, question=QUESTION, question_end_s=round(question_end, 2),
           first_word_after_question_s=reply_delay,
           peak_memory_gb=round(mx.get_peak_memory() / 1e9, 2))
    print(f"question ends at {question_end:.2f} s; first word after it comes {reply_delay} s later")
    if result["audio"] is not None:
        print(f"Moshi's audio: {save_wav('moshi_01_reply', result['audio'])}")

    # Run 2: one minute, to see whether steps slow down as the context grows.
    long_pcm = join(*[join(silence(1.0), question, silence(15.0))] * 3)
    mx.random.seed(299792458)
    long_result = run_frames(lm, long_pcm)
    first, last = long_result["total_ms"][:100], long_result["total_ms"][-100:]
    report("long", long_result, log, first_100_steps_ms=mean(first), last_100_steps_ms=mean(last),
           peak_memory_gb=round(mx.get_peak_memory() / 1e9, 2))
    print(f"first 100 steps: {mean(first)} ms each; last 100 steps: {mean(last)} ms each")

    # Run 3: the same short audio with the codec in its own threads.
    mx.random.seed(299792458)
    piped = run_pipelined(lm, pcm)
    print(f"\n=== pipelined: {piped['steps']} steps ===")
    print(f"{piped['ms_per_step']} ms per step end to end; speed: {piped['realtime_factor']}x real time")
    log.write(part="pipelined", **piped)
    print(f"\nraw records: {log.path}")


if __name__ == "__main__":
    main()
