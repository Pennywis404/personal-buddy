"""Experiment moshi/03 (decisions D1 and D3): Kyutai streaming speech-to-text on files.

The cascade's ears. For an English and a French sentence made with macOS
`say`, this measures:
  - the time per 80 ms step (codec encode + model), against the 80 ms budget;
  - the transcript, compared with the text that was spoken;
  - how long after the end of speech the last word comes out;
  - the end-of-turn signal: when it fires after the speech ends, and whether it
    fires during a one-second pause inside a sentence, both after a complete
    clause and in the middle of a phrase.

The `-candle` weights are used because the `-mlx` ones ship without the
end-of-turn heads. The signal is only tested here on synthetic speech from a
file; live microphone behaviour is not covered.

Run from experiments/moshi:
    uv run python 03_stt_file.py
"""

import re
import statistics

import mlx.core as mx

from common import (
    FRAME_MS, SAMPLE_RATE, ResultLog, english_voice, french_voice, join, load_lm,
    run_frames, save_wav, say, silence, step_stats,
)

STT_REPO = "kyutai/stt-1b-en_fr-candle"
END_OF_TURN_HEAD = 2      # index used by Kyutai's own microphone script
END_OF_TURN_THRESHOLD = 0.5
TAIL_S = 4.0              # silence after the speech, so late words can come out

SENTENCES = {
    "english": "Can you open the MLX documentation website in Safari and then tell me which app I had in front of me?",
    "french": "Peux-tu ouvrir la documentation de MLX dans Safari et me dire quelle application j'avais devant moi ?",
}
# A one-second pause inside a sentence, at two kinds of place.
PAUSE_CASES = {
    "after a complete clause": ("Can you open the MLX documentation website",
                                "and then tell me which app I had in front of me?"),
    "in the middle of a phrase": ("Can you open the",
                                  "MLX documentation website in Safari?"),
}


def words(text):
    return re.findall(r"[a-zà-ÿ0-9']+", text.lower())


def seconds(step):
    return step * FRAME_MS / 1000


def end_of_turn_probabilities(result):
    return [heads[END_OF_TURN_HEAD][0] for heads in result["heads"]] if result["heads"] else []


def first_step_over(probabilities, start_s):
    """First step at or after `start_s` where the end-of-turn signal is on."""
    for step, p in enumerate(probabilities):
        if seconds(step) >= start_s and p > END_OF_TURN_THRESHOLD:
            return step
    return None


def main():
    log = ResultLog("moshi_03_stt_file")
    lm = load_lm(STT_REPO)
    stt = lm["raw_config"].get("stt_config", {})
    lead = max(1.0, stt.get("audio_silence_prefix_seconds", 0.0))
    has_heads = len(lm["model"].extra_heads) > 0
    print(f"loaded {STT_REPO}; memory in use {mx.get_active_memory() / 1e9:.2f} GB; "
          f"configured text delay {stt.get('audio_delay_seconds')} s; end-of-turn heads: {has_heads}")
    log.write(part="load", repo=STT_REPO, active_memory_gb=round(mx.get_active_memory() / 1e9, 2),
              stt_config=stt, has_end_of_turn_heads=has_heads)

    voices = {"english": english_voice(), "french": french_voice()}
    for language, sentence in SENTENCES.items():
        speech = say(sentence, voices[language])
        speech_end = lead + speech.shape[-1] / SAMPLE_RATE
        pcm = join(silence(lead), speech, silence(TAIL_S))
        save_wav(f"moshi_03_input_{language}", pcm)
        result = run_frames(lm, pcm, text_temp=0, with_heads=has_heads)
        stats = step_stats(result["total_ms"])

        spoken, heard = words(sentence), words(result["text"])
        matched = sum(1 for a, b in zip(spoken, heard) if a == b)
        last_word_delay = round(seconds(result["pieces"][-1][0]) - speech_end, 2) if result["pieces"] else None
        probabilities = end_of_turn_probabilities(result)
        fired = first_step_over(probabilities, speech_end)
        turn_delay = round(seconds(fired) - speech_end, 2) if fired is not None else None
        early = sum(p > END_OF_TURN_THRESHOLD for step, p in enumerate(probabilities)
                    if lead + 0.5 <= seconds(step) < speech_end)

        print(f"\n=== {language} ({voices[language]}), {speech_end - lead:.1f} s of speech ===")
        print(f"per step: encode {statistics.mean(result['encode_ms']):.1f} ms, "
              f"model {statistics.mean(result['model_ms']):.1f} ms; total mean {stats['mean_ms']} ms, "
              f"p95 {stats['p95_ms']} ms; over 80 ms: {stats['steps_over_80ms']} of {result['steps']}")
        print(f"spoken: {sentence}")
        print(f"heard:  {result['text']}")
        print(f"words matching in order: {matched} of {len(spoken)}")
        print(f"last word comes out {last_word_delay} s after the speech ends")
        if has_heads:
            print(f"end of turn fires {turn_delay} s after the speech ends; "
                  f"steps where it was on during the speech: {early}")
        log.write(part=language, voice=voices[language], sentence=sentence, heard=result["text"],
                  words_spoken=len(spoken), words_matching=matched, last_word_delay_s=last_word_delay,
                  end_of_turn_delay_s=turn_delay, end_of_turn_steps_during_speech=early,
                  encode_ms=round(statistics.mean(result["encode_ms"]), 1),
                  model_ms=round(statistics.mean(result["model_ms"]), 1),
                  probabilities=[round(p, 3) for p in probabilities], **stats)

    # A one-second pause inside a sentence: does the signal fire there?
    for case, parts in (PAUSE_CASES.items() if has_heads else []):
        first, second = (say(part, voices["english"]) for part in parts)
        pause_start = lead + first.shape[-1] / SAMPLE_RATE
        pause_end = pause_start + 1.0
        speech_end = pause_end + second.shape[-1] / SAMPLE_RATE
        pcm = join(silence(lead), first, silence(1.0), second, silence(TAIL_S))
        result = run_frames(lm, pcm, text_temp=0, with_heads=True)
        probabilities = end_of_turn_probabilities(result)
        in_pause = [p for step, p in enumerate(probabilities) if pause_start <= seconds(step) < pause_end]
        over = sum(p > END_OF_TURN_THRESHOLD for p in in_pause)
        fired = first_step_over(probabilities, speech_end)
        turn_delay = round(seconds(fired) - speech_end, 2) if fired is not None else None
        print(f"\n=== english, one-second pause {case} ===")
        print(f"spoken: {parts[0]} [pause] {parts[1]}")
        print(f"heard:  {result['text']}")
        print(f"during the pause: highest end-of-turn probability {max(in_pause):.2f}, "
              f"steps over the threshold {over} of {len(in_pause)}")
        print(f"end of turn fires {turn_delay} s after the speech really ends")
        # The model has several such heads; Kyutai's script reads only one.
        # Show how each behaves during the pause, to help choose one.
        per_head = {}
        for head in range(len(result["heads"][0])):
            values = [heads[head][0] for step, heads in enumerate(result["heads"])
                      if pause_start <= seconds(step) < pause_end]
            per_head[head] = sum(v > END_OF_TURN_THRESHOLD for v in values)
        print(f"steps over the threshold during the pause, per head: {per_head}")
        log.write(part="pause", case=case, spoken=list(parts), heard=result["text"],
                  pause_max_probability=round(max(in_pause), 3), pause_steps_over_threshold=over,
                  pause_steps=len(in_pause), end_of_turn_delay_s=turn_delay,
                  pause_steps_over_threshold_per_head=per_head,
                  probabilities=[round(p, 3) for p in probabilities])
    print(f"\nraw records: {log.path}")


if __name__ == "__main__":
    main()
