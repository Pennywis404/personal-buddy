"""Experiment moshi/02 (decision D1): can information reach Moshi as fake audio?

Moshi's only input is the user's audio channel. This tests the workaround of
speaking a note into that channel: a synthetic voice says a fact, then asks a
question that depends on it. A control run asks the same question without the
note. Each case is run with three random seeds, because Moshi samples its reply.

What to look at: whether the answer uses the note, what Moshi says while the
note plays, and how many seconds of the channel the note occupies.

Run from experiments/moshi:
    uv run python 02_spoken_note.py
"""

import mlx.core as mx

from common import (
    FRAME_MS, SAMPLE_RATE, ResultLog, english_voice, join, load_lm, run_frames,
    save_wav, say, silence,
)

MOSHI_REPO = "kyutai/moshiko-mlx-q4"
NOTE = "Here is a note for you. My cat's name is Biscuit. Please remember it."
QUESTION = "What is the name of my cat?"
KEYWORD = "biscuit"
SEEDS = [1, 2, 3]


def words_between(pieces, start_s, end_s):
    """Text Moshi produced between two moments of the recording."""
    return "".join(piece for step, piece in pieces
                   if start_s <= step * FRAME_MS / 1000 < end_s).strip()


def main():
    log = ResultLog("moshi_02_spoken_note")
    voice = english_voice()
    lm = load_lm(MOSHI_REPO)

    note, question = say(NOTE, voice), say(QUESTION, voice)
    note_s = note.shape[-1] / SAMPLE_RATE
    print(f"the note takes {note_s:.1f} s of the user channel, "
          f"{round(note_s * 1000 / FRAME_MS)} model steps")

    # Both cases share the same timeline; the control has silence in place of the note.
    lead, gap, tail = 3.0, 2.0, 8.0
    cases = {
        "with_note": join(silence(lead), note, silence(gap), question, silence(tail)),
        "control": join(silence(lead), silence(note_s), silence(gap), question, silence(tail)),
    }
    note_start, note_end = lead, lead + note_s
    question_end = note_end + gap + question.shape[-1] / SAMPLE_RATE
    save_wav("moshi_02_input_with_note", cases["with_note"])

    hits = {name: 0 for name in cases}
    for name, pcm in cases.items():
        print(f"\n=== {name} ===")
        for seed in SEEDS:
            mx.random.seed(seed)
            result = run_frames(lm, pcm)
            during_note = words_between(result["pieces"], note_start, note_end + gap)
            answer = words_between(result["pieces"], question_end - 0.5, 1e9)
            used = KEYWORD in answer.lower()
            hits[name] += used
            print(f"seed {seed}: uses the note = {used}")
            print(f"  while the note plays: {during_note!r}")
            print(f"  after the question:   {answer!r}")
            log.write(part=name, seed=seed, uses_note=used, during_note=during_note,
                      answer=answer, full_text=result["text"])
            if name == "with_note" and seed == SEEDS[0] and result["audio"] is not None:
                save_wav("moshi_02_reply_with_note", result["audio"])

    print(f"\nanswer contains '{KEYWORD}': with the note {hits['with_note']}/{len(SEEDS)}, "
          f"control {hits['control']}/{len(SEEDS)}")
    log.write(part="summary", note=NOTE, question=QUESTION, note_seconds=round(note_s, 1),
              note_steps=round(note_s * 1000 / FRAME_MS), with_note_hits=hits["with_note"],
              control_hits=hits["control"], seeds=len(SEEDS))
    print(f"raw records: {log.path}")


if __name__ == "__main__":
    main()
