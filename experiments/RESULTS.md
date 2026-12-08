# Experiment results

Measurements taken on 22 and 23 November 2026 on the MacBook Pro M5 Pro (24 GB),
for the decisions in the buddy plan. No decision is made here: each section
gives the numbers and what they do not cover.

## Read this first

- **Every run below was on battery in low power mode** (`powermode 1`), with the
  battery between 49% and 82%. The first line of each `results/*.jsonl` file
  records it. On AC power this Mac is much faster: `qwen/01_cache_reuse.py`,
  re-run on AC, gave a first token in 45 ms with a kept cache, against 104 to
  139 ms on battery. Treat the timings as a lower bound and re-run on AC before
  recording a decision.
- **Timings vary between runs.** Where two runs disagreed, both are reported.
- **Not covered:** anything that needs a live microphone (real end-of-turn
  behaviour, interruption by voice), native-app accessibility trees, D7
  (long-session memory) and D8 (fine-tuning).

## How to run

| Experiment | Command | Run from |
|---|---|---|
| `qwen/01` to `qwen/04` | `uv run python experiments/qwen/0N_name.py` | project root |
| `screen/01` | `uv run python experiments/screen/01_collect.py` | project root |
| `moshi/01` to `moshi/04` | `uv run python 0N_name.py` | `experiments/moshi` |
| `shared_gpu/01` | `uv run python experiments/shared_gpu/01_contention.py` | project root |
| `inkling_vlm/01` | `uv run python 01_tools_and_image.py` | `experiments/inkling_vlm` |

There are four environments, because the libraries need different MLX versions:
the root (`mlx-lm`), `experiments/moshi` (`moshi_mlx`, MLX 0.26), `experiments/inkling`
(an `mlx-lm` pull request) and `experiments/inkling_vlm` (`mlx-vlm` from its main branch).

`qwen/common.py`, `qwen/01_cache_reuse.py` and everything in `experiments/inkling`
were written in another session and are not described here beyond one line.

## D2. Interaction LLM and KV cache (Qwen3-4B-Instruct-2507, 4-bit)

One token in the cache is 147 KB (36 layers, 8 KV heads, fp16).

**Keeping the cache between turns** (`qwen/01`, AC power): a fresh cache costs
113 to 171 ms to the first token as the prompt grows from 255 to 487 tokens; a
kept cache costs 44 to 50 ms. No cached token was lost across turns. Storing the
user turn without its screen block loses 63 to 70 tokens per turn; putting the
screen in the system prompt loses the whole history every turn.

**Rotating cache** (`qwen/02`): a 949-token prompt whose 41-token system prompt
holds a codename.

| `max_kv_size` | Cache class | Recalls the codename | Cache memory |
|---|---|---|---|
| None | `KVCache` | yes | 151 MB |
| 4096 | `RotatingKVCache` | yes | 178 MB |
| 1024 | `RotatingKVCache` | yes | 151 MB |
| 512 | `RotatingKVCache` | no | 76 MB |
| 256 | `RotatingKVCache` | no | 38 MB |

Once a rotating cache has wrapped, `trim` is refused (0 tokens removed).

**Cost of one prefill call** (`qwen/03`, part A, median of 5):

| Tokens in the call | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Milliseconds | 9.7 | 10.5 | 12.6 | 21.6 | 32.3 | 44.0 | 110.7 | 83.0 | 163 | 287 | 574 | 1201 |

Feeding tokens one call at a time costs about 15 ms per token (8 tokens: 129 ms,
against 22 ms in one call), so a batch is always cheaper.

**Feeding words as they arrive** (`qwen/03`, part B): a 21-word, 68-token turn
spoken over 8 s, time to first token after the last word, median of 3.

| Method | First token | Worst call while speaking |
|---|---|---|
| Feed everything at the end, GPU idle meanwhile | 183 ms | |
| Feed everything at the end, GPU kept awake | 105 ms | |
| Feed each word on arrival, one call per word | 40 ms | 25 ms |
| Feed each word on arrival, one call per token | 67 ms | 31 ms |

All four give the same reply, and no word arrival changed the tokens already fed.
An earlier run on battery had the first two rows the other way round (151 ms and
297 ms), so the benefit of keeping the GPU awake here is not established.

**Appending token ids or rebuilding from text** (`qwen/03`, part D): rebuilding
the prompt from stored reply text lost 0 cached tokens over 8 action turns.

## D3. Turn-taking and interruption

**Idle GPU** (`qwen/04`): first token after a pause, with the prompt already
cached and one token left to read. Median of 4, in milliseconds.

| Pause | default | keep_warm | wired | wired + keep_warm |
|---|---|---|---|---|
| 0 to 1 s | 14 to 22 | 15 to 24 | 14 to 23 | 14 to 23 |
| 2 s | 69 | 88 | 25 | 23 |
| 5 s | 67 | 81 | 78 | 23 |

`wired` pins the wired memory limit for the whole process; `keep_warm` runs a
tiny GPU job every 20 ms during the pause. Only both together stay flat. A run
the day before showed the same pattern with larger penalties at 5 s (333, 450
and 517 ms, against 25 ms with both).

**Interruption** (`qwen/03`, part C): removing the 11 unspoken tokens of a reply
from the cache took 0.07 ms, the cache offset matched, and the next turn (22
tokens fed) answered correctly with a first token in 132 ms.

**End-of-turn signal** (`moshi/03`, synthetic speech from a file): it fires 0.29 s
(English) and 0.15 s (French) after the speech ends. It also fires during a
one-second pause inside a sentence: on 12 of 12 steps after a complete clause and
9 of 12 in the middle of a phrase, on all four heads. `say` gives every fragment
sentence-final intonation, so this needs checking with a real voice.

## D1. Form of the interaction model

**Moshi 4-bit** (`moshi/01`, 4.77 GB in memory):

| Loop | Per 80 ms step | Speed |
|---|---|---|
| Encode, model, decode one after the other | 106 ms (35 + 39 + 33) | 0.76x real time |
| Codec in its own threads, as in Moshi's client | 55 ms | 1.45x real time |

Over one minute, steps went from 99 ms (first 100) to 105 ms (last 100). Moshi
answered "Paris" as soon as the question ended, then kept talking through the silence.

**Information as fake audio** (`moshi/02`): a spoken note ("My cat's name is
Biscuit") followed by a question. The answer used the note in 1 of 3 runs, and
in 0 of 3 without the note. The note occupies 4.0 s of the user channel (49 steps).

**Kyutai speech-to-text** (`moshi/03`, `stt-1b-en_fr-candle`, 1.98 GB): 50 to 56 ms
per step (codec about 32 ms, model about 21 ms). Transcripts were exact (21 of 21
English words, 17 of 17 French) on clean synthetic speech. The last word comes
out 0.53 s (English) and 1.19 s (French) after the speech ends.

**Kyutai text-to-speech** (`moshi/04`, `tts-1.6b-en_fr`):

| Build | First audio frame | Between frames (mean) | Speed | Memory |
|---|---|---|---|---|
| bf16 | 2.7 to 4.8 s | 157 to 167 ms | 0.35 to 0.42x | 4.2 GB |
| 8-bit | 1.0 to 1.4 s | 50 to 55 ms | 1.18 to 1.22x | 3.9 GB |

The 8-bit first frame, about one second, is the largest single delay measured.
`TTSModel.generate` was given whole sentences; streaming text in was not tested.

## D5. Sharing one GPU

`shared_gpu/01`: each model in its own process, 20 s per scenario. Speech-to-text
is paced like a microphone; "lag" is how far behind real time it fell.

| Running together | Speech-to-text step | Worst lag | Text-to-speech frame | LLM |
|---|---|---|---|---|
| Speech-to-text alone | 56 ms | 0.3 s | | |
| Text-to-speech alone | | | 54 ms (1.48x) | |
| LLM alone | | | | 65 tok/s |
| Speech-to-text + LLM decoding | 88 ms | 3.3 s | | 56 tok/s |
| Speech-to-text + text-to-speech | 65 ms | 0.5 s | 73 ms (1.10x) | |
| All three | 107 ms | 9.4 s | 121 ms (0.66x) | 45 tok/s |

The LLM decodes without pause for the whole 20 s, which a short spoken reply
would not do. Speech-to-text here runs its codec inline; `moshi/01` shows that
threading it helps. A running speech-to-text process does not shorten the LLM's
first token after 5 s idle (57 to 63 ms, against 23 to 59 ms alone).

## D6. Screen context and actions

`screen/01`, with an Electron app (Claude) in front and 16 apps open:

| What is collected | Time | Tokens |
|---|---|---|
| `osascript` start-up alone | 39 ms | |
| App and window title | 231 ms | |
| App, window title and open apps | 434 ms | 49 |
| Tree, depth 3 (4 elements) | 431 ms | 82 with positions, 24 without |
| Tree, depth 10 (9 elements) | 749 ms | 167 with positions, 39 without |

Electron apps expose almost no tree (an earlier run with Cursor in front gave 19
elements at depth 10). Native apps returned no readable window from the Space
the frontmost app was on, so no native tree was measured: run the script with a
delay and a native app in front.

Replies seen from Qwen3-4B during these runs, not scored: it put the action tag
before the spoken sentence although the prompt asks for the sentence first, and
it invented the address `https://mlx.ai/docs`.

## D4. Background model

`inkling_vlm/01`: Inkling 2 Mini, 3-bit MLX build (`netprojects/Inkling-2-Mini-MLX-3bit`),
through `mlx-vlm`, prefilled 128 tokens at a time, reasoning effort "none".
14.1 GB in memory, peak 14.8 GB.

| Case | Prompt tokens | First token | Decoding | Whole reply | Result |
|---|---|---|---|---|---|
| Plain question (first call) | 23 | 21.8 s | 19 tok/s | 27 s | correct |
| Needs a tool | 379 | 2.9 s | 23 tok/s | 8 s | `open_url` with `https://ml-explore.github.io/mlx/` |
| Needs no tool, tools offered | 382 | 2.0 s | 25 tok/s | 4 s | answers "Cursor", no tool call |
| Question about the architecture figure | 435 | 2.9 s | 24 tok/s | 6 s | "Listen, Think, Speak" |

The first call after loading is slow. The model writes a thinking block of 30 to
60 tokens before every answer even at effort "none". Its tool calls use Inkling's
own format, not the `<action>` tag. One prompt per case: this shows it works, not
how often.

## What went wrong during these runs

- The Mac slept when the lid was closed, which stalled two runs and broke one
  download. The affected runs were repeated.
- Another session ran a 17 GB model at the same time as the first text-to-speech
  measurement. That measurement was discarded and repeated.
- Moshi keeps its context on the model object between runs, which contaminated
  the first versions of `moshi/01` and `moshi/02`. `reset_context` in
  `moshi/common.py` fixes it, and both were repeated.
- `experiments/inkling/pyproject.toml` and `uv.lock` were overwritten by mistake
  on 23 November, then restored: `pyproject.toml` exactly, from the other
  session's history; `uv.lock` by resolving again, so transitive versions may
  differ from the original.

## Downloads

About 25.5 GB in the Hugging Face cache: Moshi 4-bit (4.8 GB), Kyutai
speech-to-text (2.2 GB), Kyutai text-to-speech (3.8 GB) and Inkling 2 Mini 3-bit
(14.7 GB). Test audio is in `results/audio/` (5 MB).
