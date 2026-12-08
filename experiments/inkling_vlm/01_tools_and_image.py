"""Experiment inkling_vlm/01 (decision D4): Inkling 2 Mini as the background model.

The background model does the slow work the small interaction model is weak
at: choosing a tool and reading the screen as an image. This loads the 3-bit
MLX build made for 24 GB Macs through mlx-vlm and measures, for each prompt,
the time to first token, the decoding speed and the peak memory:

  plain      a short question, no tools
  tool       a request that needs one of the buddy's three actions
  no_tool    a question that needs no action, with the same tools offered
  image      a question about the project's architecture figure

Settings follow the model card for a 24 GB Mac: prompts are prefilled 128
tokens at a time and the speculative-decoding draft is not loaded. Reasoning
effort is "none", but the card warns the model may still think at length.

The model needs about 15 GB of memory, so the script refuses to start while
another experiment of this project is running.

Run from experiments/inkling_vlm:
    uv run python 01_tools_and_image.py
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load, stream_generate
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from results_log import RESULTS_DIR, ResultLog  # noqa: E402

MODEL_ID = "netprojects/Inkling-2-Mini-MLX-3bit"
PREFILL_STEP = 128
FIGURE = HERE.parents[1] / "figures" / "architecture.jpg"

SYSTEM = ("You are the background worker of Buddy, a voice assistant on the user's Mac. "
          "Use a tool when the request needs an action. Otherwise answer in one short sentence.")
SCREEN = "App: Cursor\nWindow: 01_tools_and_image.py - personal-buddy\nOpen apps: Cursor, Safari, Terminal"


def tool(name, description, parameter, parameter_description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": [parameter],
                       "properties": {parameter: {"type": "string", "description": parameter_description}}},
    }}


TOOLS = [
    tool("open_app", "Open an application by name.", "app", "Application name, for example Safari"),
    tool("switch_app", "Bring an already open application to the front.", "app", "Application name"),
    tool("open_url", "Open an http or https address in the default browser.", "url", "The address to open"),
]


def other_experiments():
    """Other Python processes of this project's experiments, as `pgrep` lines."""
    listing = subprocess.run(["pgrep", "-fl", HERE.parents[1].name],
                             capture_output=True, text=True).stdout
    mine = {str(os.getpid()), str(os.getppid())}
    return [line for line in listing.splitlines()
            if "python" in line and line.split()[0] not in mine and Path(__file__).name not in line]


def run(model, processor, prompt, image=None, max_tokens=300):
    mx.reset_peak_memory()
    text, first, last = "", None, None
    start = time.perf_counter()
    for chunk in stream_generate(model, processor, prompt, image=image, max_tokens=max_tokens,
                                 temperature=0.0, prefill_step_size=PREFILL_STEP):
        if first is None:
            first = time.perf_counter() - start
        text += chunk.text
        last = chunk
    return {
        "prompt_tokens": last.prompt_tokens,
        "ttft_ms": round(first * 1000),
        "prefill_tps": round(last.prompt_tps, 1),
        "gen_tokens": last.generation_tokens,
        "gen_tps": round(last.generation_tps, 1),
        "peak_memory_gb": round(last.peak_memory, 2),
        "total_s": round(time.perf_counter() - start, 1),
        "text": text,
    }


def main():
    running = other_experiments()
    if running:
        print("another experiment is running; not loading a 15 GB model next to it:")
        print("\n".join(running))
        sys.exit(1)

    log = ResultLog("inkling_vlm_01_tools_and_image")
    start = time.perf_counter()
    model, processor = load(MODEL_ID)
    load_s = round(time.perf_counter() - start, 1)
    chat = lambda prompt, **kw: apply_chat_template(processor, model.config, prompt,
                                                    reasoning_effort="none", **kw)

    with_screen = lambda request: [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"[screen]\n{SCREEN}\n[/screen]\n{request}"},
    ]
    small = RESULTS_DIR / "inkling_vlm_01_figure.jpg"
    Image.open(FIGURE).resize((1100, 540)).save(small)

    cases = {
        "plain": (chat("Explain in one sentence what a KV cache is."), None, None),
        "tool": (chat(with_screen("Open the MLX documentation website."), tools=TOOLS), None, "open_url"),
        "no_tool": (chat(with_screen("Which app is in front of me right now?"), tools=TOOLS), None, "Cursor"),
        "image": (chat("This is a diagram. Which three boxes are inside the panel titled "
                       "'Interaction model'? Reply with the three names only.", num_images=1),
                  [str(small)], "Listen Think Speak"),
    }
    print("case     prompt_tok  ttft_ms  prefill_tps  gen_tok  gen_tps  peak_gb  expected_found")
    for name, (prompt, image, expected) in cases.items():
        m = run(model, processor, prompt, image=image)
        found = None if expected is None else all(w.lower() in m["text"].lower() for w in expected.split())
        print(f"{name:<8} {m['prompt_tokens']:>10}  {m['ttft_ms']:>7}  {m['prefill_tps']:>11}  "
              f"{m['gen_tokens']:>7}  {m['gen_tps']:>7}  {m['peak_memory_gb']:>7}  {found}")
        print(f"  reply: {m['text']!r}")
        log.write(part=name, expected=expected, expected_found=found, **m)

    active = round(mx.get_active_memory() / 1e9, 2)
    print(f"\nloaded {MODEL_ID} in {load_s} s (includes any download); memory in use {active} GB")
    log.write(part="load", model=MODEL_ID, load_s=load_s, active_memory_gb=active,
              prefill_step_size=PREFILL_STEP)
    print(f"raw records: {log.path}")


if __name__ == "__main__":
    main()
