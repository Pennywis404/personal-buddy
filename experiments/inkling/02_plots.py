"""Figures for the Inkling cache experiments, saved to experiments/inkling/figures/.

  cache_layout.png      the 48 layer visits and what each one stores
  rewind_correctness.png  restore vs a naive trim, from inkling/00
  turn_ttft.png         time to first token per kind of turn, from inkling/01
  cold_prefill.png      cold prefill time vs prompt length, from inkling/01

Run from experiments/inkling:
    uv run python 02_plots.py
"""

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
FIGURES = HERE / "figures"

SLIDING, FULL, CONV, STOCK, CHECKPOINT = "#9cc3e6", "#1f4e79", "#e07b39", "#b0b0b0", "#2e8b57"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def read(name):
    path = RESULTS / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def model_config():
    pattern = str(Path.home() / ".cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit"
                  / "snapshots/*/config.json")
    return json.load(open(glob.glob(pattern)[0]))["text_config"]


def cache_layout():
    t = model_config()
    loop = t["loop_config"]
    core = range(loop["core_start"], loop["core_end"])
    local = set(t["local_layer_ids"])
    n = t["num_hidden_layers"]
    groups = [("prelude", list(range(core.start)))]
    groups += [(f"loop pass {p + 1}", list(core)) for p in range(loop["num_passes"])]
    groups += [("final", list(range(core.stop, n)))]

    fig, ax = plt.subplots(figsize=(13, 3.4))
    x = 0
    for name, layers in groups:
        start = x
        for layer in layers:
            color = SLIDING if layer in local else FULL
            ax.add_patch(Rectangle((x, 1.0), 0.9, 1.0, color=color))
            ax.add_patch(Rectangle((x, 0.55), 0.9, 0.3, color=CONV))
            ax.text(x + 0.45, 1.5, str(layer), ha="center", va="center", fontsize=7,
                    color="white" if layer not in local else "#1f3b57")
            x += 1
        ax.text((start + x - 0.1) / 2, 2.3, name, ha="center", fontsize=10)
        ax.plot([start, x - 0.1], [2.15, 2.15], color="#555", lw=1)
        x += 0.6
    visits = sum(len(layers) for _, layers in groups)
    full = sum(1 for _, layers in groups for layer in layers if layer not in local)
    ax.set_xlim(-0.5, x)
    ax.set_ylim(0.2, 2.8)
    ax.axis("off")
    ax.set_title(f"Inkling 2 Mini keeps {visits} caches per conversation "
                 f"({n} layers, the middle {len(core)} run {loop['num_passes']} times)",
                 fontsize=13, loc="left")
    ax.legend(handles=[
        Patch(color=SLIDING, label=f"sliding-window keys/values ({visits - full}): "
                                   f"{t['sliding_window_size']:,} tokens, can't trim once wrapped"),
        Patch(color=FULL, label=f"full keys/values ({full}): trimmable"),
        Patch(color=CONV, label=f"4 short-convolution states each ({visits * 4}): never trimmable"),
    ], loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, fontsize=9.5)
    fig.savefig(FIGURES / "cache_layout.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def rewind_correctness():
    rows = [r for r in read("inkling_00_rewind_correctness_cpu") if r.get("part") == "case"]
    if not rows:
        return
    cases = sorted({(r["prefix_len"], r["branch_len"], r["decode_steps"]) for r in rows})
    methods = [("restore", "restore a checkpoint", CHECKPOINT),
               ("trim_kv_only", "trim keys/values, keep convolution state", "#c0392b")]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    width = 0.38
    for i, (method, label, color) in enumerate(methods):
        values = [next(r["argmax_agreement_vs_cold"] * 100 for r in rows if r["method"] == method
                       and (r["prefix_len"], r["branch_len"], r["decode_steps"]) == c) for c in cases]
        ax.bar([j + (i - 0.5) * width for j in range(len(cases))], values, width, label=label, color=color)
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels([f"keep {p}\nrewrite {b}" + ("\nwrapped" if p >= 8 else "")
                        for p, b, _ in cases], fontsize=8.5)
    ax.set_ylabel("next token = cold prefill (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Rewinding the looped cache: a checkpoint matches a cold prefill, a trim does not",
                 loc="left", fontsize=12, pad=28)
    ax.text(0, 1.03, "tiny looped test model from the PR, 8-token window, CPU", transform=ax.transAxes,
            fontsize=9, color="#555")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.savefig(FIGURES / "rewind_correctness.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def turn_ttft():
    rows = [r for r in read("inkling_01_turn_rewind") if r.get("part") == "turn"]
    if not rows:
        return
    kinds = ["append", "edit", "interrupt"]
    histories = sorted({r["history_tokens"] for r in rows})
    fig, axes = plt.subplots(1, len(kinds), figsize=(13, 4), sharey=True)
    for ax, kind in zip(axes, kinds):
        for i, (mode, color) in enumerate((("stock", STOCK), ("checkpoint", CHECKPOINT))):
            values = [next((r["ttft_ms"] / 1000 for r in rows if r["kind"] == kind
                            and r["mode"] == mode and r["history_tokens"] == h), 0) for h in histories]
            xs = [j + (i - 0.5) * 0.38 for j in range(len(histories))]
            bars = ax.bar(xs, values, 0.38, color=color,
                          label="mlx-lm today" if mode == "stock" else "with checkpoints")
            for b, v in zip(bars, values):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(histories)))
        ax.set_xticklabels([f"{h:,}" for h in histories])
        ax.set_xlabel("conversation length (tokens)")
        ax.set_title({"append": "new turn", "edit": "last message edited",
                      "interrupt": "reply interrupted"}[kind])
    axes[0].set_ylabel("time to first token (s)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Inkling 2 Mini on a 24 GB M5 Pro: what each kind of turn costs",
                 x=0.01, ha="left", fontsize=13)
    fig.savefig(FIGURES / "turn_ttft.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def cold_prefill():
    rows = [r for r in read("inkling_01_turn_rewind") if r.get("part") == "cold_prefill"]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["tokens"] for r in rows], [r["ttft_ms"] / 1000 for r in rows], "o-", color=FULL)
    for r in rows:
        ax.annotate(f"{r['ttft_ms'] / 1000:.1f} s", (r["tokens"], r["ttft_ms"] / 1000),
                    textcoords="offset points", xytext=(4, 6), fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([r["tokens"] for r in rows])
    ax.set_xticklabels([f"{r['tokens']:,}" for r in rows])
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("cold prefill (s)")
    ax.set_title("What every cache miss costs", loc="left")
    fig.savefig(FIGURES / "cold_prefill.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    for make in (cache_layout, rewind_correctness, turn_ttft, cold_prefill):
        make()
    print("\n".join(str(p) for p in sorted(FIGURES.glob("*.png"))))


if __name__ == "__main__":
    main()
