"""Experiment screen/01 (decision D6): what does a screen description cost, in time and tokens?

The screen is read through the macOS accessibility API (System Events), with
no image:

  light   frontmost app, window title, open apps
  tree    plus the tree of elements in the largest window (role, name, value,
          position, size), limited in depth and in number of elements

It measures the collection time and the token count (with the interaction
model's tokenizer) for the frontmost app and for a few native apps that are
already open, in several text formats.

macOS asks for the Accessibility permission for the app that launches this
script (Cursor or Terminal). Without it the collection fails and the script
says so.

Electron apps such as Cursor expose very few elements. To measure a native
app, pass a delay and bring that app to the front while the script waits.

Run from the project root:
    uv run python experiments/screen/01_collect.py [delay in seconds]
"""

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from results_log import ResultLog  # noqa: E402

MODEL_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
MAX_NODES = 300
DEPTHS = [3, 6, 10]
# Native apps with little personal content, measured if they have a readable window.
NATIVE_APPS = ["Calculator", "Finder", "System Settings", "Activity Monitor"]

# JXA script. Arguments: depth, maximum number of elements, app name ("" for
# the frontmost one), "1" to list the open apps.
JXA = r"""
function run(argv) {
  const maxDepth = parseInt(argv[0]), maxNodes = parseInt(argv[1]);
  const se = Application("System Events");
  const get = f => { try { return f(); } catch (e) { return null; } };
  const proc = argv[2] ? se.applicationProcesses.byName(argv[2])
                       : se.applicationProcesses.whose({frontmost: true})[0];
  const out = {app: proc.name(), window: null, open_apps: null, tree: null, nodes: 0};
  if (argv[3] === "1")
    out.open_apps = se.applicationProcesses.whose({backgroundOnly: false}).name();
  // The first window is not always the right one: take the largest.
  let win = null, best = -1;
  for (const w of get(() => proc.windows()) || []) {
    const s = get(() => w.size());
    if (s && s[0] * s[1] > best) { best = s[0] * s[1]; win = w; }
  }
  if (win) out.window = get(() => win.name());
  function walk(el, depth) {
    if (out.nodes >= maxNodes) return null;
    out.nodes++;
    const node = {
      role: get(() => el.role()),
      name: get(() => el.title()) || get(() => el.description()),
      value: get(() => el.value()),
      pos: get(() => el.position()),
      size: get(() => el.size()),
    };
    if (depth < maxDepth) {
      node.children = [];
      for (const kid of get(() => el.uiElements()) || []) {
        const child = walk(kid, depth + 1);
        if (child) node.children.push(child);
      }
    }
    return node;
  }
  if (win && maxDepth > 0) out.tree = walk(win, 0);
  return JSON.stringify(out);
}
"""


def osascript(*args):
    start = time.perf_counter()
    proc = subprocess.run(["osascript", "-l", "JavaScript", *args],
                          capture_output=True, text=True, timeout=180)
    ms = (time.perf_counter() - start) * 1000
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip())
    return proc.stdout, ms


def collect(depth, app="", open_apps=True):
    """Return (data, milliseconds). Raises RuntimeError if macOS denies access."""
    out, ms = osascript("-e", JXA, str(depth), str(MAX_NODES), app, "1" if open_apps else "0")
    return json.loads(out), ms


def short(value, limit=60):
    """An element's value can be a whole document's text: cut it."""
    if value is None or isinstance(value, (list, dict)):
        return None
    text = str(value).replace("\n", " ").strip()
    return (text[:limit] + ("…" if len(text) > limit else "")) or None


def light_text(data):
    lines = [f"App: {data['app']}", f"Window: {data['window']}"]
    if data["open_apps"]:
        lines.append(f"Open apps: {', '.join(data['open_apps'])}")
    return "\n".join(lines)


def tree_lines(node, depth=0, positions=True):
    """One line per element: role, name, value and, if asked, position and size."""
    parts = [(node["role"] or "?").removeprefix("AX")]
    if short(node["name"]):
        parts.append(f"\"{short(node['name'])}\"")
    if short(node["value"]):
        parts.append(f"[{short(node['value'])}]")
    if positions and node["pos"] and node["size"]:
        parts.append(f"@{node['pos'][0]},{node['pos'][1]} {node['size'][0]}x{node['size'][1]}")
    lines = ["  " * depth + " ".join(parts)]
    for child in node.get("children", []):
        lines += tree_lines(child, depth + 1, positions)
    return lines


def named_only(node):
    """Keep only the elements that carry a name or a value, and their parents."""
    kids = [k for k in (named_only(c) for c in node.get("children", [])) if k]
    if short(node["name"]) or short(node["value"]) or kids:
        return {**node, "children": kids}
    return None


def median_ms(fn, repeats=3):
    return round(statistics.median(fn()[1] for _ in range(repeats)))


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    if len(sys.argv) > 1:
        print(f"bring the app to measure to the front ({sys.argv[1]} s)...")
        time.sleep(float(sys.argv[1]))

    log = ResultLog("screen_01_collect")
    try:
        data, _ = collect(0)
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"could not read the screen: {error}")
        print("Allow the app that launches this script in System Settings > "
              "Privacy & Security > Accessibility, then run it again.")
        log.write(part="light", error=str(error))
        sys.exit(1)

    # 1. The light variant, and where its collection time goes.
    print("=== light variant ===")
    steps = {
        "osascript alone (start-up)": lambda: osascript("-e", "1"),
        "app + window": lambda: collect(0, open_apps=False),
        "app + window + open apps": lambda: collect(0),
    }
    for label, fn in steps.items():
        ms = median_ms(fn)
        print(f"{label:<28} {ms:>5} ms")
        log.write(part="light_timing", step=label, median_ms=ms)
    text = light_text(data)
    print(f"text sent to the model: {count(text)} tokens, {len(data['open_apps'])} open apps")
    log.write(part="light", tokens=count(text), open_apps=len(data["open_apps"]))

    # 2. The accessibility tree: the frontmost app, then native apps.
    print("\n=== accessibility tree ===")
    print("tokens by format: with positions / without positions / JSON / named elements only")
    print(f"{'app':<18} depth  elements  collect_ms  with_pos  no_pos    JSON   named")
    targets = [("", data["app"])] + [(a, a) for a in NATIVE_APPS if a in data["open_apps"]]
    sample = None
    for target, label in targets:
        for depth in DEPTHS:
            try:
                tree_data, ms = collect(depth, app=target, open_apps=False)
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                print(f"{label:<18} {depth:>5}  failed: {str(error)[:60]}")
                log.write(part="tree", app=label, depth=depth, error=str(error))
                continue
            tree = tree_data["tree"]
            if not tree:
                print(f"{label:<18} {depth:>5}  no readable window")
                log.write(part="tree", app=label, depth=depth, error="no readable window")
                continue
            head = light_text(tree_data) + "\n"
            named = named_only(tree)
            tokens = {
                "with_positions": count(head + "\n".join(tree_lines(tree))),
                "without_positions": count(head + "\n".join(tree_lines(tree, positions=False))),
                "json": count(head + json.dumps(tree, ensure_ascii=False, separators=(",", ":"))),
                "named_only": count(head + "\n".join(tree_lines(named))) if named else 0,
            }
            capped = "+" if tree_data["nodes"] >= MAX_NODES else " "
            print(f"{label:<18} {depth:>5}  {tree_data['nodes']:>7}{capped}  {ms:>10.0f}  "
                  f"{tokens['with_positions']:>8}  {tokens['without_positions']:>6}  "
                  f"{tokens['json']:>6}  {tokens['named_only']:>6}")
            log.write(part="tree", app=label, depth=depth, nodes=tree_data["nodes"],
                      capped=tree_data["nodes"] >= MAX_NODES, collect_ms=round(ms), tokens=tokens)
            if label == "Calculator" and depth == 6 and named:
                sample = tree_lines(named)[:14]
    print(f"(+ : tree cut at {MAX_NODES} elements)")

    if sample:
        print("\n--- sample: Calculator, depth 6, named elements ---")
        print("\n".join(sample))
    print(f"\nraw records: {log.path}")


if __name__ == "__main__":
    main()
