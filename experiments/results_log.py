"""Result log shared by every experiment.

Standard library only, so it can be imported from both environments (the
project root and experiments/moshi).
"""

import json
import re
import subprocess
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def power_state():
    """Power source and energy mode. On battery this Mac switches to low power
    mode and everything runs slower, so timings must be read with this in mind.
    powermode: 0 automatic, 1 low power, 2 high power."""
    battery = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    settings = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
    mode = re.search(r"powermode\s+(\d)", settings)
    percent = re.search(r"(\d+)%", battery)
    return {
        "power_source": "battery" if "Battery Power" in battery else "ac",
        "powermode": int(mode.group(1)) if mode else None,
        "battery_percent": int(percent.group(1)) if percent else None,
    }


class ResultLog:
    """Write one JSON object per line to experiments/results/<name>.jsonl.

    The first line records the power state the timings were measured under.
    """

    def __init__(self, name):
        RESULTS_DIR.mkdir(exist_ok=True)
        self.path = RESULTS_DIR / f"{name}.jsonl"
        self.path.write_text("")
        state = power_state()
        print(f"power: {state['power_source']}, powermode {state['powermode']}, "
              f"battery {state['battery_percent']}%")
        self.write(part="power", **state)

    def write(self, **record):
        with self.path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
