"""TBPH vs TBPG hot head PI. Both inherit active gate/up and down. Stream after TBDH."""
import re

try:
    from tinybrain_down_ahead_log import validate as down
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    down = run_path(str(Path(__file__).with_name("down_ahead_receipt.py")))["validate"]


FIELDS = ("i", "reads", "ahead", "slot0", "slot1", "bytes", "tail", "busy",
          "issue", "span", "wait", "project", "busy_window")
HEADPI = re.compile("HEADPI" + "".join(f",{key}=([0-9]+)" for key in FIELDS))


def _check(p, a, active):
    if a["i"] != p["i"]:
        raise ValueError("HEADPI phase order")
    if p["i"] == 1:
        if any(a[k] for k in FIELDS[1:]):
            raise ValueError("HEADPI cannot use the cold prefill")
        return
    op = p["operators"]["head"]
    if (a["reads"] != 308 or a["ahead"] != (307 if active else 0)
            or (a["slot0"], a["slot1"], a["tail"]) != (154, 154, 1)
            or a["bytes"] != 307*65536+45568 or a["busy"] > a["reads"]
            or op["reads"] != a["reads"] or op["chunks"] != a["reads"]
            or op["sectors"]*512 != a["bytes"] or op["sd"] or op["copy"]
            or p["resident"]["hit_bytes"] != a["bytes"]):
        raise ValueError("HEADPI demand, residency or slot mismatch")
    # span is issue to observed idle. PI rail charges only launch and wait.
    # The first packet has no predecessor even in the active arm.
    window = a["busy_window"]
    if (not 0 < a["wait"] < op["pi"] <= a["span"] <= op["wall"]
            or not 0 < a["project"] <= op["wall"] - op["reader"]
            or not a["issue"] or a["issue"]+a["wait"]+a["project"] > op["wall"]
            or window >= a["project"] or window > a["span"]-op["pi"]
            or (window and (not active or not a["busy"]))
            or (active and a["busy"] > 1 and not window)
            or (not active and a["span"]+a["project"] > op["wall"])):
        raise ValueError("HEADPI interval or busy-window mismatch")


def validate(lines, *, physical=True, active=None):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if not physical or not rows:
        raise ValueError("HEADPI requires physical receipts")
    if active is None:
        active = rows[0].startswith("TBPH,")
    tag, build = ("TBPH", "tbph28") if active else ("TBPG", "tbpg28")
    if (not rows[0].startswith(f"{tag},MEDIA,build={build},")
            or any(not row.startswith(tag + ",") for row in rows)):
        raise ValueError("HEADPI guest or build mismatch")
    end = len(rows)-3
    first = next((i for i, row in enumerate(rows) if row.startswith(tag + ",HEADPI,")), -1)
    if (not 0 < first < end or not rows[first-1].startswith(tag + ",DOWN,")
            or not rows[end].startswith(tag + ",IDS,")):
        raise ValueError("HEADPI rows required between DOWN and IDS")
    base = ["TBDH," + row[5:] for row in rows[:first] + rows[end:]]
    base[0] = base[0].replace(f"build={build},", "build=tbdh28,", 1)
    result = down(base, active=True)
    if end-first != len(result["phases"])-1:
        raise ValueError("HEADPI phase count mismatch")
    for p, row in zip(result["phases"][1:], rows[first:end]):
        match = HEADPI.fullmatch(row[5:])
        if not match:
            raise ValueError("malformed HEADPI row")
        a = dict(zip(FIELDS, map(int, match.groups())))
        _check(p, a, active)
        p["head_pi"] = a
    result["media"]["build"] = build
    result["terminal"] = rows[-1]
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
