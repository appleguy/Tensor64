"""TBAH/TBAS one-landing receipts. Stream after the fixed-slot decoder."""
import re

try:
    from tinybrain_fixed_slots_log import validate as fixed
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    fixed = run_path(str(Path(__file__).with_name("fixed_slots_receipt.py")))["validate"]


FIELDS = ("i", "cold", "hit", "fill", "tail", "serial", "submit", "claim", "release",
          "busy", "ready", "issue", "project", "sample", "busy_window", "wait", "window")
AHEAD = re.compile("AHEAD" + "".join(f",{key}=([0-9]+)" for key in FIELDS))


def reconcile(p, a, active, *, down=False):
    # EXP includes both groups. Each has its own cold start and tail.
    bands = 12 if down else 16
    transitions = bands - 1
    label = "DOWN" if down else "AHEAD"
    exp, mix = p["resident_expert"], p["mix"]
    eligible = exp["bypass"] // 28 * transitions
    posts = eligible if active else 0
    expected = dict(i=p["i"], cold=mix["batches"], tail=mix["batches"],
                    hit=exp["hits"] // 28 * transitions, fill=exp["fills"] // 28 * transitions,
                    serial=eligible-posts, submit=posts, claim=posts, release=bands*mix["batches"])
    if any(a[k] != v for k, v in expected.items()) or a["busy"] + a["ready"] != posts:
        raise ValueError(f"{label} demand, release or completion mismatch")

    # Issue, project and sample lie outside the reader. Window is a subset
    # of project. The join wait is already in both operator SD and phase RAIL.
    op = p["operators"]["down" if down else "gate"]
    if (a["project"] == 0 or a["window"] >= a["project"]
            or a["busy_window"] > a["window"]
            or bool(a["busy_window"]) != bool(a["busy"])
            or bool(a["window"] - a["busy_window"]) != bool(a["ready"])
            or any(bool(a[k]) != bool(posts) for k in ("issue", "sample", "wait"))
            or a["wait"] > op["sd"]
            or a["issue"] + a["sample"] + a["project"] > op["wall"] - op["reader"]):
        raise ValueError(f"{label} clock nesting or observation mismatch")
    p["down_ahead" if down else "ahead"] = a


def validate(lines, *, physical=True, active=None):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if not physical or not rows:
        raise ValueError("AHEAD requires physical receipts")
    if active is None:
        active = rows[0].startswith("TBAH,")
    tag, build = ("TBAH", "tbah28") if active else ("TBAS", "tbas28")
    if (not rows[0].startswith(f"{tag},MEDIA,build={build},")
            or any(not row.startswith(tag + ",") for row in rows)):
        raise ValueError("AHEAD guest or build mismatch")
    end = len(rows) - 3
    first = next((j for j, row in enumerate(rows) if row.startswith(tag + ",AHEAD,")), -1)
    if (not 0 < first < end or not rows[first-1].startswith(tag + ",WAVE,")
            or not rows[end].startswith(tag + ",IDS,")):
        raise ValueError("AHEAD rows required between WAVE and IDS")
    base = ["TBLF," + row[5:] for row in rows[:first] + rows[end:]]
    base[0] = base[0].replace(f"build={build},", "build=tblf28,", 1)
    result = fixed(base)
    if end-first != len(result["phases"])-1:
        raise ValueError("AHEAD phase count mismatch")
    for p, row in zip(result["phases"][1:], rows[first:end]):
        m = AHEAD.fullmatch(row[5:])
        if not m:
            raise ValueError("malformed AHEAD row")
        reconcile(p, dict(zip(FIELDS, map(int, m.groups()))), active)
    result["media"]["build"] = build
    result["terminal"] = rows[-1]
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
