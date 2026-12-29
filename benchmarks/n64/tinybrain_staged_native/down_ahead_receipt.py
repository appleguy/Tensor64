"""TBDH and TBDG both post gate/up. Only TBDH posts down. Stream after TBAH."""
import re

try:
    from tinybrain_ahead_log import FIELDS, reconcile, validate as gate_ahead
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    gate = run_path(str(Path(__file__).with_name("ahead_receipt.py")))
    FIELDS, reconcile, gate_ahead = gate["FIELDS"], gate["reconcile"], gate["validate"]


DOWN = re.compile("DOWN" + "".join(f",{key}=([0-9]+)" for key in FIELDS))


def validate(lines, *, physical=True, active=None):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if not physical or not rows:
        raise ValueError("DOWN requires physical receipts")
    if active is None:
        active = rows[0].startswith("TBDH,")
    tag, build = ("TBDH", "tbdh28") if active else ("TBDG", "tbdg28")
    if (not rows[0].startswith(f"{tag},MEDIA,build={build},")
            or any(not row.startswith(tag + ",") for row in rows)):
        raise ValueError("DOWN guest or build mismatch")
    end = len(rows) - 3
    first = next((j for j, row in enumerate(rows) if row.startswith(tag + ",DOWN,")), -1)
    if (not 0 < first < end or not rows[first-1].startswith(tag + ",AHEAD,")
            or not rows[end].startswith(tag + ",IDS,")):
        raise ValueError("DOWN rows required between AHEAD and IDS")
    base = ["TBAH," + row[5:] for row in rows[:first] + rows[end:]]
    base[0] = base[0].replace(f"build={build},", "build=tbah28,", 1)
    result = gate_ahead(base, active=True)
    if end-first != len(result["phases"])-1:
        raise ValueError("DOWN phase count mismatch")
    for p, row in zip(result["phases"][1:], rows[first:end]):
        m = DOWN.fullmatch(row[5:])
        if not m:
            raise ValueError("malformed DOWN row")
        reconcile(p, dict(zip(FIELDS, map(int, m.groups()))), active, down=True)
    result["media"]["build"] = build
    result["terminal"] = rows[-1]
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
