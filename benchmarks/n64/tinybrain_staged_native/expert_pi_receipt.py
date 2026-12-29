"""Resident-only expert PI joins on the TBJA placement and attention schedule."""
import re

try:
    from tinybrain_joint_attention_log import validate_attention
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    validate_attention = run_path(str(Path(__file__).with_name("joint_attention_receipt.py")))["validate_attention"]


FIELDS = ("i", "pi", "overlap", "join", "use", "release", "slot0", "slot1",
          "bytes", "gate", "down_q4", "down_half")
ROW = re.compile("XPI" + "".join(f",{key}=([0-9]+)" for key in FIELDS))


def validate(lines, *, physical=True, active=True):
    tag = "TBXE" if active else "TBXR"
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    start = next((j for j,r in enumerate(rows) if r.startswith(tag+",XPI,")), -1)
    end = len(rows)-3
    if not 0 < start < end or not rows[start-1].startswith(tag+",ATPI,"):
        raise ValueError(f"{tag} needs XPI between ATPI and IDS")
    result = validate_attention(rows[:start]+rows[end:], physical=physical,
                                active=True, tag=tag, build=tag.lower()+"29")
    phases = result["phases"][1:]
    if end-start != len(phases):
        raise ValueError(f"{tag} missing or extra XPI phase")
    for p, row in zip(phases, rows[start:end]):
        match = ROW.fullmatch(row[5:]) if row.startswith(tag+",") else None
        if not match:
            raise ValueError(f"{tag} malformed XPI")
        exp = p["resident_expert"]
        # Only previously published slots participate. G/U and down restart
        # independently at landing zero, hence 15 + 11 possible early edges.
        hits = [mask.bit_count() for mask in exp["hit"]]
        n = sum(hits)
        half = sum(hits[l] for l in (0,3,6,9,10,11))
        count = 28*n
        expected = (p["i"], count, 26*n if active else 0, count, count, count,
                    14*n, 14*n, exp["hit_bytes"], 16*n, 12*(n-half), 12*half)
        if count != exp["hits"] or tuple(map(int, match.groups())) != expected:
            raise ValueError(f"{tag} phase {p['i']} resident PI mismatch")
        p["xpi"] = dict(zip(FIELDS, expected))
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
