"""Ordinary gate/up staging on two cart pages, one packed RDRAM landing."""
import re

try:
    from tinybrain_joint_attention_log import validate_attention
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    validate_attention = run_path(str(Path(__file__).with_name("joint_attention_receipt.py")))["validate_attention"]


FIELDS = ("i", "a", "b", "before", "after")
PAGES = re.compile("PAGES" + "".join(f",{key}=([0-9]+)" for key in FIELDS))


def validate(lines, *, physical=True, active, timed=False):
    tag, build = ("TBJY", "tbjy29") if active else ("TBJW", "tbjw29")
    if timed:
        tag, build = ("TBY2", "tby229") if active else ("TBW2", "tbw229")
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    first = next((i for i, s in enumerate(rows) if s.startswith(f"{tag},PAGES,")), -1)
    end = len(rows) - 3
    if (not 0 < first < end or not rows[first-1].startswith(f"{tag},ATPI,")
            or not rows[end].startswith(f"{tag},IDS,")):
        raise ValueError(f"{tag} needs PAGES between ATPI and IDS")
    # Both arms keep the early resident attention schedule, including all
    # matrix boundaries. The selector changes only the bypass gate/up post.
    result = validate_attention(rows[:first]+rows[end:], physical=physical,
                                active=True, tag=tag, build=build)
    phases = result["phases"][1:]
    if end-first != len(phases):
        raise ValueError(f"{tag} missing or extra PAGES phase")
    for phase, row in zip(phases, rows[first:end]):
        match = PAGES.fullmatch(row[5:]) if row.startswith(tag+",") else None
        if not match:
            raise ValueError(f"{tag} malformed PAGES")
        # The inherited WAVE/EXP/JOINT checks establish 28 reads per bypass
        # expert. Only its 16 gate/up reads alternate pages. The first is
        # cold, and both arms keep all 11 down posts after PI restore.
        batches = phase["resident_expert"]["bypass"] // 28
        before = 15*batches if active else 0
        expected = (phase["i"], 8*batches, 8*batches, before, 15*batches-before)
        values = tuple(map(int, match.groups()))
        if values != expected:
            raise ValueError(f"{tag} phase {phase['i']} page or submit order mismatch")
        phase["pages"] = dict(zip(FIELDS, values))
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
