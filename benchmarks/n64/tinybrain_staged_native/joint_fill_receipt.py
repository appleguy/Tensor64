"""TBJF and TBJE keep TBJC's choices and vary only the replacement schedule."""
import re

try:
    from tinybrain_joint_carry_log import EXCHANGE, PLACE_PIN
    from tinybrain_joint_placement_log import validate_placed
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    carry = run_path(str(Path(__file__).with_name("joint_carry_receipt.py")))
    EXCHANGE, PLACE_PIN = carry["EXCHANGE"], carry["PLACE_PIN"]
    validate_placed = carry["validate_placed"]


FIELDS = ("i", "groups", "submit", "ready", "claim")
FILL = re.compile("FILL" + "".join(f",{field}=([0-9]+)" for field in FIELDS))


def validate(lines, *, physical=True, active=True):
    tag, build = ("TBJF", "tbjf29") if active else ("TBJE", "tbje29")
    return validate_fill(lines, physical=physical, active=active, tag=tag, build=build,
                         prompt=23, exchange=EXCHANGE)


def validate_fill(lines, *, physical, active, tag, build, prompt, exchange):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if (not physical or not rows or not rows[0].startswith(f"{tag},MEDIA,build={build},")
            or any(not row.startswith(tag+",") for row in rows)):
        raise ValueError(f"{tag} requires the matching physical fill guest")
    first = next((i for i, row in enumerate(rows) if row.startswith(f"{tag},FILL,")), -1)
    end = len(rows)-3
    if (not 0 < first < end or not rows[first-1].startswith(f"{tag},JOINT,")
            or not rows[end].startswith(f"{tag},IDS,")):
        raise ValueError(f"{tag} needs FILL rows between JOINT and IDS")
    result = validate_placed(rows[:first] + rows[end:], physical=physical, tag=tag,
                             build=build, prompt=prompt, pin=PLACE_PIN, exchange=exchange)
    phases = result["phases"][1:]
    if end-first != len(phases):
        raise ValueError(f"{tag} incomplete replacement schedule")
    for phase, row in zip(phases, rows[first:end]):
        match = FILL.fullmatch(row[5:])
        if not match:
            raise ValueError(f"{tag} malformed FILL")
        # Prefill only establishes the initial owners. Every later EXP fill
        # was checked against the live prior and committed WAVE identity.
        groups = phase["resident_expert"]["fills"] // 28 if phase["i"] > 1 else 0
        # The first gate and first down are always synchronous. These are
        # already-paid EXP bands, never incremental SD commands or PI reads.
        posts = (15+11)*groups if active else 0
        counts = tuple(map(int, match.groups()))
        if counts != (phase["i"], groups, posts, posts, posts):
            raise ValueError(f"{tag} phase {phase['i']} inconsistent replacement actions")
        phase["fill"] = dict(zip(FIELDS, counts))
    result["media"]["build"] = build
    result["terminal"] = rows[-1]
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
