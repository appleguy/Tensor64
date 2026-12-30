"""TBJG action counts over the fixed-slot WAVE and physical reader receipts."""
import re

try:
    from tinybrain_fixed_slots_log import validate as fixed
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    fixed = run_path(str(Path(__file__).with_name("fixed_slots_receipt.py")))["validate"]


FIELDS = ("i", "sd", "early", "ready", "pi", "overlap", "join", "use", "release",
          "slot0", "slot1")
JOINT = re.compile("JOINT" + "".join(f",{key}=([0-9]+)" for key in FIELDS))


def _check(phase, counts, head_grants, listed=False, *, head_early=True, transition=False):
    # EXP was reconstructed from WAVE by the fixed-slot decoder. Bypasses
    # have two independent first reads, one for gate/up and one for down.
    bypass = phase["resident_expert"]["bypass"]
    batches, remainder = divmod(bypass, 28)
    if listed:
        # RING owns all bypass actions. JOINT now covers the warm head alone.
        batches = bypass = remainder = 0
    warm = phase["i"] > 1
    head = phase["operators"]["head"]
    if (remainder or head["reads"] != 308 or head["chunks"] != 308
            or head["sectors"] != 307*128+89
            or (warm and (head["sd"] or head["copy"]))):
        raise ValueError("JOINT inconsistent expert or head demand")
    # Only the warm head alternates the two RDRAM destinations. Prefill
    # uses the legacy cold head, outside the action totals.
    pi = bypass + (308 if warm else 0)
    paired = warm and head_grants == 2
    # In the transition probe only the first pair uses B. The remaining
    # 306 packets, including the short tail, are serial on A.
    slot1 = 154 if paired else 0
    overlap = 307 if paired and head_early else 0
    if paired and transition:
        slot1 = overlap = 1
    expected = dict(i=phase["i"], sd=bypass, early=(15+11)*batches, ready=bypass,
                    pi=pi, overlap=overlap, join=pi, use=pi, release=pi,
                    slot0=pi-slot1, slot1=slot1)
    for key, value in expected.items():
        if counts[key] != value:
            raise ValueError(f"JOINT phase {phase['i']} mismatched {key} count")


def validate(lines, *, physical=True, head_grants=2):
    return validate_joint(lines, physical=physical, head_grants=head_grants,
                          tag="TBJG", build="tbjg28", decode_slots=fixed)


def validate_joint(lines, *, physical, head_grants, tag, build, decode_slots, listed=False,
                   head_early=True, transition=False):
    # Match the runner's linked --head-grants setting. Never infer it from
    # an observed overlap count, which would admit a silent schedule change.
    if head_grants not in (1, 2):
        raise ValueError(f"{tag} unsupported head grant count")
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if (not physical or not rows or not rows[0].startswith(f"{tag},MEDIA,build={build},")
            or any(not row.startswith(tag+",") for row in rows)):
        raise ValueError(f"{tag} requires the physical joint guest")
    first = next((j for j, row in enumerate(rows) if row.startswith(f"{tag},JOINT,")), -1)
    end = len(rows)-3
    if (not 0 < first < end or not rows[first-1].startswith(f"{tag},WAVE,")
            or not rows[end].startswith(f"{tag},IDS,")):
        raise ValueError(f"{tag} needs JOINT rows between WAVE and IDS")
    base = ["TBLF," + row[5:] for row in rows[:first] + rows[end:]]
    base[0] = base[0].replace(f"build={build},", "build=tblf28,", 1)
    result = decode_slots(base)
    phases = result["phases"][1:]
    if end-first != len(phases):
        raise ValueError(f"{tag} phase count mismatch")
    for phase, row in zip(phases, rows[first:end]):
        match = JOINT.fullmatch(row[5:])
        if not match:
            raise ValueError(f"{tag} malformed JOINT row")
        counts = dict(zip(FIELDS, map(int, match.groups())))
        _check(phase, counts, head_grants, listed, head_early=head_early, transition=transition)
        phase["joint"] = counts
    result["media"]["build"] = build
    result["terminal"] = rows[-1]
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
