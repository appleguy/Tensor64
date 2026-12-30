"""Decode matched first-down D16/P16 guest observations without altering base rows."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re


HZ = 46_875_000
D_FIELDS = "i l e w s seq page slot lba n tail enter ready head seen sd".split()
P_FIELDS = "i l e issue status poll busy idle ack restore ret".split()
EXPECTED = {2: 42, 3: 45, 4: 30}


def values(line, tag, fields):
    pattern = f"TBDS,{tag}," + ",".join(f"{key}=(0|[1-9][0-9]*)" for key in fields)
    match = re.fullmatch(pattern, line)
    if not match:
        raise ValueError(f"malformed {tag} row")
    row = dict(zip(fields, map(int, match.groups())))
    if any(value >= 2**32 for value in row.values()):
        raise ValueError(f"{tag} field exceeds unsigned Count wire")
    return row


def decode(raw):
    lines = raw.splitlines() if isinstance(raw, str) else list(raw)
    wire = [i for i, line in enumerate(lines) if line.startswith(("TBDS,D16,", "TBDS,P16,"))]
    prep = next((i for i, line in enumerate(lines) if line.startswith("TBDS,DPREP,")), -1)
    if not wire or wire != list(range(wire[0], prep)) or len(wire) % 2:
        raise ValueError("expected contiguous D16/P16 pairs before DPREP")
    phase = {}
    for line in lines:
        if match := re.match(r"TBDS,PHASE,i=([234]),ticks=(\d+),", line):
            i, ticks = map(int, match.groups())
            if i in phase or not 0 < ticks < 2**32:
                raise ValueError("invalid warm phase Count")
            phase[i] = ticks
    if phase.keys() != EXPECTED.keys():
        raise ValueError("missing warm phase Count")
    visits, descriptors, previous = set(), set(), (0, 0)
    rows = []
    for offset in wire[::2]:
        sd = values(lines[offset], "D16", D_FIELDS)
        pi = values(lines[offset + 1], "P16", P_FIELDS)
        for field in ("i", "l", "e"):
            if sd[field] != pi[field]:
                raise ValueError("D16/P16 visit mismatch")
        i, layer, expert, wave, session, seq = (sd[key] for key in ("i", "l", "e", "w", "s", "seq"))
        visit = i, layer, expert, wave
        descriptor = i, session, seq
        sd_end = sd["ready"] + sd["sd"]
        times = [sd["tail"], sd["enter"], sd["ready"], sd["seen"], sd_end,
                 *(pi[key] for key in ("issue", "poll", "idle", "ack", "restore", "ret"))]
        if (i not in phase or layer >= 12 or expert >= 24 or not session or sd["page"] >= 4
                or sd["slot"] >= 2 or not sd["n"] or pi["busy"] not in (0, 1)
                or times != sorted(times) or times[-1] > phase[i] or (i, sd["enter"]) < previous
                or visit in visits or descriptor in descriptors):
            raise ValueError(f"invalid timing or identity for {visit}")
        visits.add(visit)
        descriptors.add(descriptor)
        previous = i, pi["ret"]
        rows.append(dict(sd, **{k: v for k, v in pi.items() if k not in ("i", "l", "e")},
                         sd_end=sd_end, sd_first_pending=sd["head"] < seq + 1))
    if Counter(row["i"] for row in rows) != EXPECTED:
        raise ValueError("expected 42/45/30 warm bypass visits")
    ids = next(line for line in lines if line.startswith("TBDS,IDS,"))
    tokens = {name: int(value) for name, value in re.findall(
        r"(?:^|,)(prefill|t[123]|steps|stop)=(\d+)(?=,|$)", ids)}
    if set(tokens) != {"prefill", "t1", "t2", "t3", "steps", "stop"}:
        raise ValueError("missing warm decision context")
    return lines[:wire[0]] + lines[prep:], dict(hz=HZ, phase_ticks=phase, tokens=tokens, rows=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("usb", type=Path)
    args = parser.parse_args()
    raw = re.sub(rb"(?<=\n)\x00+", b"", args.usb.read_bytes()).decode("ascii")
    _, result = decode(raw)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-profiler · Codex GPT-6 · 01a2c64b-e054-7cf0-b0d1-e5e052904cbd
