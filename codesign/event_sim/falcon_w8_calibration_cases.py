"""Build equal-LBA full-chunk calibration cases from a pinned Falcon Tick trace."""
import argparse
import hashlib
import json
from pathlib import Path
import zlib

from .falcon_w8_source_tick import LBA, SECTOR, entries

WINDOW = 1
PHASES = {0: "embedding", 1: "forward", 2: "head"}


def select(trace):
    """For each phase and original branch, choose early/middle/late actual chunks."""
    groups = {(p, d): [] for p in PHASES for d in (0, 1)}
    for line in trace.splitlines():
        win, phase, read, lba, sectors, skip, useful, direct = map(int, line.split(b","))
        if win != WINDOW or phase not in PHASES or sectors != 16:
            continue
        if (direct not in (0, 1) or not 0 <= skip < SECTOR
                or not 0 < useful <= sectors * SECTOR - skip
                or (direct and (skip or useful != sectors * SECTOR))):
            raise ValueError("invalid full-chunk source geometry")
        groups[(phase, direct)].append((read, lba, sectors, skip, useful, direct))
    picked = []
    for (phase, direct), chunks in groups.items():
        if not chunks:
            raise ValueError("missing full-size source class")
        for i in sorted({0, len(chunks) // 2, len(chunks) - 1}):
            picked.append((phase, *chunks[i]))
    return picked


def plan(bank, trace, trace_ref):
    entries(bank)
    trace_sha = hashlib.sha256(trace).hexdigest()
    if trace_sha != trace_ref["csv_sha256"]:
        raise ValueError("wrong ordered command trace")
    if not trace_ref["csv_schema"].startswith("window,phase,read_ordinal,lba,"):
        raise ValueError("unexpected source columns")
    cases = []
    for phase, read, lba, n, skip, useful, direct in select(trace):
        start = (lba - LBA) * SECTOR
        end = start + n * SECTOR
        if not 0 <= start < end <= len(bank):
            raise ValueError("sample outside pinned bank")
        raw = bank[start:end]
        # Both arms read the same complete sectors and extract identical
        # useful bytes. Preserve production branch shape as a separate tag.
        cases.append(dict(case=len(cases), phase=PHASES[phase], source_read=read,
                          lba=lba, sectors=n, useful_offset=skip, useful_bytes=useful,
                          original_direct=bool(direct),
                          sector_crc32=f"{zlib.crc32(raw):08x}",
                          useful_crc32=f"{zlib.crc32(raw[skip:skip+useful]):08x}"))
    return dict(scope="offline case design only; not physical observations or run authorization",
                bank_sha256=hashlib.sha256(bank).hexdigest(), trace_sha256=trace_sha,
                source_window=WINDOW, pi_dom1=[5, 4, 15, 0], cases=cases,
                comparison="same LBA and warmup in each arm; AB/BA alternation; measure raw call "
                           "and wrapper separately; full-sector plus useful CRC outside timing",
                caveats=["The direct scratch arm for an unaligned payload is a transport control, "
                         "not a legal direct read to that caller's buffer.",
                         "These sampled calls do not preserve full-stream locality or card state.",
                         "No conversion into a full-token predicate without independent held-out physical timing."])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", type=Path)
    cli.add_argument("trace", type=Path)
    a = cli.parse_args()
    ref = json.loads(Path(__file__).with_name("falcon_w8_command_tick_receipt.json").read_text())
    print(json.dumps(plan(a.bank.read_bytes(), a.trace.read_bytes(), ref), indent=2, sort_keys=True))
