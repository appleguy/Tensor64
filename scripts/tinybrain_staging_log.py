"""Paired native and staged read receipts for a fixed file extent.

The stage stamps partition the recorded case. They are observations by
the CPU, not independent bus or SD occupancy clocks. A successful probe
says nothing about the presence of a model on the card.
"""
from collections import deque
import json
import re
import sys


PREFIX = "T64STG,"
MASK = 0xffffffff
SECTOR = 512
BUILD = "06007f1a"
BOOT = dict(build=BUILD, schema=1, boot=0x03071240, cart=0x12000000, span=131072)
EXTENT = dict(file_sector=4896, lba=6888736, sectors=2048, ok=1)
WIDTHS = (204, 158, 25)
ARMS = "dssdsdds"
PLAN = dict(arms=ARMS, pairs=4, cases=24)
CAL = dict(native_chunks=4 * sum((n + 15) // 16 for n in WIDTHS),
           payload_bytes=len(ARMS) * SECTOR * sum(WIDTHS))
END = "T64STG,END,mode=native,cases=24,errors=0,unmount=0,release=0,denied=0,restored=1"
FALLBACK = "T64STG,END,mode=fallback,cases=0,errors=0,unmount=0,release=2,denied=0,restored=1"
TERMINALS = (END, FALLBACK)
STAMPS = ("meta", "set", "issued", "done", "cache", "pi", "join")
INTERVALS = ("tag_setup", "sector_set", "sd_issue", "sd_wait",
             "publish_cache", "pi_issue", "pi_wait", "tag_release")


def _read(rows, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    fields = keys.split()
    if parts[:2] != ["T64STG", tag] or len(parts) != len(fields) + 2:
        raise ValueError(f"missing or malformed T64STG {tag}")
    r = {}
    for field, key in zip(parts[2:], fields):
        name, _, raw = field.partition("=")
        if name != key or not raw:
            raise ValueError(f"expected T64STG {tag}.{key}")
        if key in ("build", "arm", "arms", "mode"):
            r[key] = raw
        elif key in ("boot", "cart", "sr") and tag != "CHECK":
            if not re.fullmatch(r"0x[0-9a-f]{8}", raw):
                raise ValueError(f"bad T64STG {tag}.{key} hex")
            r[key] = int(raw, 16)
        elif re.fullmatch(r"0|[1-9][0-9]{0,9}", raw) and int(raw) <= MASK:
            r[key] = int(raw)
        else:
            raise ValueError(f"bad T64STG {tag}.{key} unsigned value")
    return r


def _span(start, end):
    ticks = (end - start) & MASK
    if ticks >= 1 << 31:
        raise ValueError("T64STG out of order or ambiguous Count")
    return ticks


def _partition(case, stage):
    """Use shared endpoints. Reject a wrapped subsequence inside a short case."""
    stamps = (case["start"], *(stage[name] for name in STAMPS), case["end"])
    durations = [_span(a, b) for a, b in zip(stamps, stamps[1:])]
    if not all(durations) or sum(durations) != case["total"]:
        raise ValueError("T64STG intervals do not close")
    return dict(zip(INTERVALS, durations))


def _compare(a, b):
    if ({a["arm"], b["arm"]} != {"d", "s"} or
            any(a[key] != b[key] for key in ("n", "off", "rep"))):
        raise ValueError("T64STG unmatched pair")
    d, s = (a, b) if a["arm"] == "d" else (b, a)
    return dict(n=d["n"], off=d["off"], rep=d["rep"], direct_id=d["id"], staged_id=s["id"],
                direct=d["total"], staged=s["total"], saved=d["total"] - s["total"])


def _case(rows, i, previous):
    c = _read(rows, "CASE", "id arm n off rep start end")
    rep = i % len(ARMS) // 2
    if (c["id"], c["arm"], c["n"], c["off"], c["rep"]) != (
            i, ARMS[i % len(ARMS)], WIDTHS[i // len(ARMS)], 256 * rep, rep):
        raise ValueError("T64STG unexpected arm, sector interval or pair order")
    c["total"] = _span(c["start"], c["end"])
    if not c["total"] or (previous is not None and not _span(previous, c["start"])):
        raise ValueError("T64STG empty or overlapping case")
    c.update(lba=EXTENT["lba"] + c["off"], file_sector=EXTENT["file_sector"] + c["off"],
             bytes=c["n"] * SECTOR, stage=None, intervals=None)
    if c["arm"] == "s":
        stage = _read(rows, "STAGE", "id meta set issued done cache pi join sr tag")
        if stage["id"] != i or stage["tag"] != i + 1 or stage["sr"] & 0xc0000000:
            raise ValueError("T64STG invalid stage identity, lease or SC64 completion")
        c.update(stage=stage, intervals=_partition(c, stage))
    check = _read(rows, "CHECK", "id bad ram cart tail pair pi ok")
    if check != dict(id=i, bad=0, ram=0, cart=0, tail=0, pair=0, pi=1, ok=1):
        raise ValueError("T64STG bad data, guard, pair, status or PI profile")
    c["check"] = check
    return c


def verify(lines):
    """Parse the registered guest. Reject failures and mixed or trailing rows."""
    rows = deque(lines)
    terminal = rows.pop() if rows else None
    if terminal not in TERMINALS:
        raise ValueError("T64STG missing terminal, read fault or handback failure")
    end = _read(deque([terminal]), "END", "mode cases errors unmount release denied restored")
    physical = terminal == END
    boot = _read(rows, "BOOT", "build schema boot cart span")
    if boot != BOOT:
        raise ValueError("T64STG wrong pin, PI profile or landing")
    extent = None
    if physical:
        extent = _read(rows, "EXTENT", "file_sector lba sectors ok")
        if extent != EXTENT:
            raise ValueError("T64STG missing or moved read-only file window")
    plan = _read(rows, "PLAN", "arms pairs cases")
    cal = _read(rows, "CAL", "native_chunks payload_bytes")
    if plan != PLAN or cal != CAL:
        raise ValueError("T64STG wrong geometry, native split count or payload")
    fallback = None
    if not physical:
        fallback = _read(rows, "FALLBACK", "n bad guard ok")
        if fallback != dict(n=3, bad=0, guard=0, ok=1):
            raise ValueError("T64STG failed fallback ROM or guard checks")
    cases = []
    for i in range(end["cases"]):
        cases.append(_case(rows, i, cases[-1]["end"] if cases else None))
    if rows:
        raise ValueError("T64STG extra, failed or out-of-sequence rows")
    pairs = [_compare(a, b) for a, b in zip(cases[::2], cases[1::2])]
    return dict(mode=end["mode"], boot=boot, extent=extent, plan=plan, cal=cal, cases=cases,
                pairs=pairs, fallback=fallback, end=end, terminal=terminal,
                timing_usable=physical, units="Count")


if __name__ == "__main__":
    rows = (line for line in sys.stdin.read().splitlines() if line.startswith(PREFIX))
    print(json.dumps(verify(rows), indent=2))
