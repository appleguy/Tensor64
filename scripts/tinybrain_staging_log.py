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
FAST_PREFIX = "T64STF,"
FAST_BUILD = "89b91831"
FAST_BOOT = dict(BOOT, build=FAST_BUILD, schema=2)
FAST_TUNED = 0x000f0028
FAST_WIDTHS = (1, 2, 5, 8, 13, 14, 20, 25, 38, 143, 157, 158, 203, 204, 205)
FAST_ARMS = "dsffsd"
FAST_PLAN = dict(arms=FAST_ARMS, pairs=2, cases=90)
FAST_CAL = dict(native_chunks=2 * sum((n + 15) // 16 for n in FAST_WIDTHS),
                payload_bytes=len(FAST_ARMS) * SECTOR * sum(FAST_WIDTHS))
FAST_END = "T64STF,END,mode=native,cases=90,errors=0,unmount=0,release=0,denied=0,restored=1"
FAST_FALLBACK = "T64STF,END,mode=fallback,cases=0,errors=0,unmount=0,release=2,denied=0,restored=1"
FAST_TERMINALS = (FAST_END, FAST_FALLBACK)
FAST_INTERVALS = INTERVALS[:5] + ("fast_arm", "pi_issue", "pi_wait", "fast_restore", "tag_release")
HEX_FIELDS = {
    "BOOT": ("boot", "cart"),
    "STAGE": ("sr",),
    "IMAGE": ("boot", "tuned", "fast"),
    "FAST": ("data", "restored", "on", "end", "off"),
}


def _read(rows, tag, keys, prefix=PREFIX):
    label = prefix[:-1]
    parts = rows.popleft().split(",") if rows else []
    fields = keys.split()
    if parts[:2] != [label, tag] or len(parts) != len(fields) + 2:
        raise ValueError(f"missing or malformed {label} {tag}")
    r = {}
    for field, key in zip(parts[2:], fields):
        name, _, raw = field.partition("=")
        if name != key or not raw:
            raise ValueError(f"expected {label} {tag}.{key}")
        if key in ("build", "arm", "arms", "mode"):
            r[key] = raw
        elif key in HEX_FIELDS.get(tag, ()):
            if not re.fullmatch(r"0x[0-9a-f]{8}", raw):
                raise ValueError(f"bad {label} {tag}.{key} hex")
            r[key] = int(raw, 16)
        elif re.fullmatch(r"0|[1-9][0-9]{0,9}", raw) and int(raw) <= MASK:
            r[key] = int(raw)
        else:
            raise ValueError(f"bad {label} {tag}.{key} unsigned value")
    return r


def _span(start, end):
    ticks = (end - start) & MASK
    if ticks >= 1 << 31:
        raise ValueError("out of order or ambiguous staging Count")
    return ticks


def _partition(case, stage, fast=None):
    """Use shared endpoints. Reject a wrapped subsequence inside a short case."""
    stamps = [case["start"], *(stage[name] for name in STAMPS), case["end"]]
    if fast is not None:
        stamps.insert(-3, fast["ready"])     # cache -> ready -> pi
        stamps.insert(-1, fast["restore"])   # join -> restore -> end
    durations = [_span(a, b) for a, b in zip(stamps, stamps[1:])]
    if not all(durations) or sum(durations) != case["total"]:
        raise ValueError("staging intervals do not close")
    return dict(zip(FAST_INTERVALS if fast is not None else INTERVALS, durations))


def _compare(a, b):
    if ({a["arm"], b["arm"]} != {"d", "s"} or
            any(a[key] != b[key] for key in ("n", "off", "rep"))):
        raise ValueError("T64STG unmatched pair")
    d, s = (a, b) if a["arm"] == "d" else (b, a)
    return dict(n=d["n"], off=d["off"], rep=d["rep"], direct_id=d["id"], staged_id=s["id"],
                direct=d["total"], staged=s["total"], saved=d["total"] - s["total"])


def _triplet(a, b, c):
    """Positive savings favor the second named path, with the full host cost."""
    group = {case["arm"]: case for case in (a, b, c)}
    if set(group) != {"d", "s", "f"} or any(
            a[key] != c[key] or a[key] != b[key] for key in ("n", "off", "rep")):
        raise ValueError("T64STF unmatched triplet")
    pair = _compare(group["d"], group["s"])
    fast = group["f"]
    return dict(pair, fast_id=fast["id"], fast=fast["total"],
                saved_fast=pair["direct"] - fast["total"],
                staged_minus_fast=pair["staged"] - fast["total"])


def _case(rows, i, previous, profile=False):
    prefix = FAST_PREFIX if profile else PREFIX
    arms, widths, group = (FAST_ARMS, FAST_WIDTHS, 3) if profile else (ARMS, WIDTHS, 2)
    c = _read(rows, "CASE", "id arm n off rep start end", prefix)
    rep = i % len(arms) // group
    if (c["id"], c["arm"], c["n"], c["off"], c["rep"]) != (
            i, arms[i % len(arms)], widths[i // len(arms)], 256 * rep, rep):
        raise ValueError("unexpected staging arm, sector interval or pair order")
    c["total"] = _span(c["start"], c["end"])
    if not c["total"] or (previous is not None and not _span(previous, c["start"])):
        raise ValueError("empty or overlapping staging case")
    c.update(lba=EXTENT["lba"] + c["off"], file_sector=EXTENT["file_sector"] + c["off"],
             bytes=c["n"] * SECTOR, stage=None, intervals=None)
    if profile:
        c["fast"] = None
    if c["arm"] != "d":
        stage = _read(rows, "STAGE", "id meta set issued done cache pi join sr tag", prefix)
        if stage["id"] != i or stage["tag"] != i + 1 or stage["sr"] & 0xc0000000:
            raise ValueError("invalid stage identity, lease or SC64 completion")
        if c["arm"] == "f":
            f = _read(rows, "FAST", "id ready restore data restored on end off ok", prefix)
            if ((f["id"], f["data"], f["restored"], f["ok"]) != (i, FAST_TUNED, BOOT["boot"], 1)
                    or (f["on"] >> 16, f["end"] >> 16, f["off"] >> 16) != (0x5b06, 0x5b06, 0x5b00)):
                raise ValueError("T64STF wrong profile, FAST state or restoration")
            c["fast"] = f
        c.update(stage=stage, intervals=_partition(c, stage, c.get("fast")))
    check = _read(rows, "CHECK", "id bad ram cart tail pair pi ok", prefix)
    if check != dict(id=i, bad=0, ram=0, cart=0, tail=0, pair=0, pi=1, ok=1):
        raise ValueError("bad staging data, guard, pair, status or PI profile")
    c["check"] = check
    return c


def _verify(lines, profile):
    prefix, terminals, expected, sizes = ((FAST_PREFIX, FAST_TERMINALS, FAST_BOOT, FAST_WIDTHS)
                                          if profile else (PREFIX, TERMINALS, BOOT, WIDTHS))
    rows = deque(lines)
    terminal = rows.pop() if rows else None
    if terminal not in terminals:
        raise ValueError("missing staging terminal, read fault or handback failure")
    end = _read(deque([terminal]), "END", "mode cases errors unmount release denied restored", prefix)
    physical = terminal == terminals[0]
    boot = _read(rows, "BOOT", "build schema boot cart span", prefix)
    if boot != expected:
        raise ValueError("wrong staging pin, PI profile or landing")
    if profile:
        image = _read(rows, "IMAGE", "mode boot tuned fast ok", prefix)
        if ((image["boot"], image["tuned"], image["ok"]) != (boot["boot"], FAST_TUNED, 1)
                or (image["mode"], image["fast"] >> 16) != (
                    ("image_c", 0x5b00) if physical else ("fallback", 0))
                or (not physical and image["fast"])):
            raise ValueError("T64STF wrong image, boot timing or initial FAST state")
    extent = None
    if physical:
        extent = _read(rows, "EXTENT", "file_sector lba sectors ok", prefix)
        if extent != EXTENT:
            raise ValueError("missing or moved staging file window")
    plan = _read(rows, "PLAN", "arms pairs cases", prefix)
    cal = _read(rows, "CAL", "native_chunks payload_bytes", prefix)
    if (plan, cal) != ((FAST_PLAN, FAST_CAL) if profile else (PLAN, CAL)):
        raise ValueError("wrong staging geometry, native split count or payload")
    fallback = None
    if not physical:
        fallback = _read(rows, "FALLBACK", "n bad guard ok", prefix)
        if fallback != dict(n=len(sizes), bad=0, guard=0, ok=1):
            raise ValueError("failed staging fallback ROM or guard checks")
    cases = []
    for i in range(end["cases"]):
        cases.append(_case(rows, i, cases[-1]["end"] if cases else None, profile))
    if rows:
        raise ValueError("extra, failed or out-of-sequence staging rows")
    if profile:
        groups = dict(image=image, triplets=[_triplet(*cases[i:i+3]) for i in range(0, len(cases), 3)])
    else:
        groups = dict(pairs=[_compare(a, b) for a, b in zip(cases[::2], cases[1::2])])
    return dict(mode=end["mode"], boot=boot, extent=extent, plan=plan, cal=cal, cases=cases,
                **groups, fallback=fallback, end=end, terminal=terminal,
                timing_usable=physical, units="Count")


def verify(lines):
    """Decode only the schema-1 T64STG direct and staged control."""
    return _verify(lines, False)


def verify_fast(lines):
    """Decode only the schema-2 T64STF direct, staged and FAST control."""
    return _verify(lines, True)


if __name__ == "__main__":
    rows = [line for line in sys.stdin.read().splitlines() if line.startswith((PREFIX, FAST_PREFIX))]
    decoder = verify_fast if rows and rows[0].startswith(FAST_PREFIX) else verify
    print(json.dumps(decoder(rows), indent=2))
