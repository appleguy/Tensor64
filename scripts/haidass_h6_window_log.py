"""Decode the held Haidass W9–11 greedy window through the W12 PI ACK.

The precomputed W9 raw result and W10 packet are ready at wall0. The W9
fold and W10/11 dispatch, drain and folds are inside the wall. Observed
PI and RSP intervals overlap and are not additive service times.
"""
from collections import deque

import q8_pipe_log
from sc64_crossing_log import image_profile
from sc64_trace import MASK, fields, uint


PREFIX = "H6W,"
END = "H6W,END,mode=image_c,cases=12,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
TERMINALS = END, FALLBACK
BOOT = dict(build="h6win28", memory=8388608, schema=1, cases=12)
PLAN = dict(arms="nz/wz/hz/hr/wr/nr/nr/wr/hr/hz/wz/nz", rows=128, k=512,
            held="9/10", terminal=12, native=66048, high=49664, low=128)
LAYOUT = dict(ring=6962928, ring_end=7487216, raw0=7536640, raw1=7544832, act=7557120)
WINNERS = {"z": (1152, 0x46ce2ef0), "r": (1469, 0x468b9a72)}
PI = "id piece band row cart dest bytes len0 len1 busy_lo idle first last"
BAND = "id band submit flush joined inv fold0 fold1 refined"


def _read(rows, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    pairs = fields(parts[2:])
    if parts[:2] != ["H6W", tag] or list(pairs) != keys.split():
        raise ValueError(f"missing or malformed H6W {tag}")
    strings = ("build", "arms", "held", "format", "seed")
    return {k: v if k in strings else uint(v, 32) for k, v in pairs.items()}


def _map(rows):
    r = _read(rows, "MAP", "heap end vi ring ring_end raw0 raw1 act")
    if (any(r[k] != v for k, v in LAYOUT.items()) or r["heap"] & 63
            or not 0 < r["heap"] <= r["ring"] - 64
            or r["end"] - r["heap"] != 0x6f0000
            or not r["act"] + 1024 + 64 <= r["end"] <= BOOT["memory"]
            or not 0 < r["vi"] <= r["ring"] - 64 - 320*512*4):
        raise ValueError("H6W reserved ring, activation, raw planes or display conflicts")
    return r


def _profile(rows, image, i):
    p = _read(rows, "PROFILE", "id boot data after on end off restored")
    # H6W names the restored register 'after' and the success flag 'restored'.
    q8_pipe_log.check_profile({"pass": p["id"], "mode": image["mode"], "boot": p["boot"],
                               "data": p["data"], "restored": p["after"], "ok": p["restored"],
                               "fast_on": p["on"], "fast_end": p["end"], "fast_off": p["off"]},
                              image, i)
    return p


def cuts(fmt, seed):
    """Return the exact cart offsets and physical destinations in LEN order."""
    size = PLAN["high"] if fmt == "h" else PLAN["native"]
    cart = 0xaa660 + "nwh".index(fmt)*0x80000
    dest = 7247600 if fmt == "h" else LAYOUT["ring"]
    page = 128*1024
    for band in (11, 12):
        offset = (band-10)*size
        left = size
        while left:
            take = min(page - (cart+offset) % page, left)
            yield band, 128, cart+offset, dest+offset, take
            left -= take
            offset += take
    if (fmt, seed) == ("h", "r"):
        for band, row in ((10, 17), (11, 61)):
            offset = ((band-10)*128 + row)*PLAN["low"]
            yield band, row, 0x215260+offset, 7421680+offset, PLAN["low"]


def _ordered(*points):
    return all(a < b for a, b in zip(points, points[1:]))


def _clock(case, pi, bands, prior):
    start, wall, i = case["wall0"], case["wall"], case["id"]

    def at(t):
        return (t-start) & MASK

    a, b, c = bands
    held = [((start-a[k]) & MASK) for k in ("submit", "flush", "joined", "inv")]
    if not _ordered(0, *reversed(held), 1 << 31):
        raise ValueError(f"H6W W9 was not joined and invalidated before case {i}")
    if prior is not None and not 0 < ((a["submit"]-prior) & MASK) < 1 << 31:
        raise ValueError(f"H6W overlapping cases at {i}")
    # The W11 ring landing requires both its PI pieces before W11 dispatch.
    # W12 reuses part of H6 W9 only after the latter has been folded.
    if (wall != at(case["wall1"]) or not 0 < wall < 1 << 31
            or not _ordered(0, at(pi[0]["len0"]), at(pi[0]["len1"]),
                            at(b["submit"]), at(b["flush"]), at(a["fold0"]), at(a["fold1"]),
                            at(b["joined"]), at(b["inv"]), at(pi[2]["len0"]), at(pi[2]["len1"]),
                            at(c["submit"]), at(c["flush"]), at(b["fold0"]), at(b["fold1"]),
                            at(c["joined"]), at(c["inv"]), at(c["fold0"]), at(c["fold1"]), wall)):
        raise ValueError(f"H6W incorrect dispatch, fence, fold or wall at {i}")

    # pump() is called in a CPU fold, in a pending RSP join, or at drain.
    # It issues the second W11 LEN immediately after seeing the first idle.
    w11 = [(at(a["fold0"]), at(a["fold1"])), (at(a["fold1"]), at(b["joined"])),
           (at(b["inv"]), at(pi[2]["len0"]))]
    w12 = [(at(b["fold0"]), at(b["fold1"])), (at(b["fold1"]), at(c["joined"])),
           (at(c["fold0"]), at(c["fold1"])), (at(c["fold1"]), wall)]
    last = 0
    for j, p in enumerate(pi):
        lo, hi, idle = (at(p[k]) for k in ("len0", "len1", "idle"))
        busy = bool(p["first"] & 3)
        if (not _ordered(last, lo, hi, idle, wall) or p["first"] & 4 or p["last"] & 7
                or (not busy and (p["busy_lo"] or p["first"] != p["last"]))):
            raise ValueError(f"H6W PI launch, drain or status at {i}/{j}")
        if p["row"] != 128:
            # Low rows queue synchronously after W12 has fully drained.
            fold = bands[p["band"] - 9]
            spans = [(at(fold["fold0"]), at(fold["fold1"]))]
            if not _ordered(spans[0][0], lo, idle, spans[0][1]):
                raise ValueError(f"H6W low row outside correction fold at {i}/{j}")
        else:
            spans = w11 if p["band"] == 11 else w12
        if busy:
            seen = at(p["busy_lo"])
            if not hi < seen < idle or not any(x < seen < y for x, y in spans):
                raise ValueError(f"H6W impossible PI busy poll at {i}/{j}")
        through = at(pi[1]["len1"]) if j == 0 else idle
        if not any(x < idle <= through < y for x, y in spans):
            raise ValueError(f"H6W impossible PI completion or reissue at {i}/{j}")
        p.update(saw_busy=busy, len_ticks=hi-lo, idle_from_len=idle-hi)
        last = idle


def _case(rows, i, fmt, seed, prior):
    c = _read(rows, "CASE", "id format seed wall0 wall1 wall pieces")
    expected = list(cuts(fmt, seed))
    if (c["id"], c["format"], c["seed"], c["pieces"]) != (i, fmt, seed, len(expected)):
        raise ValueError(f"H6W wrong mirrored case or transfer count at {i}")
    pi = []
    for j, cut in enumerate(expected):
        p = _read(rows, "PI", PI)
        if tuple(p[k] for k in PI.split()[:7]) != (i, j, *cut):
            raise ValueError(f"H6W wrong cart cut, destination or correction at {i}/{j}")
        pi.append(p)

    refined = (fmt, seed) == ("h", "r")
    bands = []
    for n in (9, 10, 11):
        b = _read(rows, "BAND", BAND)
        if (b["id"], b["band"], b["refined"]) != (i, n, int(refined and n != 9)):
            raise ValueError(f"H6W wrong band or refinement count at {i}/{n}")
        bands.append(b)
    _clock(c, pi, bands, prior)

    check = _read(rows, "CHECK", "id refined raw_bad dot_bad band_bad guard_bad winner score ok")
    winner, score = WINNERS[seed]
    if check != dict(id=i, refined=2*refined, raw_bad=0, dot_bad=0, band_bad=0, guard_bad=0,
                     winner=winner, score=score, ok=1):
        raise ValueError(f"H6W wrong score, oracle or guard at {i}")
    return dict(c, pi=pi, bands=bands, check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "H6W")
    boot = _read(rows, "BOOT", " ".join(BOOT))
    layout = _map(rows)
    plan = _read(rows, "PLAN", " ".join(PLAN))
    if boot != BOOT or plan != PLAN:
        raise ValueError("wrong H6W build or layout")
    profiles, cases = [], []
    for i, (fmt, seed) in enumerate(plan["arms"].split("/")):
        profiles.append(_profile(rows, image, i))
        cases.append(_case(rows, i, fmt, seed, cases[-1]["wall1"] if cases else None))
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete, extra or failed H6W records")
    return dict(image=image, mode=mode, boot=boot, map=layout, plan=plan, profiles=profiles,
                cases=cases, terminal=terminal, timing_usable=supported, units="Count")
