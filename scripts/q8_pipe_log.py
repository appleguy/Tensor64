"""Verify and account for two-slot, eight-band ROM-to-RSP pipeline receipts."""
from collections import deque
from statistics import mean

import verify_q8_band
from sc64_trace import MASK, fields, uint

ORDER = ("serial", "overlap", "overlap", "serial")
N = 8
STAGES = ("sp_in", "run_wait", "sp_out", "reduce")
POINTS = ("launch_lo", "len_lo", "launch_hi", "join_lo", "join_hi", "compute_lo", "compute_hi")
END = "Q8,END,pass=1,errors=0"


def _read(rows, tag, keys):
    raw = rows.popleft() if rows else []
    if raw[:2] != ["Q8PIPE", tag]:
        raise ValueError(f"expected Q8PIPE {tag}")
    data = fields(raw[2:])
    if set(data) != set(keys.split()):
        raise ValueError(f"invalid {tag} fields")
    return {k: v if k == "mode" else uint(v, 32) for k, v in data.items()}


def _duration(r):
    if not 0 < r["total"] < 2**31 or (r["end"]-r["start"]) & MASK != r["total"]:
        raise ValueError("invalid wall endpoints")


def _board(rows):
    b = _read(rows, "BOARD", "cart_a cart_b bytes scale_offset slot_a slot_b lat pwd pgs rls")
    if (b["cart_a"], b["cart_b"], b["bytes"], b["scale_offset"]) != (
            0x10080000, 0x100a0000, 104448, 98304):
        raise ValueError("wrong Q8 pipeline ROM layout")
    left, right = b["slot_a"], b["slot_b"]
    if (left % 2048 or right % 2048 or left < 16 or left+b["bytes"]+32 > right
            or right+b["bytes"]+16 > 8 << 20):
        raise ValueError("invalid Q8 RDRAM slots")
    if any(b[key] >= 1 << bits for key, bits in zip(("lat", "pwd", "pgs", "rls"), (8, 8, 4, 2))):
        raise ValueError("invalid domain 1 timing")
    return b


def _band(rows, r, index):
    b = _read(rows, "BAND", "pass band slot launch_lo len_lo launch_hi compute_lo compute_hi "
              "join_lo join_hi wait join_status sp_in run_wait sp_out reduce winner")
    if ((b["pass"], b["band"], b["slot"], b["winner"]) !=
            (r["pass"], index, index % 2, (15, 31)[index % 2]) or b["join_status"] & 4):
        raise ValueError("wrong band, slot, winner or PI error")
    # Modulo gives the order on one short wall interval even across Count wrap.
    for k in POINTS:
        b[k] = (b[k] - r["start"]) & MASK
    if not (b["launch_lo"] < b["len_lo"] < b["launch_hi"] <= b["join_lo"] < b["join_hi"]
            <= b["compute_lo"] < b["compute_hi"] <= r["total"]):
        raise ValueError("invalid launch/join/compute interval")
    if b["wait"] != b["join_hi"] - b["join_lo"]:
        raise ValueError("join interval disagrees with wait")
    b["launch"] = b["launch_hi"] - b["launch_lo"]
    b["compute"] = b["compute_hi"] - b["compute_lo"]
    b["setup_and_winner"] = b["compute"] - sum(b[k] for k in STAGES)
    if b["setup_and_winner"] <= 0 or any(b[k] == 0 for k in STAGES):
        raise ValueError("invalid compute stages")
    return b


def _case(rows, number, mode):
    r = _read(rows, "CASE", "pass mode start end total vi_in vi_out pi_status sp_status ok")
    _duration(r)
    if ((r["pass"], r["mode"], r["ok"]) != (number, mode, 1) or r["pi_status"] & 7 or
            r["sp_status"] & 0x4f != 3 or max(r["vi_in"], r["vi_out"]) >= 1024):
        raise ValueError("wrong Q8 pipeline case, order or terminal state")
    bands = [_band(rows, r, i) for i in range(N)]
    if bands[0]["launch_lo"] != 0:
        raise ValueError("initial PI launch must start the wall")
    for prior, now in zip(bands, bands[1:]):
        if mode == "serial":
            valid = prior["compute_hi"] <= now["launch_lo"]
        else:
            valid = (prior["join_hi"] <= now["launch_lo"] and now["launch_hi"] <= prior["compute_lo"]
                     and prior["compute_hi"] <= now["join_lo"])
        if not valid:
            raise ValueError("invalid two-slot execution order")
    if _read(rows, "CHECK", "pass mode bytes logit_bits") != {
            "pass": number, "mode": mode, "bytes": 0, "logit_bits": 0}:
        raise ValueError("payload, guards, logit bits or winner mismatch")
    # Launch, join, and computation occupy disjoint intervals on the CPU.
    # PI service may overlap computation. A post-compute join cannot time that service.
    parts = {k: sum(b[k] for b in bands) for k in ("launch", "wait", "compute")}
    parts["other"] = r["total"] - sum(parts.values())
    parts["first_fill"] = bands[0]["join_hi"]
    parts["drain"] = bands[-1]["compute"]
    parts["later_wait"] = parts["wait"] - bands[0]["wait"]
    parts["busy_later"] = sum(bool(b["join_status"] & 3) for b in bands[1:])
    for k in (*STAGES, "setup_and_winner"):
        parts[k] = sum(b[k] for b in bands)
    return dict(**r, bands=bands, counts=parts)


def _conditional(serial, case):
    """Use the same fill index in both serial controls. Include ack in the proxy.

    This is a diagnostic given the measured schedule, not a fitted service law.
    Bound each LEN write by len_lo and launch_hi. A fill already complete at
    join can still cost a status check and ack, left in the residual.
    """
    waits = []
    for i, b in enumerate(case["bands"][1:], 1):
        lo, hi = (mean(c["bands"][i]["join_hi"] - c["bands"][i][point] for c in serial)
                  for point in ("launch_hi", "len_lo"))
        first = max(0, lo - (b["join_lo"] - b["len_lo"]))
        last = max(0, hi - (b["join_lo"] - b["launch_hi"]))
        waits.append(dict(band=i, serial_len_to_join_end=(lo, hi), observed=b["wait"],
                          expected=(first, last), residual=(b["wait"]-last, b["wait"]-first)))
    rest = case["total"] - case["counts"]["later_wait"]
    return dict(waits=waits, expected_wall=[rest+sum(w["expected"][i] for w in waits)
                                           for i in (0, 1)])


def _profile(rows, image, number):
    p = _read(rows, "PROFILE", "pass mode boot data restored fast_on fast_end fast_off ok")
    if ((p["pass"], p["mode"], p["boot"], p["restored"], p["ok"]) !=
            (number, image["mode"], image["boot"], image["boot"], 1)):
        raise ValueError("PI profile or restoration mismatch")
    registers = [p[k] for k in ("fast_on", "fast_end", "fast_off")]
    if p["mode"] == "image_c":
        if p["data"] != 0x000f0028 or [v >> 16 for v in registers] != [0x5b06, 0x5b06, 0x5b00]:
            raise ValueError("expected armed, still active, then disarmed mode 6")
    elif p["data"] != p["boot"] or any(registers):
        raise ValueError("fallback must use boot PI without a fast arm")
    return p


def verify(lines, *, tuned=False):
    rows = deque(line.split(",") for line in lines)
    verify_q8_band.checked_prefix(rows)
    image = _read(rows, "IMAGE", "mode boot tuned fast_raw trace_raw ok") if tuned else None
    prep = _read(rows, "PREP", "start end total")
    _duration(prep)
    board = _board(rows)
    if image:
        boot = sum(board[k] << (8*i) for i, k in enumerate(("lat", "pwd", "pgs", "rls")))
        fast, trace = image["fast_raw"] >> 16, image["trace_raw"] >> 16
        supported = fast == 0x5b00 and trace == 0x0800
        if (image["mode"] != ("image_c" if supported else "fallback") or
                (image["boot"], image["tuned"], image["ok"]) != (boot, 0x000f0028, 1) or
                (fast >> 8 == 0x5b and (fast != 0x5b00 or trace & 0x8000))):
            raise ValueError("inconsistent idle image C signatures or PI timing")
    cases = []
    for number, mode in enumerate(ORDER):
        profile = _profile(rows, image, number) if image else None
        case = _case(rows, number, mode)
        if profile:
            case["profile"] = profile
        cases.append(case)
    if _read(rows, "END", "pass errors") != {"pass": 1, "errors": 0} or list(rows) != [END.split(",")]:
        raise ValueError("missing or duplicate pipeline terminal")
    summary = {}
    for mode in ("serial", "overlap"):
        group = [c for c in cases if c["mode"] == mode]
        parts = {k: mean(c["counts"][k] for c in group) for k in group[0]["counts"]}
        wall = mean(c["total"] for c in group)
        summary[mode] = dict(**parts, wall=wall, with_prep=wall + prep["total"])
    for c in cases[1:3]:
        c["conditional"] = _conditional((cases[0], cases[3]), c)
    delta = {k: summary["serial"][k] - summary["overlap"][k] for k in summary["serial"]}
    result = dict(mode="boot", vector_prep=prep, board=board, cases=cases,
                  serial=summary["serial"], overlap=summary["overlap"], saved=delta)
    if image:
        result.update(mode=image["mode"], image=image, timing_usable=image["mode"] == "image_c")
    return result
