"""Strict TBTR decode for the bounded ordinary-SD physical witness."""
from collections import deque
import re

if __package__:
    from .tinybrain_answer_log import _number
else:
    from tinybrain_answer_log import _number

PREFIX = "TBTR,"
END_PREFIX = "TBTR,END,"
HZ = 46_875_000
EVENTS = ("sd_lo", "sd_hi", "sd_result", "pi_lo", "pi_hi", "pi_idle", "pi_join",
          "use_lo", "use_hi", "last_use")
MASK = (1 << len(EVENTS)) - 1
EDGES = ("local", "matrix", "expert")
IDENTITY = ("lba", "sectors", "cart", "dram", "edge")
HEX_FIELDS = {"cart", "dram", "sd", "boot", "terminal"}
SIGNED = {"pi", "rc", "release", "reopen"}
TEXT_FIELDS = {"build", "arms", "mode", "reason", "kind"}


def _row(rows, tag, fields):
    parts = (rows.popleft() if rows else "").split(",")
    fields = fields.split()
    if parts[:2] != ["TBTR", tag] or len(parts) != len(fields) + 2:
        raise ValueError(f"TBTR missing or malformed {tag}")
    record = {}
    for field, part in zip(fields, parts[2:], strict=True):
        key, sep, value = part.partition("=")
        if key != field or not sep or not value:
            raise ValueError(f"TBTR wrong {tag} field {field}")
        if field in HEX_FIELDS:
            if not re.fullmatch(r"0x[0-9a-f]{8}", value):
                raise ValueError(f"TBTR invalid hex field {field}")
            record[field] = int(value, 16)
        elif field in TEXT_FIELDS:
            record[field] = value
        else:
            record[field] = _number(value, signed=field in SIGNED)
    return record


def _arm(rows, arm, cap):
    requests = []
    while rows and rows[0].startswith("TBTR,REQ,"):
        req = _row(rows, "REQ", "arm id lba sectors cart dram edge sd pi mask")
        if (req["arm"] != arm or req["id"] != len(requests) or len(requests) >= cap
                or req["mask"] != MASK or req["sd"] & 0xC0000000 or req["pi"] != 1
                or req["edge"] >= len(EDGES) or req["lba"] > 0xFFFFFFFF
                or not 2 <= req["sectors"] <= 254 or req["cart"] not in (0x12000200, 0x12020200)
                or req["dram"] % 8 or req["dram"] + req["sectors"] * 512 > 8 * 1024 * 1024):
            raise ValueError("TBTR invalid staged request")
        ticks = {}
        for kind in EVENTS:
            stamp = _row(rows, "EVENT", "arm id kind t")
            if (stamp["arm"], stamp["id"], stamp["kind"]) != (arm, req["id"], kind):
                raise ValueError("TBTR event identity or order changed")
            ticks[kind] = stamp["t"]
        if list(ticks.values()) != sorted(ticks.values()):
            raise ValueError("TBTR noncausal event clocks")
        req["ticks"] = ticks
        requests.append(req)
    check = _row(rows, "CHECK", "arm lo hi requests lost local matrix expert rc")
    if (check["arm"] != arm or check["requests"] != len(requests)
            or check["lost"] or check["rc"] or check["lo"] > check["hi"]):
        raise ValueError("TBTR incomplete or failed arm")
    _ownership(requests, check)
    return dict(check=check, requests=requests)


def _ownership(requests, check):
    carries = dict.fromkeys(EDGES, 0)
    cart_release = {}
    prev = None
    live_landings = []
    for req in requests:
        t = req["ticks"]
        if t["sd_lo"] < check["lo"] or t["last_use"] > check["hi"]:
            raise ValueError("TBTR request outside arm")
        if t["sd_lo"] < cart_release.get(req["cart"], 0):
            raise ValueError("TBTR cart source reused before PI handback")
        cart_release[req["cart"]] = t["pi_join"]
        if prev:
            p = prev["ticks"]
            if (t["sd_lo"] < p["sd_result"] or t["pi_lo"] < p["pi_join"]
                    or t["use_lo"] < p["use_hi"]
                    or check["arm"] == 0 and t["sd_lo"] < p["pi_join"]):
                raise ValueError("TBTR concurrent ownership violation")
            if t["sd_hi"] < p["use_hi"]:
                carries[EDGES[req["edge"]]] += 1
        live_landings = [r for r in live_landings if r["ticks"]["last_use"] > t["pi_lo"]]
        if any(req["dram"] < r["dram"] + r["sectors"] * 512
               and r["dram"] < req["dram"] + req["sectors"] * 512 for r in live_landings):
            raise ValueError("TBTR PI landing overlaps a live payload")
        live_landings.append(req)
        prev = req
    if any(check[key] != count or check["arm"] == 0 and count
           for key, count in carries.items()):
        raise ValueError("TBTR carry counts differ from observed timestamps")


def verify(lines):
    """Return measured brackets and sampled endpoints after validated handback."""
    lines = [line for line in lines if line.startswith(PREFIX)]
    rows = deque(lines)
    plan = _row(rows, "PLAN", "build memory context prompt layers arms cap hz")
    if plan != dict(build="tbtr28", memory=8388608, context=128, prompt=23, layers=1,
                    arms="serial/overlap", cap=512, hz=HZ):
        raise ValueError("TBTR unexpected plan")
    serial, overlap = [_arm(rows, arm, plan["cap"]) for arm in range(2)]
    idle = _row(rows, "IDLE", "checked boot terminal guards idle error denied")
    end = _row(rows, "END", "mode reason parity release reopen restored ok")
    if (rows or end["restored"] != 1 or end["ok"] != 1 or end["release"] or end["reopen"]
            or idle["guards"] != 1 or idle["idle"] != 1 or idle["error"] or idle["denied"]
            or idle["boot"] != idle["terminal"]):
        raise ValueError("TBTR invalid terminal or failed handback")
    matched = [tuple(r[k] for k in IDENTITY) for r in serial["requests"]]
    if matched != [tuple(r[k] for k in IDENTITY) for r in overlap["requests"]]:
        raise ValueError("TBTR staged request identities differ")
    timed = end["mode"] == "sd"
    if timed:
        s, p = serial["check"], overlap["check"]
        if (not matched or end["reason"] != "trace" or end["parity"] != 1
                or idle["checked"] != 1 or s["hi"] > p["lo"]
                or not (p["local"] or p["matrix"]) or not p["expert"]):
            raise ValueError("TBTR incomplete physical witness")
    elif (end["mode"] != "unsupported" or end["reason"] != "mount" or end["parity"]
          or matched or any(arm["check"][k] for arm in (serial, overlap) for k in ("lo", "hi"))):
        raise ValueError("TBTR invalid unsupported fallback")
    return dict(schema="tbtr-observed-v1", mode=end["mode"], timing_usable=timed,
                plan=plan, arms=dict(serial=serial, overlap=overlap), idle=idle,
                end=end, terminal=lines[-1])
