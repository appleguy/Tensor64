"""Decode a guarded r3 answer with one observed post-prefill decision."""
from collections import deque
import re

if __package__:
    from . import tinybrain_answer_log as answer
else:
    import tinybrain_answer_log as answer

PREFIX = "TBTP,"
END_PREFIX = PREFIX + "END,"
WIRE = "sd_lo sd_hi sd_result pi_lo pi_hi pi_idle pi_join"
CORE_ORDER = [0] + [kind for _ in range(12) for kind in (1, 2)] + [3]
SENSE = dict(cpu="bracket", rsp="none", pi="observed", sd="observed",
             cart="lease", fpga="unsensed", rdram="lease", wire="unsensed")
TARGET_CART = (0x12000200, 0x12020200)


def _row(rows, tag, fields):
    raw = rows.popleft() if rows else ""
    parts = raw.split(",")
    fields = fields.split()
    if parts[:2] != ["TBTP", tag] or len(parts) != len(fields) + 2:
        raise ValueError(f"TBTP missing or malformed {tag}")
    record = {}
    for field, part in zip(fields, parts[2:], strict=True):
        key, sep, value = part.partition("=")
        if key != field or not sep or not value:
            raise ValueError(f"TBTP wrong {tag} field {field}")
        if tag == "SENSE":
            record[field] = value
        elif field in ("cart", "dram", "sd"):
            if not re.fullmatch(r"0x[0-9a-f]{8}", value):
                raise ValueError(f"TBTP invalid {field} address or status")
            record[field] = int(value, 16)
        else:
            record[field] = answer._number(value, signed=field in ("rc", "layer"))
    return record


def _ordered(record, fields):
    values = [record[field] for field in fields.split()]
    if sorted(values) != values:
        raise ValueError("TBTP reversed observed clocks")


def _requests(rows, trace):
    requests = []
    for index in range(trace["requests"]):
        req = _row(rows, "REQ", "id rail lba sectors cart dram edge sd rc mask")
        if req["id"] != index or req["rail"] not in (0, 1) or not req["sectors"]:
            raise ValueError("TBTP invalid or failed request")
        if req["rail"] == 0:
            if req["cart"] not in TARGET_CART or not 2 <= req["sectors"] <= 254 or req["sd"] & 0xC0000000 or req["rc"] != 1 or req["mask"] != 1023:
                raise ValueError("TBTP invalid staged source or status")
            ticks = _row(rows, "WIRE", "id " + WIRE)
            _ordered(ticks, WIRE)
        else:
            if req["cart"] or req["edge"] or req["sd"] or req["rc"] or req["mask"] not in (3072, 3968):
                raise ValueError("TBTP invalid SDK receipt")
            ticks = _row(rows, "SDK", "id lo hi")
            _ordered(ticks, "lo hi")
        use = _row(rows, "USE", "id lo hi last")
        _ordered(use, "lo hi last")
        if ticks.pop("id") != index or use.pop("id") != index:
            raise ValueError("TBTP request event identity mismatch")
        used = req["rail"] == 0 or bool(req["mask"] & 896)
        ready = ticks["hi"] if req["rail"] else ticks["pi_join"]
        if (used and (not use["lo"] or use["lo"] < ready)) or (not used and any(use.values())):
            raise ValueError("TBTP consumer precedes receipt or conflicts with mask")
        requests.append(dict(req, ticks=ticks, use=use))
    return requests


def verify(lines):
    relevant = [line for line in lines if line.startswith(PREFIX)]
    boundary = next((i for i, line in enumerate(relevant) if line.startswith(PREFIX + "TRACE,")), -1)
    if boundary <= 0 or not relevant[-1].startswith(END_PREFIX):
        raise ValueError("TBTP missing trace or terminal")
    # Share the r3 validation logic for standard rows, retaining the physical identity.
    stock = relevant[:boundary] + [relevant[-1]]
    stock = [answer.OVERLAP_PREFIX + line[len(PREFIX):] for line in stock]
    stock[0] = stock[0].replace("build=tbtp28,", "build=tbao28,", 1)
    if not relevant[0].startswith(PREFIX + "BOOT,build=tbtp28,"):
        raise ValueError("TBTP unexpected build")
    result = answer.verify_overlap(stock)
    result["boot"]["build"] = "tbtp28"
    result["terminal"] = relevant[-1]

    rows = deque(relevant[boundary:-1])
    trace = _row(rows, "TRACE", "step live input output lo hi requests lost phases phase_lost cap")
    sense = _row(rows, "SENSE", "cpu rsp pi sd cart fpga rdram wire")
    if sense != SENSE or trace["cap"] != 2048 or trace["lost"] or trace["phase_lost"] or trace["requests"] > trace["cap"] or trace["phases"] > 26:
        raise ValueError("TBTP incomplete record set")
    _ordered(trace, "lo hi")
    core = []
    for index in range(trace["phases"]):
        row = _row(rows, "CORE", "id kind layer lo hi")
        if row["id"] != index or row["kind"] != CORE_ORDER[index]:
            raise ValueError("TBTP unexpected core phase")
        _ordered(row, "lo hi")
        if row["lo"] < (core[-1]["hi"] if core else trace["lo"]) or row["hi"] > trace["hi"]:
            raise ValueError("TBTP core interval outside its ordered window")
        expected_layer = (index - 1) // 2 if row["kind"] in (1, 2) else (0 if index == 0 else 12)
        if row["layer"] != expected_layer:
            raise ValueError("TBTP core layer order changed")
        core.append(row)
    requests = _requests(rows, trace)
    waits = _row(rows, "TRACE_WAIT", "sd_polls pi_polls progress tail complete")
    if rows:
        raise ValueError("TBTP trailing trace rows")
    if result["timing_usable"]:
        if (result["ids"] != list(answer.REFERENCE) or not result["completed_sd_answer"]
                or (trace["step"], trace["live"], trace["input"], trace["output"]) != (1, 24, 31928, 21661)
                or trace["phases"] != 26 or not trace["requests"] or waits["complete"] != 1):
            raise ValueError("TBTP missing matched decision")
    elif requests or core or waits["complete"]:
        raise ValueError("TBTP unexpected fallback observations")
    result["token_trace"] = dict(schema="tbtp-observed-v1", trace=trace, sense=sense,
                                 core=core, requests=requests, waits=waits)
    return result
