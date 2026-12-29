"""TBJT scoped Count observations. Completion timestamps are upper bounds."""
import re

try:
    from tinybrain_joint_attention_log import validate_attention
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    validate_attention = run_path(str(Path(__file__).with_name("joint_attention_receipt.py")))["validate_attention"]

CACHE = "i role slot calls bytes ticks".split()
EVENT = "i kind role layer job part slot bytes start end done".split()
META = "i hz rows drop probe reps".split()
PI = "PI_ISSUE_TO_OBSERVED_IDLE"
SP = "SP_LAUNCH_TO_OBSERVED_HALT"
PAIRS = {PI:"CPU_PI_WAIT", SP:"CPU_SP_WAIT", "SP_DMA_IN":"CPU_DMA_WAIT",
         "SP_DMA_OUT":"CPU_DMA_WAIT"}
KINDS = set(PAIRS) | set(PAIRS.values()) | {
    "OP","CPU_SETUP","CPU_ISSUE","CPU_REDUCE","CPU_FOLD","CACHE_WBINV","PROJECT","HEAD_SCAN"}


def _decode(line, name, fields):
    parts = line.split(",")
    if len(parts) != len(fields)+2 or parts[:2] != ["TBJT", name]:
        raise ValueError("TBJT unexpected "+name+" layout")
    result = {}
    for key, pair in zip(fields, parts[2:]):
        k, sep, v = pair.partition("=")
        if k != key or not sep:
            raise ValueError("TBJT wrong field")
        if k == "kind" and v in KINDS:
            result[k] = v
        elif re.fullmatch("[0-9]+", v) or (k == "layer" and v == "-1"):
            result[k] = int(v)
        else:
            raise ValueError("TBJT invalid "+k)
    if result["i"] != 3:
        raise ValueError("TBJT wrong decision")
    return result


def _cache(p, bins):
    expected = {(r,s): n for r,n in enumerate((72,24,24,72)) for s in (0,1)}
    expected.update({(4,0):384, (5,0):384, (6,0):576, (7,0):154, (7,1):154,
                     (8,2):p["calls"]-p["direct_calls"]})
    if ([(b["role"],b["slot"]) for b in bins] != sorted(expected)
            or any(b["calls"] != expected[b["role"],b["slot"]] or
                   b["bytes"] % 512 or not 512*b["calls"] <= b["bytes"] <= 65536*b["calls"]
                   for b in bins)
            or sum(b["ticks"] for b in bins) != p["rail"]["cache"]
            or sum(b["bytes"] for b in bins) != p["pi_bytes"]
            or sum(b["bytes"] for b in bins if b["slot"] < 2) != p["direct_bytes"]):
        raise ValueError("TBJT cache bins do not close")


def _events(p, events):
    walls = [0]*11
    cursor = 0
    projects, scans, transfers, launches = set(), set(), set(), set()
    for j, e in enumerate(events):
        k, r, sl = e["kind"], e["role"], e["slot"]
        a, b = e["start"], e["end"]
        key = r, e["layer"], e["job"], sl
        if (not 0 <= a <= b <= p["ticks"] < 2**32 or e["done"] > 1
                or (k not in PAIRS and k not in PAIRS.values() and e["done"])):
            raise ValueError("TBJT invalid time or completion")
        if k == "OP":
            if a != cursor or r >= len(walls) or sl != 3 or e["layer"] != -1:
                raise ValueError("TBJT owner partition")
            walls[r] += b-a
            cursor = b
        elif k == "CPU_SETUP":
            if sl != 3 or r > 7:
                raise ValueError("TBJT setup key")
        elif sl > 1 or r > 7:
            raise ValueError("TBJT invalid landing")
        elif k == "PROJECT":
            if key in projects:
                raise ValueError("TBJT duplicate project")
            projects.add(key)
        elif k == "HEAD_SCAN":
            scans.add(key)
        elif k in PAIRS:
            w = events[j+1] if j+1 < len(events) else None
            if (not w or w["kind"] != PAIRS[k] or w["start"] < a or
                    any(e[x] != w[x] for x in ("end","done","role","slot","layer","job","part","bytes"))):
                raise ValueError("TBJT missing paired wait")
            if k == SP:
                launches.add(key)
            if k == PI:
                if j < 2 or key in transfers:
                    raise ValueError("TBJT duplicate or missing PI issue")
                cache, issue = events[j-2:j]
                if (cache["kind"] != "CACHE_WBINV" or issue["kind"] != "CPU_ISSUE"
                        or cache["end"] > a or issue["start"] != a or issue["end"] > w["start"]
                        or any(cache[x] != e[x] or issue[x] != e[x]
                               for x in ("role","slot","layer","job","bytes"))):
                    raise ValueError("TBJT cache or PI issue order")
                transfers.add(key)
        elif k in PAIRS.values() and (not j or PAIRS.get(events[j-1]["kind"]) != k):
            raise ValueError("TBJT orphan wait")
    head = (7,-1,7,1)
    selected = {(r,0,0,0) for r in range(7)} | {(6,1,0,0), head}
    requests = selected | {(r,0,1,1) for r in range(4)} | {(7,-1,8,0)}
    if (cursor != p["ticks"] or walls != [w["wall"] for w in p["operators"].values()]
            or projects != selected or launches != selected or scans != {head} or transfers != requests):
        raise ValueError("TBJT incomplete operator or packet coverage")


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    end = len(rows)-3
    start = next((j for j,r in enumerate(rows) if r.startswith("TBJT,TCACHE,")), end)
    result = validate_attention(rows[:start]+rows[end:], physical=physical, active=True,
                                tag="TBJT", build="tbjt29")
    if len(result["phases"]) < 4:
        if start != end:
            raise ValueError("TBJT unexpected sample before second decode")
        return result
    if start >= end or not rows[start-1].startswith("TBJT,ATPI,"):
        raise ValueError("TBJT missing trace")
    p = result["phases"][3]
    j = start
    while j < end and rows[j].startswith("TBJT,TCACHE,"):
        j += 1
    bins = [_decode(r,"TCACHE",CACHE) for r in rows[start:j]]
    events = [_decode(r,"TRACE",EVENT) for r in rows[j:end-1]]
    m = _decode(rows[end-1],"TMETA",META)
    if (m["drop"] or not 0 < m["rows"] == len(events) <= 3072 or m["hz"] != 46875000
            or m["reps"] != 64 or not 0 < m["probe"] < 2**32):
        raise ValueError("TBJT incomplete trace or calibration")
    _cache(p, bins)
    _events(p, events)
    p.update(tcache=bins, trace=events, tmeta=m)
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
