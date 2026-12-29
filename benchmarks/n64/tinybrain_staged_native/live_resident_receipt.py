"""TBLC. Decode the ordinary TBRQ path and its single answer-wide LIVE row."""
import re
try:
    from tinybrain_staged_resident_attention_log import validate as attention
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    attention = run_path(str(Path(__file__).with_name("resident_attention_receipt.py")))["validate"]

LAYERS = 12
BAND = 56 * 512


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith(("TBLC,", "TBRQ,"))]
    if (not physical or len(rows) < 5 or not rows[0].startswith("TBLC,MEDIA,build=tblc28,")
            or any(s.startswith(("TBRQ,", "TBLC,FAIL,", "TBLC,NO_CART,")) for s in rows)):
        raise ValueError("TBLC requires the live physical guest")
    live = re.fullmatch(r"TBLC,LIVE,fills=([0-9]+),hits=([0-9]+),replaced=([0-9]+)", rows[-4])
    if not live or not rows[-5].startswith("TBLC,LAND,") or not rows[-3].startswith("TBLC,IDS,"):
        raise ValueError("TBLC missing or misplaced LIVE row")
    fills, hits, replaced = map(int, live.groups())
    base = ["TBRQ," + row[5:] for row in rows[:-4] + rows[-3:]]
    base[0] = base[0].replace("build=tblc28,", "build=tbrq28,", 1)
    result = attention(base, extra_hits=hits)
    steps = result["ids"]["steps"]
    # Prefill fills each slot once. Every later layer either hits or replaces.
    if fills != LAYERS + replaced or hits + replaced != LAYERS * steps:
        raise ValueError("TBLC inconsistent demand, hits or replacements")
    phases = result["phases"]
    sd_calls = sum(p["sd_calls"] for p in phases) - hits
    if sd_calls != result["state"]["stages"]:
        raise ValueError("TBLC SD stage count")
    result["live"] = dict(fills=fills, hits=hits, replaced=replaced,
                          fill_bytes=fills*BAND, hit_bytes=hits*BAND,
                          sd_calls=sd_calls, sd_bytes=sum(p["sd_bytes"] for p in phases)-hits*BAND,
                          pi_bytes=sum(p["pi_bytes"] for p in phases))
    # Only the aggregate is on the wire. Preserve known phase PI and clocks.
    for p in phases[2:]:
        lo, hi = max(0, hits-LAYERS*(steps-1)), min(hits, LAYERS)
        p["live_hit_bounds"] = [lo, hi]
        for key, scale in (("sd_calls", 1), ("sd_bytes", BAND)):
            lower, upper = p[key]-hi*scale, p[key]-lo*scale
            p[key+"_bounds"] = [lower, upper]
            p[key] = lower if lower == upper else None
    result["media"]["build"] = "tblc28"
    result["terminal"] = rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
