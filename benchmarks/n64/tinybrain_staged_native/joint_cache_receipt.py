"""Matched cache preparation costs on the two direct landings and scratch."""
import re

try:
    from tinybrain_joint_attention_log import validate_attention
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    validate_attention = run_path(str(Path(__file__).with_name("joint_attention_receipt.py")))["validate_attention"]

FIELDS = ("i", "slot", "calls", "bytes", "indexed", "ticks")
ROW = re.compile("DCACHE" + "".join(f",{field}=([0-9]+)" for field in FIELDS))


def validate(lines, *, physical=True, indexed):
    tag, build = ("TBCX","tbcx29") if indexed else ("TBCK","tbck29")
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    first = next((j for j,s in enumerate(rows) if s.startswith(tag+",DCACHE,")), -1)
    end = len(rows)-3
    if (not 0 < first < end or not rows[first-1].startswith(tag+",ATPI,")
            or not rows[end].startswith(tag+",IDS,")):
        raise ValueError(f"{tag} needs DCACHE after ATPI")
    result = validate_attention(rows[:first]+rows[end:], physical=physical, active=True,
                                tag=tag, build=build)
    return bind_cache(result, rows[first:end], tag, indexed)


def bind_cache(result, rows, tag, indexed):
    first, end = 0, len(rows)
    if end-first != 3*len(result["phases"]):
        raise ValueError(f"{tag} missing or extra cache bins")
    for p in result["phases"]:
        i = p["i"]
        # Odd head packets include the short final band. Every attention
        # matrix begins in slot zero and has an even number of equal bands.
        secondary = (346, 154*65536-19968+12140544//2) if i>=2 else (0,0)
        primary = p["direct_calls"]-secondary[0], p["direct_bytes"]-secondary[1]
        scratch = p["calls"]-p["direct_calls"], p["pi_bytes"]-p["direct_bytes"]
        bins = []
        for s, (calls,n) in enumerate((primary,secondary,scratch)):
            row = rows[first+3*i+s]
            match = ROW.fullmatch(row[5:]) if row.startswith(tag+",") else None
            if not match:
                raise ValueError(f"{tag} invalid DCACHE layout")
            values = tuple(map(int, match.groups()))
            expected = 0
            if s < 2:
                expected = indexed(p,s) if callable(indexed) else (calls if indexed else 0)
            if (values[:-1] != (i,s,calls,n,expected)
                    or not 512*calls <= n <= 65536*calls or (not calls and values[-1])):
                raise ValueError(f"{tag} phase {i} landing {s} mismatch")
            bins.append(dict(zip(FIELDS,values)))
        if sum(row["ticks"] for row in bins) != p["rail"]["cache"]:
            raise ValueError(f"{tag} cache clocks do not close")
        p["dcache"] = bins
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
