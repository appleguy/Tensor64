"""Rebind the frozen V8 depth table *after* the actual post-attention route.

Each output goes to its original 768-float plane. Nothing in this function
changes the logical weight, accumulation order, or speculative list.
"""
from math import ceil
from .v6_order_price import IDENTITY, Q4, Q6, unpack
from .v6_stream_price import PINS, HZ

ARMS = ("free", "lookup", "indexed", "upper")


def schedule(label):
    base, sep, arm = label.partition(".")
    if sep and arm not in ARMS:
        raise ValueError("unknown rank pricing "+arm)
    return base, arm


def calibration(table, q4, q6):
    for x, target in ((q4,Q4), (q6,Q6)):
        if (x["target"] != target or x["rom_zhash"] != PINS[target]
                or x["evidence"] != "MEASURED-PHYS" or x["hz"] != HZ):
            raise ValueError("rank control mismatch")
    entries = table["entries"]
    if set(entries) != {"288","420"} or any(len(group) != 625 for group in entries.values()):
        raise ValueError("incomplete depth LUT")
    for group in entries.values():
        for order in group:
            if not 0 <= order <= 255:
                raise ValueError("rank byte")
            unpack(order)
    if entries["288"][619]!=180 or entries["420"][460]!=99:
        raise ValueError("physical rank witnesses differ")
    rates = {}
    for down, panel in (("288", q4), ("420", q6)):
        fees = panel["transfer_assumption"]
        target = rates[down] = {}
        for key in ("changed","unchanged"):
            row = fees[key]
            target[key] = dict(free=0, lookup=row["nominal"], indexed=row["nominal"],
                               upper=row["high"], selector=row["selector"])
    # The indexed identity appeared faster than direct on this Q4 fixture.
    # Test keeping none of that effect when moving an expert to another plane.
    swap = q4["pairs"]["order"]
    changed = rates["288"]["changed"]
    changed["indexed"] = changed["selector"]+max(0,ceil(swap["median"]["excluding_pi"]))
    changed["upper"] = (ceil(q4["pairs"]["lookup"]["ranges"]["lookup"][1])+
                        max(0,ceil(swap["ranges"]["excluding_pi"][1])))
    return dict(entries=entries, rates=rates)


def bind(cal, arm, down, owners):
    if not arm:
        return IDENTITY, 0, 0
    if len(owners)!=4:
        raise ValueError("expected four original ranks")
    idx=0
    for pages in owners:
        if len(pages)>4:
            raise ValueError("depth outside LUT")
        idx=5*idx+len(pages)
    perm=unpack(cal["entries"][str(down)][idx])
    fees=cal["rates"][str(down)]["unchanged" if perm==IDENTITY else "changed"]
    return perm, fees[arm], min(fees[arm],fees["selector"])


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.160
