"""TBKR/TBKS. One rolling expert landing, two warm dense landings."""
try:
    from tinybrain_joint_ring_log import _validate as ring
    from tinybrain_joint_cache_log import bind_cache
    from tinybrain_scale_cache_log import FIELDS, ROW, prior
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path

    ring = run_path(str(Path(__file__).with_name("joint_ring_receipt.py")))["_validate"]
    bind_cache = run_path(str(Path(__file__).with_name("joint_cache_receipt.py")))["bind_cache"]
    shapes = run_path(str(Path(__file__).with_name("scale_cache_receipt.py")))
    FIELDS, ROW, prior = (shapes[k] for k in ("FIELDS", "ROW", "prior"))


def validate(lines, *, physical=True, scale):
    tag = "TBKS" if scale else "TBKR"
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [r.strip() for r in lines if r.startswith("TB") and r[4:5] == ","]
    start = next((j for j, r in enumerate(rows) if r.startswith(tag+",DCACHE,")), -1)
    end = len(rows)-3
    if not 0 < start < end or not rows[start-1].startswith(tag+",RING,"):
        raise ValueError(f"{tag} requires DCACHE and SCALE after RING")
    result = ring(rows[:start]+rows[end:], physical, tag, "54425257", True)
    phases = result["phases"]
    split = start+3*len(phases)
    if end-split != 2*len(phases):
        raise ValueError(f"{tag} incomplete cache bins")
    # Both cold fills and rolling bypasses use slot 0. Only warm Q/K/V/O
    # and head alternate. Native scratch resets the primary history only.
    indexed = (lambda p, slot: prior(p, slot)[0]) if scale else False
    bind_cache(result, rows[start:split], tag, indexed)
    for p in phases:
        i = p["i"]
        p["scale"] = []
        for slot in range(2):
            row = rows[split+2*i+slot]
            match = ROW.fullmatch(row[5:]) if row.startswith(tag+",") else None
            counts = prior(p, slot)
            cache = p["dcache"][slot]
            if (not match or tuple(map(int, match.groups())) != (i, slot, *counts)
                    or sum(counts) != cache["calls"]):
                raise ValueError(f"{tag} phase {i} slot {slot} prior packet mismatch")
            visits = cache["bytes"]//16
            if scale:
                visits = sum(a*b for a,b in zip(counts, (512,48,32,16,192,39,27), strict=True))
            p["scale"].append(dict(zip(FIELDS, (i, slot, *counts)), visits=visits))
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
