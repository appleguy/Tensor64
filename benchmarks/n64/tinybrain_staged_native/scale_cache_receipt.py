"""TBZI and TBZT. Reconcile previous packets per private landing."""
import re

try:
    from tinybrain_down_cache_log import validate_cache
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    validate_cache = run_path(str(Path(__file__).with_name("down_cache_receipt.py")))["validate_cache"]


FIELDS = ("i", "slot", "full", "q4", "d4", "d6", "v", "h", "t")
ROW = re.compile("SCALE" + "".join(f",{key}=([0-9]+)" for key in FIELDS))


def prior(p, slot):
    i = p["i"]
    if not i or (slot and i == 1):
        return (0,)*7
    if slot:
        # First warm slot 1 is unknown. On subsequent steps the last
        # occupant is the 72-row head tail from the preceding step.
        return (int(i == 2), 168, 0, 0, 24, 153, int(i > 2))
    used = [mask.bit_count() for mask in p["resident_expert"]["used"]]
    half = sum(used[l] for l in (0,3,6,9,10,11))
    n = sum(used)
    # Native scratch separates QKVO, G/U/down and the head. Each layer
    # loses its last O and last down, and head loses its last primary band.
    factor = 2 if i == 1 else 1
    return (25, 16*n+168*factor-12, 12*(n-half)-6, 12*half-6, 24*factor, 154*factor-1, 0)


def validate(lines, *, physical=True, scale, strip=False):
    tag = ("TB4T" if scale else "TB4I") if strip else ("TBZT" if scale else "TBZI")
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [r.strip() for r in lines if r.startswith("TB") and r[4:5] == ","]
    start = next((j for j,r in enumerate(rows) if r.startswith(tag+",SCALE,")), -1)
    end = next((j for j,r in enumerate(rows) if r.startswith(tag+",PAGES,")), -1)
    if not 0 < start < end or not rows[start-1].startswith(tag+",DCACHE,"):
        raise ValueError(f"{tag} needs SCALE after DCACHE and before PAGES")
    result = validate_cache(rows[:start]+rows[end:], physical=physical, tag=tag,
                            indexed=(lambda p,s: prior(p,s)[0]) if scale else True)
    if end-start != 2*len(result["phases"]):
        raise ValueError(f"{tag} incomplete SCALE bins")
    for p in result["phases"]:
        p["scale"] = []
        for slot in range(2):
            i = p["i"]
            row = rows[start+2*i+slot]
            match = ROW.fullmatch(row[5:]) if row.startswith(tag+",") else None
            counts = prior(p,slot)
            cache = p["dcache"][slot]
            if (not match or tuple(map(int,match.groups())) != (i,slot,*counts)
                    or sum(counts) != cache["calls"]):
                raise ValueError(f"{tag} phase {i} slot {slot} prior packet mismatch")
            visits = 512*cache["indexed"]
            if scale:
                visits += sum(a*b for a,b in zip(counts[1:], (48,32,16,192,39,27)))
            p["scale"].append(dict(zip(FIELDS,(i,slot,*counts)), visits=visits))
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
