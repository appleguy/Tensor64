"""CPU component receipts. Cold means D-cache flushed before Count, not cold I-cache."""
from statistics import median

CORE = ("norm", "swiglu", "gate4", "down4", "down6h", "down6f", "head6h", "head6f",
        "combine", "argmax", "tie", "scan104", "scan128")
LIVE = ("dots", "top4", "route", "rope_append", "qk", "softmax", "av", "grouped", "oadd")
HZ = 46_875_000


def validate(lines, *, physical=True, live=False):
    if isinstance(lines, str):
        lines = lines.splitlines()
    prefix, order = ("TBCL", LIVE) if live else ("TBCC", CORE)
    lines = [s.strip() for s in lines if s.startswith(("TBCC,", "TBCL,"))]
    boot = (f"{prefix},BOOT,build={prefix.lower()}28,aux={int(physical)},"
            "boot=0x03071240,final=0x03071240,hz=46875000")
    end = f"{prefix},END,cases={len(order)},runs=5,bad=0,drain=1"
    if len(lines) != len(order)+2 or lines[0] != boot or lines[-1] != end:
        raise ValueError("invalid CPU donor boot, count or handback")
    result = {}
    for i, name in enumerate(order):
        parts = lines[i+1].split(",")
        if (parts[:4] != [prefix, "OP", f"id={i}", "name="+name]
                or [p.partition("=")[0] for p in parts[4:]] != ["word", "cold", "t1", "t2", "t3", "t4"]):
            raise ValueError("unexpected CPU operation")
        word, cold, *warm = [int(p.partition("=")[2], 0) for p in parts[4:]]
        if not (0 <= word < 2**32 and all(0 < t < HZ for t in [cold]+warm)):
            raise ValueError("CPU witness or duration")
        result[name] = dict(word=word, cold=cold, repeat=warm, median=median(warm),
                            minimum=min(warm), maximum=max(warm))
    if live:
        for a, b in (("top4", "route"), ("av", "grouped")):
            if result[a]["word"] != result[b]["word"]:
                raise ValueError("split versus intact output")
    elif [result[n]["word"] for n in order[-4:]] != [31928, 21661, 21661, 21661]:
        raise ValueError("selection or tie order")
    return dict(physical=physical, live=24 if live else None, hz=HZ, operations=result, terminal=end)
