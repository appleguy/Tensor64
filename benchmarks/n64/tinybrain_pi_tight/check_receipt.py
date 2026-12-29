"""Tight boot-PI replay. Each transfer has a last confirmed busy bracket."""
import argparse
import json
from pathlib import Path

# Observed TBTP step 1. Preserve retained-sector +512 landing displacements.
# (scratch page, physical RDRAM, sectors, repetitions in the original token)
PLAN = (
    (1, 0x2ce480, 158, 125), (0, 0x2e7f00, 157, 124),
    (0, 0x2e7d00, 204, 108), (1, 0x2ce480, 204, 108),
    (0, 0x2e7f00, 203, 60), (0, 0x2e7f00, 25, 60),
    (1, 0x2ce480, 25, 60), (1, 0x2ce280, 204, 48),
    (0, 0x2e7f00, 204, 48), (1, 0x2ce480, 38, 24),
    (0, 0x2e7d00, 205, 24), (1, 0x2ce480, 20, 24),
    (1, 0x2ce480, 13, 12), (1, 0x2ce480, 203, 12),
    (1, 0x2ce280, 205, 12), (0, 0x2e7d00, 158, 1),
)
END = "V6PT,END,mode=boot,cases=32,errors=0,restored=1"


def geometry():
    return [(0x12000200+(p<<17), dst, sectors*512, n) for p, dst, sectors, n in PLAN]


def validate(lines, *, physical=True):
    return validate_plan(lines, physical, PLAN, geometry(), "V6PT", "v6pt28", END)


def validate_plan(lines, physical, plan, shapes, prefix, build, terminal):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = iter(line.strip() for line in lines if line.startswith(prefix+","))

    def read(tag, keys, **expected):
        line = next(rows, "")
        parts = line.split(",")
        if parts[:2] != [prefix, tag] or len(parts) != 2+len(keys.split()):
            raise ValueError(f"bad {tag} row: {line}")
        values = {}
        for k, item in zip(keys.split(), parts[2:]):
            name, raw = item.split("=", 1)
            v = raw if k in ("mode", "build") else int(raw, 0)
            if name != k or (k in expected and expected[k] != v):
                raise ValueError(f"bad {tag}.{k}")
            if isinstance(v, int) and not 0 <= v <= 0xffffffff:
                raise ValueError(f"range {tag}.{k}")
            values[k] = v
        return values

    boot = 0x03071240
    read("IMAGE", "mode boot aux ok", mode="boot", boot=boot, aux=int(physical), ok=1)
    read("BOOT", "build schema memory shapes cases", build=build, schema=1,
         memory=8388608, shapes=16, cases=32)
    cases = []
    for i in range(32):
        j = min(i, 31-i)
        src, dst, size, freq = shapes[j]
        if not physical:
            src = 0x10001000+plan[j][0]*0x1a000
        profile = read("PROFILE", "id mode boot data restored window ok", id=i, mode="boot",
                       boot=boot, data=boot, restored=boot, ok=1)
        c = read("CASE", "id index src dst bytes polls initial final bad guards",
                 id=i, index=j, src=src, dst=dst, bytes=size, bad=0, guards=0)
        t = read("TIME", "id begin posted first last idle joined", id=i)
        posted, first, last, idle, joined = (
            (t[k]-t["begin"]) & 0xffffffff for k in ("posted", "first", "last", "idle", "joined"))
        if (not 0 < posted <= first <= last < idle <= joined <= profile["window"] < 2**31
                or not c["initial"] & 1 or c["initial"] & ~11 or c["final"] & ~8 or c["polls"] < 2):
            raise ValueError(f"missing tight busy-to-idle witness {i}")
        cases.append(dict(**c, freq=freq, lower=last-posted, upper=idle, posted=posted,
                          joined=joined, idle_gap=idle-last, first_probe=first-posted))
    if next(rows, "") != terminal or next(rows, None) is not None:
        raise ValueError("bad terminal")
    return dict(physical=physical, mode="boot", cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--ares", action="store_true")
    args = parser.parse_args()
    print(json.dumps(validate(args.receipt.read_text(), physical=not args.ares), indent=2))
