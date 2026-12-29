"""Standalone TBPT log check. Each case includes one first and four hot calls."""
from statistics import median

# fmt, rows, packet bytes, autonomous strip
PLAN = (
    (0, 128, 56832, 0), (3, 64, 52224, 0), (3, 64, 52224, 0),
    (0, 64, 18944, 0), (1, 64, 26880, 0), (2, 64, 26880, 0),
    (4, 64, 52224, 0), (4, 64, 52224, 0),
    (1, 128, 80640, 0), (2, 128, 80640, 0),
    (2, 104, 65520, 0), (1, 72, 45360, 0),
    (2, 104, 65520, 1), (1, 72, 45360, 1),
    (1, 104, 65520, 0), (1, 104, 65520, 1),
    (2, 72, 45360, 0), (2, 72, 45360, 1),
)
END = "TBPT,END,cases=18,runs=5,bad=0,drain=1"


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    lines = [s.strip() for s in lines if s.startswith("TBPT,")]
    boot = f"TBPT,BOOT,build=tbpt28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    if len(lines) != len(PLAN)+2 or lines[0] != boot or lines[-1] != END:
        raise ValueError("TBPT boot, terminal or row count")
    return dict(physical=physical, cases=read_cases(lines[1:-1], "TBPT"), terminal=END)


def read_cases(lines, prefix):
    if len(lines) != len(PLAN):
        raise ValueError("case count")
    loaded = 0
    cases = []
    keys = "id fmt rows bytes strip prep before after t0 t1 t2 t3 t4".split()
    for i, (fmt, rows, size, strip) in enumerate(PLAN):
        fields = lines[i].split(",")
        if fields[:2] != [prefix, "CASE"] or [s.split("=")[0] for s in fields[2:]] != keys:
            raise ValueError("TBPT malformed case")
        record = {key: int(s.split("=", 1)[1]) for key, s in zip(keys, fields[2:])}
        image = 3 if strip else (1, 2, 2, 4, 4)[fmt]
        if ([record[k] for k in keys[:5]] != [i, fmt, rows, size, strip]
                or (record["before"], record["after"]) != (loaded, image)):
            raise ValueError("TBPT geometry or SP ownership")
        if (record["prep"] == 0) != (i in (2, 7)) or not 0 <= record["prep"] < 2**31:
            raise ValueError("TBPT preparation or reuse")
        times = [record[f"t{j}"] for j in range(5)]
        if not all(0 < t < 2**31 for t in times):
            raise ValueError("TBPT Count interval")
        if prefix == "TBPT":
            record.update(hot=median(times[1:]), hot_min=min(times[1:]), hot_max=max(times[1:]))
        cases.append(record)
        loaded = image
    return cases
