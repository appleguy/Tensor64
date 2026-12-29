"""Standalone TBQT log decoder. Uses only the Python standard library."""

END = "TBQT,END,cases=24,runs=5,bad=0,drain=1"
PLAN = (  # Format, width, output rows, valid packet bytes
    (0, 768, 128, 56832),
    (0, 512, 64, 18944),
    (1, 512, 64, 26880),
    (1, 768, 104, 65520),
    (1, 768, 72, 45360),
    (0, 768, 64, 28416),
)
KEYS = {
    "CASE": "id fmt rows bytes strip prep before after t0 t1 t2 t3 t4",
    "EXTRA": "id arm asp raw drain",
    "WAIT": "id k n busy sum max lower lmax first next dma dbusy dsum ready folds fold final",
}


def _read(line, kind):
    fields = line.split(",")
    keys = KEYS[kind].split()
    if fields[:2] != ["TBQT", kind] or [f.partition("=")[0] for f in fields[2:]] != keys:
        raise ValueError("TBQT malformed " + kind)
    out = {}
    for key, field in zip(keys, fields[2:]):
        value = field.partition("=")[2]
        if key == "arm":
            out[key] = value
        elif value.isascii() and value.isdecimal() and len(value) <= 10 and int(value) < 2**31:
            out[key] = int(value)
        else:
            raise ValueError("TBQT invalid " + key)
    return out


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBQT,")]
    boot = f"TBQT,BOOT,build=tbqt29,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    if len(rows) != 98 or rows[0] != boot or rows[-1] != END:
        raise ValueError("TBQT boot, length or terminal")
    cases = []
    for i in range(24):
        fmt, width, nr, size = PLAN[i//4]
        c = _read(rows[1+i], "CASE")
        a = _read(rows[25+i], "EXTRA")
        arm = "cnnc"[i%4]
        slabs = width//256
        n = nr//8*slabs
        if [c[k] for k in ("id", "fmt", "rows", "bytes", "strip", "before", "after")] != [
                i, fmt, nr, size, 0, 0, 1+fmt+20*(arm=="n")]:
            raise ValueError("TBQT shape or residency")
        if (a["id"], a["arm"], a["raw"]) != (i, arm, n*(8 if fmt else 16)):
            raise ValueError("TBQT arm or raw coverage")
        if not min(c["prep"], a["asp"], a["drain"], *(c[f"t{j}"] for j in range(5))):
            raise ValueError("TBQT zero interval")
        c.update(a, cols=width, waits=[])
        for j in range(2):
            t = _read(rows[49+i*2+j], "WAIT")
            if (t["id"], t["k"], t["n"], t["dma"], t["folds"]) != (i, 2+j, n, 2*n+slabs, n):
                raise ValueError("TBQT launch, DMA or fold count")
            t["other"] = c[f"t{j+2}"] - t["sum"] - t["dsum"] - t["ready"] - t["fold"]
            if (t["busy"] > n or t["dbusy"] > t["dma"] or t["other"] < 0
                    or not 0 < t["final"] <= t["fold"] or not min(t["ready"], t["dsum"])
                    or not 0 < min(t["first"], t["next"]) <= t["max"] <= t["sum"]
                    or t["max"] != max(t["first"], t["next"])
                    or t["first"] + t["next"] > t["sum"]
                    or not t["lmax"] <= t["lower"] <= t["sum"] or t["lmax"] > t["max"]):
                raise ValueError("TBQT bounds or overlapping attribution")
            c["waits"].append(t)
        c["warm"] = (c["t1"]+c["t4"])/2
        cases.append(c)
    return dict(physical=physical, cases=cases, hz=46875000, terminal=END)
