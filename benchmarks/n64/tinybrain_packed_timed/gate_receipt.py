"""TBGE. 0 paired, 1 two DMAs then both calls, 2 serial halves, 3 early up."""
END = "TBGE,END,cases=4,runs=8,bad=0,drain=1"


def record(line, kind, names):
    fields = line.split(",")
    if fields[:2] != ["TBGE", kind] or [s.partition("=")[0] for s in fields[2:]] != names.split():
        raise ValueError("TBGE record shape")
    return {k: int(s.partition("=")[2], 0) for k, s in zip(names.split(), fields[2:])}


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBGE,")]
    boot = f"TBGE,BOOT,build=tbge28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    if len(rows) != 24 or rows[0] != boot or rows[-1] != END:
        raise ValueError("TBGE boot, rows or terminal")
    it = iter(rows[1:-1])
    runs = []
    for k, mode in enumerate((0, 1, 2, 3, 3, 2, 1, 0)):
        r = record(next(it), "RUN", "k mode prep ready drain end")
        if ((r["k"], r["mode"]) != (k, mode) or
                not 0 <= r["prep"] < r["ready"] < r["drain"] < r["end"] < 2**31):
            raise ValueError("TBGE mode, cache or drain")
        parts = []
        for i in range(2 if mode else 1):
            b = record(next(it), "PART",
                       "k i src dst n issue post first last idle join enter leave release polls raw final")
            if ((b["k"], b["i"], b["src"], b["dst"], b["n"]) !=
                    (k, i, 0x10081000+(1+i if mode else 0)*0x20000, 0x2fac0+i*28416, 28416 if mode else 56832)):
                raise ValueError("TBGE geometry")
            if (not r["ready"] <= b["issue"] < b["post"] <= b["last"] < b["idle"]
                    <= b["join"] <= b["enter"] < b["leave"] <= b["release"] <= r["drain"]
                    or not b["post"] < b["first"] < b["idle"]
                    or b["raw"] not in (1, 3, 9, 11) or b["final"] not in (0, 8)
                    or not 2 <= b["polls"] <= b["idle"]-b["post"]):
                raise ValueError("TBGE status or event order")
            parts.append(b)
        if mode:
            gate, up = parts
            if (gate["join"] > up["issue"] or gate["release"] > up["enter"]
                    or mode == 1 and up["join"] > gate["enter"]
                    or mode == 2 and gate["release"] > up["issue"]
                    or mode == 3 and (up["first"] > gate["enter"] or gate["release"] > up["idle"])):
                raise ValueError("TBGE PI or consumer ownership")
        runs.append(dict(**r, parts=parts))
    return dict(physical=physical, hz=46875000, runs=runs, terminal=END)
