"""TBCI: identical pipelined reads with full or trailer-only cache maintenance."""
END = "TBCI,END,cases=8,runs=4,bad=0,drain=1"


def fields(line, name, keys):
    cols = line.split(",")
    if cols[:2] != ["TBCI", name] or [s.partition("=")[0] for s in cols[2:]] != keys.split():
        raise ValueError("TBCI record shape")
    return {k: int(v.partition("=")[2], 0) for k, v in zip(keys.split(), cols[2:])}


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBCI,")]
    boot = f"TBCI,BOOT,build=tbci28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    if len(rows) != 38 or rows[0] != boot or rows[-1] != END:
        raise ValueError("TBCI boot, rows or terminal")
    runs = []
    for k in range(4):
        run = fields(rows[1+9*k], "RUN", "k selective drain end")
        if (run["k"] != k or run["selective"] != int(k in (1, 2))
                or not 0 < run["drain"] < run["end"] < 2**31):
            raise ValueError("TBCI policy order or drain")
        bands = []
        for i in range(8):
            b = fields(rows[2+9*k+i], "BAND",
                       "k i src dst n prep issue post first last idle join enter leave release polls raw final")
            if ((b["k"], b["i"], b["src"], b["dst"], b["n"]) !=
                    (k, i, 0x10081000+i*65520, (0x32380, 0x423f0)[i%2], 45360 if i == 7 else 65520)):
                raise ValueError("TBCI geometry")
            if (not 0 <= b["prep"] < b["issue"] < b["post"] <= b["last"] < b["idle"]
                    <= b["join"] <= b["enter"] < b["leave"] <= b["release"] <= run["drain"]
                    or not b["post"] < b["first"] < b["idle"] or b["raw"] not in (1, 3, 9, 11)
                    or b["final"] not in (0, 8) or not 2 <= b["polls"] <= b["idle"]-b["post"]):
                raise ValueError("TBCI clocks or status")
            if i and (bands[-1]["join"] > b["prep"] or b["first"] > bands[-1]["enter"]
                      or bands[-1]["release"] > b["idle"]):
                raise ValueError("TBCI overlap order")
            if i >= 2 and bands[-2]["release"] > b["prep"]:
                raise ValueError("TBCI slot reused before release")
            bands.append(b)
        runs.append(dict(**run, bands=bands, pipe=1))
    return dict(physical=physical, terminal=END, hz=46875000, runs=runs)
