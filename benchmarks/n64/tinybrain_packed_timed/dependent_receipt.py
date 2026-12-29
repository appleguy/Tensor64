"""TBPD. Count from before first cache operation through explicit SP drain."""
END = "TBPD,END,cases=4,runs=4,bad=0,drain=1"
BAND = "k i src dst n prep issue post first last idle join enter leave release polls raw final"


def parse(line, kind, fields):
    values = line.split(",")
    if (values[:2] != ["TBPD", kind] or
            [s.partition("=")[0] for s in values[2:]] != fields.split()):
        raise ValueError("TBPD row type or keys")
    return {k: int(s.partition("=")[2], 0) for k, s in zip(fields.split(), values[2:])}


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    lines = [s.strip() for s in lines if s.startswith("TBPD,")]
    boot = f"TBPD,BOOT,build=tbpd28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    if len(lines) != 22 or lines[0] != boot or lines[-1] != END:
        raise ValueError("TBPD boot, count or terminal")
    runs = []
    for k in range(4):
        run = parse(lines[1+5*k], "RUN", "k pipe drain end")
        pipe = k in (1, 2)
        if (run["k"] != k or run["pipe"] != int(pipe) or
                not 0 < run["drain"] < run["end"] < 2**31):
            raise ValueError("TBPD run or drain")
        bands = []
        for i in range(4):
            b = parse(lines[2+5*k+i], "BAND", BAND)
            if ((b["k"], b["i"], b["src"], b["dst"], b["n"]) !=
                    (k, i, 0x10081000+i*65520, (0x31300, 0x41370)[i % 2], 45360 if i == 3 else 65520)):
                raise ValueError("TBPD packet or lease")
            if (not 0 <= b["prep"] < b["issue"] < b["post"] <= b["last"] < b["idle"]
                    <= b["join"] <= b["enter"] < b["leave"] <= b["release"] <= run["drain"]
                    or not b["post"] < b["first"] < b["idle"]
                    or b["raw"] not in (1, 3, 9, 11) or b["final"] not in (0, 8)
                    or not 2 <= b["polls"] <= b["idle"]-b["post"]):
                raise ValueError("TBPD event order or PI state")
            if i:
                prev = bands[-1]
                if pipe:
                    if not (prev["join"] <= b["prep"] and b["first"] <= prev["enter"]
                            and prev["release"] <= b["idle"]):
                        raise ValueError("TBPD lookahead order")
                elif prev["release"] > b["prep"]:
                    raise ValueError("TBPD serial order")
                if i >= 2 and bands[-2]["release"] > b["prep"]:
                    raise ValueError("TBPD landing reuse")
            bands.append(b)
        runs.append(dict(**run, bands=bands))
    return dict(terminal=END, physical=physical, hz=46875000, runs=runs)
