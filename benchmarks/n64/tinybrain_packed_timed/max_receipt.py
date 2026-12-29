"""TBMX. Check the ordered tie and tail cases and every use of the hook."""
END = "TBMX,END,cases=8,runs=8,bad=0,drain=1"
PREFIX = (
    [(70, 0x4083613C)]*2 + [(259, 0x46AD0C85)]*6,
    [(70, 0x4083613C)]*2 + [(259, 0x40ACEDE5)] + [(381, 0x40DAD91A)]*4 + [(777, 0x4709C780)],
)


def fields(line, name, keys):
    cols = line.split(",")
    if cols[:2] != ["TBMX", name] or [s.partition("=")[0] for s in cols[2:]] != keys.split():
        raise ValueError("TBMX record shape")
    return {k: int(v.partition("=")[2], 0) for k, v in zip(keys.split(), cols[2:])}


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBMX,")]
    boot = f"TBMX,BOOT,build=tbmx28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    if len(rows) != 138 or rows[0] != boot or rows[-1] != END:
        raise ValueError("TBMX boot, rows or handback")
    runs = []
    it = iter(rows[1:-1])
    for k in range(8):
        run = fields(next(it), "RUN", "k deferred drain end")
        early = k%4 in (1, 2)
        if ((run["k"], run["deferred"]) != (k, int(early))
                or not 0 < run["drain"] < run["end"] < 2**31):
            raise ValueError("TBMX order or drain")
        bands = []
        for i in range(8):
            b = fields(next(it), "BAND",
                       "k i src dst n prep issue post first last idle join enter leave release polls raw final")
            s = fields(next(it), "SCAN", "k i lo hi best word")
            if ((b["k"], b["i"], b["src"], b["dst"], b["n"]) !=
                    (k, i, 0x10081000+(k//4*8+i)*65536, (0x339c0, 0x43a30)[i%2], 45360 if i == 7 else 65520)):
                raise ValueError("TBMX extent, payload or lease")
            if (s["k"], s["i"], s["best"], s["word"]) != (k, i, *PREFIX[k//4][i]):
                raise ValueError("TBMX prefix winner or value")
            if (not 0 <= b["prep"] < b["issue"] < b["post"] <= b["last"] < b["idle"]
                    <= b["join"] <= b["enter"] < b["leave"] <= b["release"] <= s["lo"]
                    < s["hi"] <= run["drain"]
                    or not b["post"] < b["first"] < b["idle"]
                    or b["raw"] not in (1, 3, 9, 11) or b["final"] not in (0, 8)
                    or not 2 <= b["polls"] <= b["idle"]-b["post"]):
                raise ValueError("TBMX clocks or PI status")
            if i:
                p = bands[-1]
                if not (p["join"] <= b["prep"] and b["first"] <= p["enter"]
                        and p["release"] <= b["idle"]):
                    raise ValueError("TBMX PI pipeline order")
                if i >= 2 and bands[-2]["release"] > b["prep"]:
                    raise ValueError("TBMX slot reuse")
                prior = p["scan"]
                if early:
                    if not b["enter"] <= prior["lo"] < prior["hi"] <= b["leave"]:
                        raise ValueError("TBMX prior scan outside project")
                elif prior["hi"] > b["idle"]:
                    raise ValueError("TBMX serial scan past join")
            bands.append(dict(**b, scan=s))
        runs.append(dict(**run, bands=bands, pipe=1))
    return dict(physical=physical, terminal=END, hz=46875000, runs=runs)
