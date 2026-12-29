"""Independent TBCT checker for both Ares and USB capture."""
END = "TBCT,END,cases=8,runs=8,bad=0,drain=1"
BOOT, CONTROL = 0x03071240, 0x010f0505


def record(row, kind, schema):
    values = row.split(",")
    if (values[:2] != ["TBCT", kind] or
            [p.partition("=")[0] for p in values[2:]] != schema.split()):
        raise ValueError("TBCT record or fields")
    return {k: int(v.partition("=")[2], 0) for k, v in zip(schema.split(), values[2:])}


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBCT,")]
    boot = f"TBCT,BOOT,build=tbct28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    if len(rows) != 82 or rows[0] != boot or rows[-1] != END:
        raise ValueError("TBCT boot, rows or handback")
    runs = []
    for k in range(8):
        row = 1+10*k
        window = record(rows[row], "WINDOW", "k boot data after arm restore total raw resets")
        run = record(rows[row+1], "RUN", "k pipe drain end")
        mode = CONTROL if 2 <= k <= 5 else BOOT
        early = k in (1, 2, 5, 6)
        if ((window["k"], window["boot"], window["data"], window["after"]) != (k, BOOT, mode, BOOT)
                or window["raw"] not in (0, 8) or window["resets"]
                or run["k"] != k or run["pipe"] != int(early)
                or min(window["arm"], window["restore"]) <= 0
                or not 0 < run["drain"] < run["end"] < window["total"] < 2**31
                or window["arm"]+run["end"]+window["restore"] > window["total"]):
            raise ValueError("TBCT mode, restoration, reset or clock")
        bands = []
        for i in range(8):
            b = record(rows[row+2+i], "BAND",
                       "k i src dst n prep issue post first last idle join enter leave release polls raw final")
            if ((b["k"], b["i"], b["src"], b["dst"], b["n"]) !=
                    (k, i, 0x10081000+i*65520, (0x330c0, 0x43130)[i%2], 45360 if i == 7 else 65520)):
                raise ValueError("TBCT packet geometry")
            if (not 0 <= b["prep"] < b["issue"] < b["post"] <= b["last"] < b["idle"]
                    <= b["join"] <= b["enter"] < b["leave"] <= b["release"] <= run["drain"]
                    or not b["post"] < b["first"] < b["idle"]
                    or b["raw"] not in (1, 3, 9, 11) or b["final"] not in (0, 8)
                    or not 2 <= b["polls"] <= b["idle"]-b["post"]):
                raise ValueError("TBCT status or event order")
            if i:
                prev = bands[-1]
                if early:
                    if not (prev["join"] <= b["prep"] and b["first"] <= prev["enter"]
                            and prev["release"] <= b["idle"]):
                        raise ValueError("TBCT pipeline order")
                elif prev["release"] > b["prep"]:
                    raise ValueError("TBCT serial order")
                if i >= 2 and bands[-2]["release"] > b["prep"]:
                    raise ValueError("TBCT unreturned slot")
            bands.append(b)
        runs.append(dict(**run, bands=bands, window=window))
    return dict(physical=physical, terminal=END, hz=46875000, runs=runs)
