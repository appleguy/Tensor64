"""One mapped SD band, one PWD0 DMA, one checked Q4 projection."""
END = "TBLP,END,sectors=56,bytes=28416,rows=64,bad=0,drain=1,release=1"
ABSENT = "TBLP,NO_CART,issued=0"


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBLP,")]
    if not physical and rows == [ABSENT]:
        return dict(physical=False, terminal=ABSENT, issued=0)
    if not physical or len(rows) != 6 or rows[-1] != END:
        raise ValueError("TBLP incomplete physical receipt or failed terminal")

    def record(i, kind, keys):
        fields = rows[i].split(",")
        if fields[:2] != ["TBLP", kind] or [f.partition("=")[0] for f in fields[2:]] != keys.split():
            raise ValueError("TBLP malformed "+kind)
        values = {}
        for f in fields[2:]:
            k, _, v = f.partition("=")
            if k == "build":
                if v != "tblp28":
                    raise ValueError("TBLP build")
                values[k] = v
            else:
                values[k] = int(v, 0)
                if not 0 <= values[k] < 2**32:
                    raise ValueError("TBLP unsigned field")
        return values

    m = record(0, "MEDIA", "build lba cart c1 init after aux")
    mode = record(1, "MODE", "before on end off tuned restored")
    sd = record(2, "SD", "setup init config select ready cache")
    p = record(3, "PI", "issue post first last idle join polls raw final")
    u = record(4, "USE", "restore release check project drain verify bad")
    if (m["lba"], m["cart"], m["aux"], m["after"]) != (16135936, 0x12000200, 1, m["c1"]):
        raise ValueError("TBLP extent, config or AUX")
    if ([mode[k] >> 16 for k in ("before", "on", "end", "off")] != [0x5b00, 0x5b06, 0x5b06, 0x5b00]
            or mode["tuned"] != 0x000f0028 or mode["restored"] != 0x03071240):
        raise ValueError("TBLP mode or PI restore")
    stamps = [0, *sd.values(), p["issue"], p["post"], p["first"], p["idle"], p["join"],
              u["restore"], u["release"], u["check"], u["project"], u["drain"], u["verify"]]
    if (any(a >= b for a, b in zip(stamps, stamps[1:])) or
            not p["post"] <= p["last"] < p["idle"] or p["polls"] < 2 or
            not p["raw"] & 1 or p["raw"] & 4 or p["final"] & 7 or u["bad"]):
        raise ValueError("TBLP clock, PI status or verification")
    return dict(physical=True, terminal=END, hz=46875000, media=m, mode=mode, sd=sd, pi=p, use=u)
