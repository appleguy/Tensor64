"""Distinct mapped gate/up receipt. Ares can only exercise the absent-cart branch."""
END = "TBLV,END,runs=4,sectors=112,bytes=56832,rows=128,bad=0,drain=1,release=1"


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBLV,")]
    if not physical and rows == ["TBLV,NO_CART,issued=0"]:
        return dict(physical=False, terminal=rows[0], issued=0)
    if not physical or len(rows) != 22 or rows[-1] != END:
        raise ValueError("TBLV incomplete or failed")
    it = iter(rows)

    def record(kind, keys):
        fields = next(it).split(",")
        if fields[:2] != ["TBLV", kind] or [p.partition("=")[0] for p in fields[2:]] != keys.split():
            raise ValueError("TBLV malformed "+kind)
        values = {}
        for f in fields[2:]:
            k, _, v = f.partition("=")
            if k == "build":
                if v != "tblv28":
                    raise ValueError("TBLV build")
                values[k] = v
            else:
                values[k] = int(v, 0)
                if not 0 <= values[k] < 2**32:
                    raise ValueError("TBLV unsigned field")
        return values

    m = record("MEDIA", "build lba up a b c1 init after flags setup finish aux")
    if ((m["lba"], m["up"], m["a"], m["b"], m["aux"], m["after"]) !=
            (16135936, 16136192, 0x12000200, 0x12010200, 1, m["c1"]) or m["flags"] & 7 != 7):
        raise ValueError("TBLV extent, SD status, config or AUX")
    previous = m["setup"]
    runs = []
    for i in range(4):
        r = record("RUN", "i start cache arm drain stop settled checked on end off")
        if r["i"] != i or [r[k] >> 16 for k in ("on","end","off")] != [0x5b06,0x5b06,0x5b00]:
            raise ValueError("TBLV arm or mode")
        bands = []
        for n in (1, 2):
            s = record("SD", "i n publish posted observe first head raw final reads")
            p = record("PI", "i n enter issue post last idle join boot before project raw final polls tuple")
            if (s["i"], s["n"], p["i"], p["n"]) != (i,n,i,n):
                raise ValueError("TBLV order")
            done = 0x80000000 | (n << 16) | n
            if (s["final"] != done or s["raw"] & 0xf03f003f not in (done, done-65536)
                    or not s["reads"] or (s["reads"] == 1) != (s["first"] == s["head"])
                    or (s["reads"] == 1) != (s["raw"] == done)):
                raise ValueError("TBLV HEAD, TAIL or BUSY")
            if (p["tuple"] != 0xf0028 or p["polls"] < 2 or not p["raw"] & 1 or
                    p["raw"] & 4 or p["final"] & 7 or p["post"] >= p["idle"] or
                    p["project"] <= p["before"]):
                raise ValueError("TBLV timing or PI status")
            bands.append(dict(sd=s, pi=p))
        g, u = bands
        edges = [previous, r["start"], r["cache"], r["arm"]]
        for band in bands:
            edges.extend(band["sd"][k] for k in ("publish","posted"))
            if band is g:
                edges.extend(g["sd"][k] for k in ("observe","first","head"))
        h = [u["sd"][k] for k in ("observe","first","head")]
        def use(b):
            return [b["pi"][k] for k in ("enter","issue","post","last","idle","join","boot","before","project")]
        early = i in (1, 2)
        edges += use(g)+h if early else h+use(g)
        edges += use(u)+[r[k] for k in ("drain","stop","settled","checked")]
        if edges != sorted(edges) or r["settled"]-r["stop"] < 234375:
            raise ValueError("TBLV chronology or settle")
        runs.append(dict(early=early, gate=g, up=u, run=r))
        previous = r["checked"]
    if m["finish"] <= previous:
        raise ValueError("TBLV release interval")
    return dict(physical=True, terminal=END, hz=46875000, media=m, runs=runs)
