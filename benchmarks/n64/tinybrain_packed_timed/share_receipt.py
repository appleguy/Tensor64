"""Read-only staged list comparisons. NO_CART is solely an emulator control."""


def validate(lines, *, physical=True, consumer=False):
    tag = "TBLU" if consumer else "TBLQ"
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith(tag+",")]
    if not physical and rows == [tag+",NO_CART,issued=0"]:
        return dict(physical=False, terminal=rows[0], issued=0)
    end = tag+",END,runs=4,sectors=56,bytes=28416,rows=64,bad=0,drain=1,release=1"
    if not physical or len(rows) != 14 or rows[-1] != end:
        raise ValueError(tag+" incomplete or failed")
    it = iter(rows)

    def record(kind, keys):
        fields = next(it).split(",")
        if fields[:2] != [tag, kind] or [f.partition("=")[0] for f in fields[2:]] != keys.split():
            raise ValueError(tag+" malformed "+kind)
        values = {}
        for f in fields[2:]:
            k, _, v = f.partition("=")
            if k == "build":
                if v != tag.lower()+"28":
                    raise ValueError(tag+" wrong build")
                values[k] = v
            else:
                values[k] = int(v, 0)
                if not 0 <= values[k] < 2**32:
                    raise ValueError(tag+" unsigned field")
        return values

    m = record("MEDIA", "build lba a b c1 init after flags setup finish aux")
    if ((m["lba"], m["a"], m["b"], m["aux"], m["after"]) !=
            (16135936, 0x12000200, 0x12010200, 1, m["c1"]) or m["flags"] & 7 != 7):
        raise ValueError(tag+" extent, SD status, config or AUX")
    previous = m["setup"]
    runs = []
    for i in range(4):
        r = record("RUN", "i start cache arm publish posted enter issue post last idle join boot")
        u = record("USE", "i observe first head before project drain end stop settled checked")
        b = record("BUS", "i raw final polls first head reads on end off tuple")
        if (r["i"], u["i"], b["i"]) != (i, i, i):
            raise ValueError(tag+" run order")
        middle = i in (1, 2)
        serial, early = not consumer and not middle, consumer and middle
        if (b["tuple"] != 0xf0028 or [b[k] >> 16 for k in ("on", "end", "off")] !=
                [0x5b06, 0x5b06, 0x5b00] or b["polls"] < 2 or
                not b["raw"] & 1 or b["raw"] & 4 or b["final"] & 7):
            raise ValueError(tag+" mode or PI status")
        if (b["head"] != 0x80010001 or b["first"] & 0xf03f003f not in (0x80000001, 0x80010001)
                or not b["reads"] or (b["reads"] == 1) != (u["first"] == u["head"])
                or (b["reads"] == 1) != (b["first"] == b["head"])):
            raise ValueError(tag+" list status or HEAD")
        h = [u["observe"], u["first"], u["head"]]
        p = [r[k] for k in ("enter", "issue", "post", "last", "idle", "join", "boot")]
        c = [u["before"], u["project"], u["drain"]]
        times = [previous, r["start"], r["cache"], r["arm"], r["publish"], r["posted"]]
        times += h+p+c if serial else p+c+h if early else p+h+c
        times += [u["end"], u["stop"], u["settled"], u["checked"]]
        if (times != sorted(times) or previous >= r["start"] or r["idle"] <= r["issue"] or
                u["project"] <= u["before"] or u["settled"]-u["stop"] < 234375):
            raise ValueError(tag+" impossible clock or settle")
        previous = u["checked"]
        runs.append(dict(serial=serial, early=early, run=r, use=u, bus=b))
    if previous >= m["finish"]:
        raise ValueError(tag+" missing release interval")
    return dict(physical=True, terminal=end, hz=46875000, media=m, runs=runs)
