"""Standalone V8 live binder and four-expert gate/up compute receipt."""


def validate(lines, *, physical=True, direct=False, weights=False):
    if isinstance(lines,str):
        lines = lines.splitlines()
    direct = direct or weights
    tag = "TBLW" if weights else "TBLD" if direct else "TBLB"
    witness = 0x53b1a473 if weights else 0x1ceae700 if direct else 0x182f333c
    field = "direct" if direct else "paired"
    rows = [s.strip() for s in lines if s.startswith(tag+",")]
    boot = f"{tag},BOOT,build={tag.lower()}28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    end = f"{tag},END,cases=64,runs=4,bad=0,drain=1"
    if len(rows)!=278 or rows[0]!=boot or rows[-1]!=end:
        raise ValueError("TBLB boot, rows or terminal")
    it = iter(rows[1:-1])

    def row(kind,keys):
        fields = next(it).split(",")
        if fields[:2]!=[tag,kind] or [p.partition("=")[0] for p in fields[2:]]!=keys.split():
            raise ValueError("TBLB schema")
        return {k:int(v.partition("=")[2],0) for k,v in zip(keys.split(),fields[2:])}

    runs = []
    for k in range(4):
        r = row("RUN",f"k {field} prepare bind end checks x")
        if ((r["k"],r[field],r["checks"],r["x"])!=(k,k in (1,2),128,witness)
                or not 0<r["prepare"]<r["bind"]<r["end"]):
            raise ValueError("TBLB route or output")
        prev = r["bind"]
        ops,drains = [],[]
        for j in range(64):
            o = row("OP","k j expert rank band copy ready enter leave release")
            rank = (0,3,2,1)[j//16]
            band = j%16 if not r.get("paired") else j%2*8+(j%16)//2
            if ((o["k"],o["j"],o["expert"],o["rank"],o["band"])!=
                    (k,j,(2,14,9,7)[rank],rank,band)
                    or not prev<=o["copy"]<o["ready"]<=o["enter"]<o["leave"]<=o["release"]<=r["end"]):
                raise ValueError("TBLB band, rank or timing")
            prev = o["release"]
            ops.append(o)
            if j%16==15:
                d = row("DRAIN","k batch begin halt down")
                if ((d["k"],d["batch"])!=(k,j//16) or
                        not prev<=d["begin"]<d["halt"]<=d["down"]<=r["end"]):
                    raise ValueError("TBLB downstream boundary")
                prev = d["down"]
                drains.append(d)
        runs.append(dict(**r,ops=ops,drains=drains))
    return dict(physical=physical,terminal=end,hz=46875000,runs=runs)
