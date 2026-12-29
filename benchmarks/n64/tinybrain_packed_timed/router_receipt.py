"""Standalone compute-only router switch receipt."""


def validate(lines, *, physical=True):
    if isinstance(lines,str):
        lines=lines.splitlines()
    rows=[s.strip() for s in lines if s.startswith("TBLR,")]
    boot=f"TBLR,BOOT,build=tblr28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    end="TBLR,END,cases=24,runs=4,bad=0,drain=1"
    if len(rows)!=11 or rows[0]!=boot or rows[-1]!=end:
        raise ValueError("TBLR boot, rows or terminal")
    it=iter(rows[1:-1])

    def row(kind,keys):
        fields=next(it).split(",")
        if fields[:2]!=["TBLR",kind] or [p.partition("=")[0] for p in fields[2:]]!=keys.split():
            raise ValueError("TBLR schema")
        return {k:int(v.partition("=")[2],0) for k,v in zip(keys.split(),fields[2:])}

    pack=row("PACK","count source packed")
    if not 0<pack["count"]<2**31 or (pack["source"],pack["packed"])!=(73728,36912):
        raise ValueError("TBLR pack")
    runs=[]
    for k in range(4):
        r=row("RUN","k rsp route project end s y top")
        sp=row("SP","k prep load stage launch wait ret finish")
        if ((r["k"],sp.pop("k"),r["rsp"],r["s"],r["y"],r["top"])!=
                (k,k,k in (1,2),0x96555e00,0x561f1b9c,0x0e10000d)
                or not 0<r["route"]<r["project"]<r["end"]<2**31):
            raise ValueError("TBLR outputs or clocks")
        if (sum(sp.values())>r["route"] or
                (min(sp.values())<=0 if r["rsp"] else any(sp.values()))):
            raise ValueError("TBLR router phases")
        runs.append(dict(**r,sp=sp))
    return dict(physical=physical,terminal=end,hz=46875000,pack=pack,runs=runs)
