"""Matched warmed Q4 → CPU / packed SwiGLU → first down → drain."""
OUTPUTS = (
    ((0xbc5d5e5a,0x353f79d7), (0x12a1da92,0x84390d6a)),
    ((0xbc5d5e5a,0x33f59567), (0x12a1da92,0x77f231ac)),
    ((0xc19cd95c,0x4196da19),)*2,
    ((0xc19cd95c,0xedab3d22),)*2,
)
STAGES = "pack load stage launch wait ret fold"


def validate(lines, *, physical=True):
    if isinstance(lines,str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBSW,")]
    boot = f"TBSW,BOOT,build=tbsw28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    end = "TBSW,END,cases=4,runs=4,bad=0,drain=1"
    if len(rows)!=34 or rows[0]!=boot or rows[-1]!=end:
        raise ValueError("TBSW boot, rows or terminal")
    it = iter(rows[1:-1])

    def row(kind,names):
        values = next(it).split(",")
        if values[:2]!=["TBSW",kind] or [p.partition("=")[0] for p in values[2:]]!=names.split():
            raise ValueError("TBSW schema")
        return {k:int(v.partition("=")[2],0) for k,v in zip(names.split(),values[2:])}

    runs = []
    for i in range(4):
        for j in range(4):
            r = row("CASE","i j rsp mid after probe act ready project end ax dx adiff ddiff amax dmax")
            t = row("SP","i j "+STAGES)
            rsp = j in (1,2)
            active = rsp and i<2
            if ((r["i"],r["j"],t.pop("i"),t.pop("j"),r["rsp"],r["mid"],r["after"])
                    != (i,j,i,j,rsp,6 if active else 1,1+i%2)
                    or (r["ax"],r["dx"])!=OUTPUTS[i][rsp]):
                raise ValueError("TBSW image, order or output")
            delta = (511,64,0x3904a000,0x38ea8000 if i else 0x38af0000) if active else (0,0,0,0)
            if (r["adiff"],r["ddiff"],r["amax"],r["dmax"])!=delta:
                raise ValueError("TBSW numerical disagreement")
            if (not 0<=r["probe"]<r["act"]<r["ready"]<r["project"]<r["end"]
                    or (r["probe"]>0)!=rsp
                    or (active and (min(t.values())<=0 or sum(t.values())>r["probe"]))
                    or (not active and any(t.values()))):
                raise ValueError("TBSW timing")
            runs.append(dict(**r, stages=t))
    return dict(physical=physical, terminal=end, hz=46875000, runs=runs)
