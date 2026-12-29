"""Boot ROM selected expert. The first drain ends gate ownership."""
def validate(lines, *, physical=True, trim=False, selective=False):
    if isinstance(lines,str):
        lines = lines.splitlines()
    if trim and selective:
        raise ValueError("select one fixture")
    tag, count, dst = (("TBSC",8,0x71300) if selective else
                       ("TBST",8,0x713c0) if trim else ("TBSE",4,0x6d100))
    rows = [line.strip() for line in lines if line.startswith(tag+",")]
    boot = f"{tag},BOOT,build={tag.lower()}28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    end = f"{tag},END,cases=28,runs={count},bad=0,drain=1"
    if len(rows)!=2+(30+selective)*count or rows[0]!=boot or rows[-1]!=end:
        raise ValueError("TBSE boot, rows or terminal")
    it = iter(rows[1:-1])

    def row(kind,names):
        values = next(it).split(",")
        if values[:2]!=[tag,kind] or [p.partition("=")[0] for p in values[2:]]!=names.split():
            raise ValueError("TBSE schema")
        return {k:int(v.partition("=")[2],0) for k,v in zip(names.split(),values[2:])}

    runs = []
    for k in range(count):
        variant = k in (1,3,4,6)
        if selective and row("CACHE","k selective") != {"k":k,"selective":int(variant)}:
            raise ValueError("TBSC maintenance order")
        a = row("ACT","k rsp gate_drain gate_end act activated down mid ax diff peak")
        r = row("RUN","k compact ready drain end best witness")
        rsp = 2<=k<=5 if count==8 else k in (1,2)
        compact = selective or (trim and variant)
        expected = ((6,0x12a1da92,768,0x39194000,0x543545f0) if rsp else
                    (0,0xbc5d5e5a,0,0,0xbac73ea1))
        if ((a["k"],a["rsp"],r["k"],r["compact"],r["best"])!=(k,rsp,k,compact,0) or
                (a["mid"],a["ax"],a["diff"],a["peak"],r["witness"])!=expected):
            raise ValueError("TBSE order, image or numerical results")
        if not (0<r["ready"]<a["gate_drain"]<a["gate_end"]<=a["act"]<a["activated"]
                <a["down"]<r["drain"]<r["end"]):
            raise ValueError("TBSE activation order")
        previous = r["ready"]
        src = 0x10081000
        bands = []
        for i in range(28):
            b = row("BAND","k i offset src dst n prep issue post first last idle join enter leave release polls raw final")
            sector = 58136+i*56 if i<8 else 69038+(i-8)*56 if i<16 else 42872+(i-16)*53
            pitch = 28672 if i<16 else 27136
            n = pitch-256*compact
            if (b["k"],b["i"],b["offset"],b["src"],b["dst"],b["n"])!=(k,i,sector*512,src,dst,n):
                raise ValueError("TBSE extent")
            if i==16:
                previous = a["down"]
            limit = a["gate_drain"] if i<16 else r["drain"]
            if (not previous <= b["prep"] < b["issue"] < b["post"] <= b["last"] < b["idle"]
                    <= b["join"] <= b["enter"] < b["leave"] <= b["release"] <= limit
                    or not b["post"] < b["first"] < b["idle"]
                    or b["raw"] not in (1,3,9,11) or b["final"] not in (0,8)
                    or not 2 <= b["polls"] <= b["idle"]-b["post"]):
                raise ValueError("TBSE PI or consumer lifetime")
            previous = b["release"]
            src += pitch
            bands.append(b)
        if selective:
            r["selective"] = int(variant)
        runs.append(dict(**r, bands=bands, activation=a, pipe=0))
    return dict(physical=physical, terminal=end, hz=46875000, runs=runs)
