"""Validate two ordered projections per band and exclusive PI landing ownership."""


def validate(lines, *, physical=True, reacquire=False, profile=False, order=False, pairs=False, fold=False):
    if isinstance(lines,str):
        lines = lines.splitlines()
    tag, dst, n = ("TBRA",0x6b200,28416) if reacquire else ("TBFO",0x6b140,28672)
    if sum((reacquire,profile,order,pairs,fold))>1:
        raise ValueError("distinct fixtures")
    if fold:
        tag, dst = "TBGF",0x6bf80
    if pairs:
        tag, dst = "TBGI",0x6b240
    if order:
        tag, dst = "TBGO",0x6ba80
    if profile:
        tag, dst = "TBGP",0x6b640
    rows = [s.strip() for s in lines if s.startswith(tag+",")]
    boot = f"{tag},BOOT,build={tag.lower()}28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    end = f"{tag},END,cases=16,runs=4,bad=0,drain=1"
    expected_rows = 216 if fold else 202 if profile else 198 if reacquire or pairs else 230
    if len(rows)!=expected_rows or rows[0]!=boot or rows[-1]!=end:
        raise ValueError(tag+" boot, rows or terminal")
    it = iter(rows[1:-1])

    def row(kind,keys):
        fields = next(it).split(",")
        if fields[:2]!=[tag,kind] or [p.partition("=")[0] for p in fields[2:]]!=keys.split():
            raise ValueError(tag+" schema")
        return {k:int(v.partition("=")[2],0) for k,v in zip(keys.split(),fields[2:])}

    runs = []
    for k in range(4):
        if profile:
            w = row("WINDOW","k boot data after arm restore total raw resets")
        r = row("RUN","k shared selective one ready begin finish drain end x y")
        shared,selective = fold or pairs or profile or reacquire or k in (1,2), reacquire and k in (1,2)
        if pairs or fold:
            r["paired"] = fold or k in (1,2)
        witnesses = (0xbc5d5e5a,0x8b2b82c8) if fold else (0x3f248ccf,0xacb2660a)
        if profile:
            target = 0x000f0405 if k in (1,2) else 0x010f0505
            if ((w["k"],w["boot"],w["data"],w["after"],w["resets"])!=
                    (k,0x03071240,target,0x03071240,0) or w["raw"] not in (0,8)
                    or min(w["arm"],w["restore"])<=0
                    or not w["arm"]+r["end"]+w["restore"]<=w["total"]<46875000):
                raise ValueError("TBGP profile, restore or time")
            r["window"] = w
        position_major = order and not shared
        if order:
            r["position_major"] = position_major
        if ((r["k"],r["shared"],r["selective"],r["x"],r["y"])!=
                (k,shared,selective,*witnesses)
                or not 0<r["one"]<r["ready"]<r["drain"]<r["end"]
                or not (reacquire or position_major) and (r["begin"] or r["finish"])):
            raise ValueError(tag+" policy, preparation or outputs")
        prev = r["ready"]
        calls = []
        if fold:
            early = k in (1,2)
            folds = [row("FOLD","k row n begin end drained") for _ in range(8 if early else 1)]
            drained = folds[0]["drained"]
            if not r["drain"]<drained<=r["end"]:
                raise ValueError("TBGF drain")
            for i,f in enumerate(folds):
                if ((f["k"],f["row"],f["n"],f["drained"])!=(k,64*i,64 if early else 512,drained)
                        or not f["begin"]<f["end"]<=r["end"]
                        or (not early and f["begin"]<drained)):
                    raise ValueError("TBGF activation")
            r.update(folds=folds,drained=drained)
        for j in range(32):
            if (reacquire or position_major) and j==16:
                if not prev<=r["begin"]<r["finish"]:
                    raise ValueError(tag+" intervening writer or drain")
                prev = r["finish"]
            pi = None
            if not shared or j%2==0:
                pi = row("PI","k j offset src dst n prep issue post first last idle join polls raw final")
                i = j%16 if position_major else j//2
                if r.get("paired"):
                    i = i%2*8+i//2
                sector = 93772+i*56 if i<8 else 104674+(i-8)*56
                if pairs or fold:
                    sector -= 448  # Expert 2 precedes expert 3 by eight extents.
                if ((pi["k"],pi["j"],pi["offset"],pi["src"],pi["dst"],pi["n"])!=
                        (k,j,sector*512,0x10081000+i*28672,dst,n)
                        or not prev<=pi["prep"]<pi["issue"]<pi["post"]<=pi["last"]<pi["idle"]<=pi["join"]
                        or not pi["post"]<pi["first"]<pi["idle"]
                        or pi["raw"] not in (1,3,9,11) or pi["final"] not in (0,8)
                        or not 2<=pi["polls"]<=pi["idle"]-pi["post"]):
                    raise ValueError(tag+" PI lease")
                prev = pi["join"]
            u = row("USE","k j enter leave release")
            if (u["k"]!=k or u["j"]!=j or not prev<=u["enter"]<u["leave"]<=u["release"]<=r["drain"]):
                raise ValueError(tag+" consumer ordering")
            calls.append(dict(**u,pi=pi))
            prev = u["release"]
            if fold and early and j%4==3:
                f = folds[j//4]
                if not prev<=f["begin"]<f["end"]<=r["drain"]:
                    raise ValueError("TBGF gate reuse")
                prev = f["end"]
        runs.append(dict(**r,calls=calls))
    return dict(physical=physical,terminal=end,hz=46875000,runs=runs)
