"""Validate dependent PI leases, measured projection boundaries and native folds."""


def validate(lines, *, physical=True, lease=False):
    if isinstance(lines,str):
        lines = lines.splitlines()
    tag,dst = ("TBGC",0x6a6c0) if lease else ("TBGL",0x6a700)
    rows = [s.strip() for s in lines if s.startswith(tag+",")]
    boot = f"{tag},BOOT,build={tag.lower()}28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    end = f"{tag},END,cases=16,runs=4,bad=0,drain=1"
    if len(rows)!=134 or rows[0]!=boot or rows[-1]!=end:
        raise ValueError(tag+" boot, length or terminal")
    it = iter(rows[1:-1])

    def row(kind,keys):
        fields = next(it).split(",")
        if fields[:2]!=[tag,kind] or [p.partition("=")[0] for p in fields[2:]]!=keys.split():
            raise ValueError(tag+" schema")
        return {k:int(v.partition("=")[2],0) for k,v in zip(keys.split(),fields[2:])}

    runs = []
    for k in range(4):
        r = row("RUN","k early selective one ready drain end x y")
        early = lease or k in (1,2)
        if ((r["k"],r["early"],r["selective"],r["x"],r["y"])!=
                (k,early,lease and k in (1,2),0xbc5d5e5a,0x8b2b82c8)
                or not 0<r["one"]<r["ready"]<r["drain"]<r["end"]):
            raise ValueError(tag+" policy, preparation or outputs")
        bands = []
        for j in range(16):
            p = row("PI","k j offset src dst n lookup prep issue post first resume last idle join polls raw final")
            u = row("USE","k j a b c d release begin end")
            sector = (104226 if j%2 else 93324)+56*(j//2)
            i = 8*(j%2)+j//2
            if ((p["k"],p["j"],p["offset"],p["src"],p["dst"],p["n"])!=
                    (k,j,sector*512,0x10081000+i*28672,dst+(j%2 if early else 0)*28800,28416)
                    or not r["ready"]<=p["lookup"]<p["prep"]<p["issue"]<p["post"]<p["first"]<=p["resume"]<p["idle"]<=p["join"]
                    or not p["post"]<=p["last"]<p["idle"]
                    or p["raw"] not in (1,3,9,11) or p["final"] not in (0,8)
                    or not 2<=p["polls"]<=p["idle"]-p["post"]):
                raise ValueError(tag+" PI data or clocks")
            if ((u["k"],u["j"])!=(k,j) or
                    not p["join"]<=u["a"]<u["b"]<=u["c"]<u["d"]<=u["release"]<=r["drain"]):
                raise ValueError(tag+" projection order")
            if j%2:
                if not u["release"]<=u["begin"]<u["end"]<=r["drain"]:
                    raise ValueError(tag+" fold")
            elif u["begin"] or u["end"]:
                raise ValueError(tag+" premature activation")
            if j:
                prev = bands[-1]
                done = prev["end"] or prev["release"]
                if early:
                    if not prev["pi"]["join"]<=p["lookup"]<p["first"]<=prev["a"]<done<=p["resume"]:
                        raise ValueError(tag+" one-ahead custody")
                elif done>p["lookup"]:
                    raise ValueError(tag+" overwritten live landing")
            bands.append(dict(**u,pi=p))
        runs.append(dict(**r,bands=bands))
    return dict(physical=physical,terminal=end,hz=46875000,runs=runs)
