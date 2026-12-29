"""Strict 29-transfer expert with a shared input on the final gate."""
BOOT = 0x03071240
PROFILES = (0x010f0505, 0x000f0405)


def geometry(i, half):
    if i == 28:
        return 8*28672, 28416
    if i < 16:
        return (i+(i >= 8))*28672, 28416
    return 17*28672+(i-16)*(27136 if half else 18944), 26880 if half else 18944


def validate(lines, *, physical=True, half=False, selective=False):
    if isinstance(lines, str):
        lines = lines.splitlines()
    tag = "TBES" if half else "TBEX"
    witness = 0x987FD6C3 if half else 0xAB78987B
    base = 0x3AA00 if half else 0x3A100
    if selective:
        tag = "TBSI" if half else "TBXI"
        witness = 0x7C80E293 if half else 0xD6F0F4E5
        base = 0x3AA80 if half else 0x3A1C0
    boot = f"{tag},BOOT,build={tag.lower()}28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    end = tag+",END,cases=29,runs=8,bad=0,drain=1"
    rows = [s.strip() for s in lines if s.startswith(tag+",")]
    if len(rows) != 258 or rows[0] != boot or rows[-1] != end:
        raise ValueError(tag+" rows, boot or handback")
    it = iter(rows[1:-1])

    def record(kind, names):
        fields = next(it).split(",")
        if fields[:2] != [tag, kind] or [p.partition("=")[0] for p in fields[2:]] != names.split():
            raise ValueError(tag+" unexpected row")
        return {k:int(v.partition("=")[2], 0) for k,v in zip(names.split(),fields[2:])}

    runs = []
    for k in range(8):
        w = record("WINDOW","k boot data after arm restore total raw resets")
        a = record("CPU","k begin ready act done down witness")
        choice = "selective" if selective else "pipe"
        r = record("RUN",f"k {choice} drain end")
        change = k in (1,2,5,6)
        pipe = selective or change
        if ((w["k"],w["boot"],w["data"],w["after"]) != (k,BOOT,PROFILES[2<=k<=5],BOOT)
                or w["raw"] not in (0,8) or w["resets"] or r["k"] != k or r[choice] != int(change)
                or min(w["arm"],w["restore"]) <= 0
                or not 0 < r["drain"] < r["end"] < w["total"] < 2**31
                or w["arm"]+r["end"]+w["restore"] > w["total"]):
            raise ValueError(tag+" profile, reset or wall")
        if (a["k"] != k or a["witness"] != witness
                or not 0 <= a["begin"] < a["ready"] < a["act"] < a["done"] < a["down"]):
            raise ValueError(tag+" activation timings or result")
        bands = []
        for i in range(29):
            b = record("BAND","k i src dst n prep issue post first last idle join enter leave release polls raw final")
            offset,size = geometry(i,half)
            if (b["k"],b["i"],b["src"],b["dst"],b["n"]) != (k,i,0x10081000+offset,base+i%2*28544,size):
                raise ValueError(tag+" payload or lease")
            if (not 0 <= b["prep"] < b["issue"] < b["post"] <= b["last"] < b["idle"]
                    <= b["join"] <= b["enter"] < b["leave"] <= b["release"] <= r["drain"]
                    or not b["post"] < b["first"] < b["idle"]
                    or b["raw"] not in (1,3,9,11) or b["final"] not in (0,8)
                    or not 2 <= b["polls"] <= b["idle"]-b["post"]):
                raise ValueError(tag+" PI or consumer status")
            if i:
                prev = bands[-1]
                if ((pipe and not (prev["join"] <= b["prep"] and b["first"] <= prev["enter"]
                                    and prev["release"] <= b["idle"]))
                        or (not pipe and prev["release"] > b["prep"])
                        or (i>=2 and bands[-2]["release"] > b["prep"])):
                    raise ValueError(tag+" ping-pong ownership")
            bands.append(b)
        if (bands[15]["release"] > a["act"] or
                (pipe and (bands[0]["first"] > a["begin"] or a["ready"] > bands[0]["idle"]
                           or a["down"] > bands[16]["idle"])) or
                (not pipe and (a["ready"] > bands[0]["prep"] or a["down"] > bands[16]["prep"]))):
            raise ValueError(tag+" transition dependencies")
        r["pipe"] = int(pipe)
        runs.append(dict(**r, cpu=a, window=w, bands=bands))
    return dict(physical=physical, terminal=end, hz=46875000, runs=runs)
