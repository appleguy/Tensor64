"""Synchronous V8 boot ROM controls, each using a single exclusive landing."""


def validate(lines, *, physical=True, head=False, value=False, down=False):
    if isinstance(lines, str):
        lines = lines.splitlines()
    if sum((head,value,down))>1:
        raise ValueError("select one reader")
    if down:
        tag, count, stride, dst, best, witness = "TBSD", 12, 27136, 0x65080, 0, 0xC3DC3ED7
    elif value:
        tag, count, stride, dst, best, witness = "TBSV", 4, 52224, 0x63840, 0, 0xE8C44074
    elif head:
        tag, count, stride, dst, best, witness = "TBSH", 8, 65536, 0x65200, 792, 0xF5CACBEC
    else:
        tag, count, stride, dst, best, witness = "TBSG", 16, 28672, 0x65AC0, 0, 0x3F248CCF
    boot = f"{tag},BOOT,build={tag.lower()}28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    end = f"{tag},END,cases={count},runs=4,bad=0,drain=1"
    rows = [s.strip() for s in lines if s.startswith(tag+",")]
    if len(rows) != 2+4*(1+count) or rows[0] != boot or rows[-1] != end:
        raise ValueError(tag+" rows, boot or handback")
    it = iter(rows[1:-1])

    def record(kind, keys):
        fields = next(it).split(",")
        if fields[:2] != [tag, kind] or [p.partition("=")[0] for p in fields[2:]] != keys.split():
            raise ValueError(tag+" unexpected row")
        return {k:int(v.partition("=")[2], 0) for k,v in zip(keys.split(),fields[2:])}

    runs = []
    for k in range(4):
        r = record("RUN", "k compact ready drain end best witness")
        compact = not value and k in (1,2)
        if ((r["k"],r["compact"],r["best"],r["witness"]) != (k,compact,best,witness)
                or not 0 < r["ready"] < r["drain"] < r["end"]):
            raise ValueError(tag+" policy, output or drain")
        previous = r["ready"]
        bands = []
        for i in range(count):
            b = record("BAND","k i offset src dst n prep issue post first last idle join enter leave release polls raw final")
            sector = 39905+i*128 if head else (93772+i*56 if i<8 else 104674+(i-8)*56)
            valid = (45360 if i==7 else 65520) if head else 28416
            if value:
                sector, valid = 42464+i*102, 52224
            if down:
                sector, valid = 42872+i*53, 26880
            size = valid if compact else (valid+511)//512*512
            if ((b["k"],b["i"],b["offset"],b["src"],b["dst"],b["n"])
                    != (k,i,sector*512,0x10081000+i*stride,dst,size)):
                raise ValueError(tag+" payload or address")
            if (not previous <= b["prep"] < b["issue"] < b["post"] <= b["last"] < b["idle"]
                    <= b["join"] <= b["enter"] < b["leave"] <= b["release"] <= r["drain"]
                    or not b["post"] < b["first"] < b["idle"]
                    or b["raw"] not in (1,3,9,11) or b["final"] not in (0,8)
                    or not 2 <= b["polls"] <= b["idle"]-b["post"]):
                raise ValueError(tag+" PI, synchronous lease or consumer")
            previous = b["release"]
            bands.append(b)
        runs.append(dict(**r, bands=bands, pipe=0))
    return dict(physical=physical, terminal=end, hz=46875000, runs=runs)
