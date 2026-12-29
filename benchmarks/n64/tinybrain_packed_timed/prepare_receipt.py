"""TBAP Q4 gate/up, same consumer with activation before or under gate PI."""
END = "TBAP,END,cases=2,runs=4,bad=0,drain=1"


def parse(line, kind, keys):
    fields = line.split(",")
    if (fields[:2] != ["TBAP", kind] or
            [f.partition("=")[0] for f in fields[2:]] != keys.split()):
        raise ValueError("TBAP row shape")
    return {k:int(f.partition("=")[2], 0) for k,f in zip(keys.split(), fields[2:])}


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBAP,")]
    boot = f"TBAP,BOOT,build=tbap28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    if len(rows) != 18 or rows[0] != boot or rows[-1] != END:
        raise ValueError("TBAP boot, count or handback")
    it = iter(rows[1:-1])
    runs = []
    for k, early in enumerate((0,1,1,0)):
        a = parse(next(it), "ACT", "k early begin done")
        r = parse(next(it), "RUN", "k mode prep ready drain end")
        if ((r["k"],r["mode"],a["k"],a["early"]) != (k,3,k,early)
                or not 0 <= r["prep"] < r["ready"] <= a["begin"] < a["done"]
                < r["drain"] < r["end"] < 2**31):
            raise ValueError("TBAP order, prep or drain")
        parts = []
        for i in (0,1):
            b = parse(next(it), "PART",
                      "k i src dst n issue post first last idle join enter leave release polls raw final")
            if ((b["k"],b["i"],b["src"],b["dst"],b["n"])
                    != (k,i,0x100a1000+i*0x20000,0x2f6c0+i*28416,28416)):
                raise ValueError("TBAP payload or landing")
            if (not r["ready"] <= b["issue"] < b["post"] <= b["last"] < b["idle"]
                    <= b["join"] <= b["enter"] < b["leave"] <= b["release"] <= r["drain"]
                    or not b["post"] < b["first"] < b["idle"]
                    or b["raw"] not in (1,3,9,11) or b["final"] not in (0,8)
                    or not 2 <= b["polls"] <= b["idle"]-b["post"]):
                raise ValueError("TBAP PI or SP order")
            parts.append(b)
        gate,up = parts
        if (gate["join"] > up["issue"] or up["first"] > gate["enter"]
                or gate["release"] > up["idle"]
                or early and (a["begin"] < gate["first"] or a["done"] > gate["idle"])
                or not early and a["done"] > gate["issue"]):
            raise ValueError("TBAP activation or up issue window")
        runs.append(dict(**r, activation=a, parts=parts))
    return dict(physical=physical, terminal=END, hz=46875000, runs=runs)
