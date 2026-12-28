"""Validate resident V6 affine and Q6 consumer spans from the original guest."""
from collections import deque
from sc64_trace import fields, uint


BOOT = "V6C,BOOT,build=v6cons27,memory=8388608"
PLAN = "V6C,PLAN,shapes=gup4/dn4/dn6/head6,arms=lssl,cases=16,pi=0"
END = "V6C,END,cases=16,errors=0"
SHAPES = dict(gup4=(64,768,2), dn4=(64,512,1), dn6=(64,512,1), head6=(128,768,1))
STAGES = ("in","launch","reduce","wait","out")


def read(rows, kind, names, *, prefix="V6C"):
    if not rows:
        raise ValueError(f"missing consumer {kind}")
    row = rows.popleft().split(",")
    parsed = fields(row[2:])
    if row[:2] != [prefix,kind] or set(parsed) != set(names.split()):
        raise ValueError(f"invalid consumer {kind} row")
    return {k:v if k in ("arm","shape","mode") else uint(v,32) for k,v in parsed.items()}


def dimensions(name):
    rows,cols,mats = (64,768,1) if name=="gate4" else SHAPES[name]
    q6 = name.endswith("6")
    slabs, outputs = cols//256, rows*mats
    tiles = slabs*outputs//8
    prep = dict(shape=name, rows=rows, cols=cols, matrices=mats,
                native=tiles*8*(210 if q6 else 144), packed=tiles*8*(210 if q6 else 148))
    sp_in = tiles*(1664 if q6 else 1152) + slabs*(288 if q6 else 528)
    case = {"shape":name, "tiles":tiles, "in":sp_in, "out":tiles*(32 if q6 else 64)}
    check = dict(raw=case["out"]//4, logits=outputs, guards=0, errors=0, ok=1)
    return prep,case,check


def verify(relevant):
    rows = deque(relevant)
    if len(rows)<2 or rows.popleft()!=BOOT or rows.popleft()!=PLAN:
        raise ValueError("unexpected V6 consumer build or plan")
    preparation, cases = {}, []
    for name in SHAPES:
        prep,case,check = dimensions(name)
        p = read(rows,"PREP","shape rows cols matrices native packed repack act setup")
        if not prep.items() <= p.items() or any(not 0<p[k]<2**31 for k in ("repack","act","setup")):
            raise ValueError("invalid dimensions or preparation")
        preparation[name] = p
        for arm in "lssl":
            i = len(cases)
            c = read(rows,"CASE","id shape arm tiles in out wall act drain")
            if (not dict(case,id=i,arm=arm).items() <= c.items() or
                    not 0<c["act"]+c["drain"]<c["wall"]<2**31 or not min(c["act"],c["drain"])):
                raise ValueError(f"wrong shape, arm or wall at {i}")
            c["stamps"] = []
            covered = c["act"]+c["drain"]
            if arm=="s":
                for t in range(c["tiles"]):
                    r = read(rows,"TILE","id tile in launch reduce wait out lo hi")
                    if ((r["id"],r["tile"])!=(i,t) or r["lo"]>r["hi"]
                        or not r["reduce"]+r["wait"]<=r["hi"]<=r["launch"]+r["reduce"]+r["wait"]
                        or r["lo"]>r["reduce"]+r["wait"] or not r["in"] or not r["out"]):
                        raise ValueError(f"wrong RSP bracket at {i}/{t}")
                    covered += sum(r[k] for k in STAGES)
                    c["stamps"].append(r)
                if covered > c["wall"]:
                    raise ValueError("stamps exceed consumer wall")
            if read(rows,"CHECK","id raw logits guards errors ok") != dict(check,id=i):
                raise ValueError(f"consumer oracle failed at {i}")
            cases.append(c)
    if list(rows) != [END]:
        raise ValueError("incomplete or extra V6 consumer results")
    return dict(boot=BOOT, preparation=preparation, cases=cases, terminal=END,
                timing_usable=False, units="Count, resident inputs with PI idle")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
