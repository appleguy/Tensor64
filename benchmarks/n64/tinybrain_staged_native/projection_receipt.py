"""TBMH and TBMA. Stream after the same-pin mixed and mixed_trace modules."""
try:
    from tinybrain_staged_mixed_trace_log import validate as trace
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    trace = run_path(str(Path(__file__).with_name("mixed_trace_receipt.py")))["validate"]

FIELDS = "i heads scans done d4 d6 djobs attn ajobs drains".split()
END = "TBMH,END,prompt=23,steps=1,bad=0,drain=1,release=1"


def validate(lines, *, physical=True, prompt=23, all_roles=False, series=None, grouped=False, sd_hits=0,
             tiles=(), decision_cap=None):
    tag = "TBMA" if all_roles else "TBMH"
    build = tag.lower()+"28"
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith(tag+",")]
    if not physical and rows == [tag+",NO_CART,issued=0"]:
        return dict(physical=False, terminal=rows[0], issued=0)
    count = 3 if series is None else 2+series
    if (not physical or len(rows)!=5+16*count or rows[-1]!=END.replace("TBMH",tag)
            or not rows[0].startswith(tag+",MEDIA,build="+build+",")):
        raise ValueError(tag+" coverage or terminal")
    base, stats, extra = [], [], []
    for row in rows:
        if not row.startswith(tag+",PROJ,"):
            base.append(row.replace(tag+",","TBMT,",1).replace("build="+build,"build=tbmt28"))
            continue
        parts = [x.partition("=") for x in row.split(",")[2:]]
        if [k for k,_,_ in parts] != FIELDS:
            raise ValueError("projection schema")
        x = {k:int(v) for k,_,v in parts}
        i = len(stats)
        if i>=count or x.pop("i")!=i or min(x.values())<0 or max(x.values())>2**32-1:
            raise ValueError("projection phase")
        if (x["heads"],x["scans"],x["done"]) != ((308,39,1) if i else (0,0,0)):
            raise ValueError("Q6 strip tail, scans or drain")
        # Revisit every matrix except the last Q/O, with the same total jobs.
        repeated = i == 1 and bool(tiles)
        attention = 384 if i and all_roles else 0
        if repeated and all_roles:
            attention += 360
        jobs = (0, 11*32*prompt+8*prompt+24, 384)[min(i,2)] if all_roles else 0
        downs = (0,(11*prompt+1)*4*12,12*4*12)[min(i,2)] if all_roles else 0
        if x["attn"]!=attention or x["ajobs"]!=jobs or x["djobs"]!=downs:
            raise ValueError("attention/down coverage")
        if not downs and (x["d4"] or x["d6"] or x["drains"]):
            raise ValueError("unexpected projection")
        if i>=2 and downs and (x["d4"],x["d6"])!=(288,288):
            raise ValueError("wrong down formats")
        x["head_bytes"] = 307*65536+45568 if i else 0
        x["down_bytes"] = x["d4"]*18944+x["d6"]*27136
        v_bands = 96 if repeated else 48
        x["attention_bytes"] = (attention-v_bands)*28672+v_bands*52224 if attention else 0
        extra.append((x["heads"]+x["d4"]+x["d6"]+attention,
                      x["head_bytes"]+x["down_bytes"]+x["attention_bytes"]))
        stats.append(x)
    if len(stats)!=count:
        raise ValueError("missing projections")
    result = trace(base, prompt=prompt, tiles=tiles, projection=extra, series=series, grouped=grouped, sd_hits=sd_hits,
                   decision_cap=decision_cap)
    for i,(p,x) in enumerate(zip(result["phases"],stats)):
        if all_roles and i:
            attention_drains = 48 + (46 if i == 1 and tiles else 0)
            if (x["d4"]+x["d6"]!=12*p["mix"]["batches"] or
                    x["drains"]!=p["mix"]["batches"]+attention_drains or x["d4"]%12 or x["d6"]%12):
                raise ValueError("missing projection boundary")
        for op,n in (("head",x["heads"]), ("attention",x["attn"]), ("down",x["d4"]+x["d6"])):
            if n:
                w = p["operators"][op]
                if w["chunks"]!=n or w["reads"]!=n or w["copy"] or w["sectors"]*512!=x[op+"_bytes"]:
                    raise ValueError("wrong packed extent or copied packet")
        p["projection"]=x
    result["media"]["build"]=build
    result["terminal"]=rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
