"""Offline TBJ2 decoder. Stream after same-pin staged_route."""
try:
    from tinybrain_staged_route_log import validate as route
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    route=run_path(str(Path(__file__).with_name("route_receipt.py")))["validate"]

END="TBJ2,END,prompt=23,steps=1,bad=0,drain=1,release=1"


def validate(lines, *, physical=True):
    if isinstance(lines,str):
        lines=lines.splitlines()
    rows=[s.strip() for s in lines if s.startswith("TBJ2,")]
    if not physical and rows==["TBJ2,NO_CART,issued=0"]:
        return dict(physical=False,terminal=rows[0],issued=0)
    if (not physical or len(rows)!=83 or rows[-1]!=END or
            not rows[0].startswith("TBJ2,MEDIA,build=tbj228,")):
        raise ValueError("TBJ2 coverage")
    base=[]
    groups=[]
    for row in rows:
        kind=row.split(",")[1]
        if kind not in ("LIST","SPAN"):
            base.append(row.replace("TBJ2,","TBJR,",1).replace("build=tbj228,","build=tbjr28,"))
            continue
        keys=("i lists issued joined payloads setup stop settle" if kind=="LIST" else
              "i gate up exposed cache pi early").split()
        pairs=[t.partition("=") for t in row.split(",")[2:]]
        if [k for k,_,_ in pairs]!=keys:
            raise ValueError("TBJ2 descriptor schema")
        x={k:int(v) for k,_,v in pairs}
        if min(x.values())<0 or max(x.values())>=2**64:
            raise ValueError("TBJ2 unsigned field")
        i=x.pop("i")
        if kind=="LIST" and i==len(groups):
            groups.append(x)
        elif kind=="SPAN" and i==len(groups)-1 and i>=0 and "gate" not in groups[i]:
            groups[i].update(x)
        else:
            raise ValueError("TBJ2 descriptor order")
    result=route(base,grouped=True)
    for phase,x in zip(result["phases"],groups,strict=True):
        w=phase["operators"]["gate"]
        n=phase["mix"]["batches"]
        if ("gate" not in x or (x["lists"],x["issued"],x["joined"],x["payloads"])!=(n,8*n,8*n,16*n)
            or (not n and any(x.values())) or (n and min(x.values())<=0)
            or x["settle"]<n*234375 or x["settle"]>x["stop"]
            or x["early"]>x["pi"] or x["exposed"]>x["gate"]+x["up"]
            or x["exposed"]!=w["sd"] or x["pi"]!=w["pi"]
            or x["cache"]+x["exposed"]+x["pi"]!=w["rail"]
            or x["setup"]+x["stop"]+w["rail"]>w["reader"]):
            raise ValueError("TBJ2 grouped clocks or handback")
        phase["list"]=x
        phase["sd_bytes"]=phase["sectors"]*512
        phase["pi_bytes"]=phase["sd_bytes"]-256*x["payloads"]
        phase["sd_calls"]=phase["calls"]-x["payloads"]+x["issued"]
    result["terminal"]=END
    result["media"]["build"]="tbj228"
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
