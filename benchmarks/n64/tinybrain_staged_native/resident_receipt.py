"""TBRH. Stream after the same-pin TBM3 decoder and its dependencies."""
try:
    from tinybrain_staged_three_log import validate as three
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    three=run_path(str(Path(__file__).with_name("three_receipt.py")))["validate"]


def validate(lines, *, physical=True, prompt=23, extra_hits=0, tiles=(), decision_cap=None):
    if isinstance(lines,str):
        lines=lines.splitlines()
    rows=[s.strip() for s in lines if s.startswith("TBRH,")]
    if not physical and rows==["TBRH,NO_CART,issued=0"]:
        return dict(physical=False,terminal=rows[0],issued=0)
    if not physical or not rows or not rows[0].startswith("TBRH,MEDIA,build=tbrh28,"):
        raise ValueError("TBRH missing media")
    base=[]
    records=[]
    for row in rows:
        if not row.startswith("TBRH,RES,"):
            base.append(row.replace("TBRH,","TBM3,",1).replace("build=tbrh28,","build=tbm328,"))
            continue
        i=len(records)
        if not base or not base[-1].startswith(f"TBM3,RAIL,i={i},"):
            raise ValueError("TBRH misplaced residence record")
        fills=308 if i==1 else 0
        hits=308 if i>=2 else 0
        x=dict(fills=fills,hits=hits,fill_bytes=20165120 if fills else 0,
               hit_bytes=20165120 if hits else 0,ready=308 if i else 0)
        if row!=f"TBRH,RES,i={i},"+",".join(f"{k}={v}" for k,v in x.items()):
            raise ValueError("TBRH incomplete head coverage")
        records.append(x)
    result=three(base, prompt=prompt, tiles=tiles, sd_hits=extra_hits+sum(x["hits"] for x in records),
                 decision_cap=decision_cap)
    for p,x in zip(result["phases"],records,strict=True):
        head=p["operators"]["head"]
        if (x["fills"]+x["hits"]!=head["chunks"] or
                x["fill_bytes"]+x["hit_bytes"]!=head["sectors"]*512 or
                bool(head["sd"])!=bool(x["fills"]) or bool(head["pi"])!=bool(x["ready"])):
            raise ValueError("TBRH inconsistent head service")
        p.update(resident=x,pi_bytes=p["sectors"]*512,
                 sd_bytes=p["sectors"]*512-x["hit_bytes"],sd_calls=p["calls"]-x["hits"])
    result["media"]["build"]="tbrh28"
    result["terminal"]=rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
