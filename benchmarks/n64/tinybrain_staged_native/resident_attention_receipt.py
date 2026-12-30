"""TBRQ. Stream after the same-pin TBRH decoder."""
try:
    from tinybrain_staged_resident_log import validate as resident
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    resident=run_path(str(Path(__file__).with_name("resident_receipt.py")))["validate"]


def validate(lines, *, physical=True, prompt=23, extra_hits=0, tiles=(), decision_cap=None):
    if isinstance(lines,str):
        lines=lines.splitlines()
    rows=[s.strip() for s in lines if s.startswith("TBRQ,")]
    if not physical or not rows or not rows[0].startswith("TBRQ,MEDIA,build=tbrq28,"):
        raise ValueError("TBRQ missing physical media")
    base=[]
    records=[]
    for j,row in enumerate(rows):
        if not row.startswith("TBRQ,QKV,"):
            base.append(row.replace("TBRQ,","TBRH,",1).replace("build=tbrq28,","build=tbrh28,"))
            continue
        i=len(records)
        if not j or not rows[j-1].startswith(f"TBRQ,RES,i={i},"):
            raise ValueError("TBRQ misplaced QKV record")
        # The first tile omits the last Q and O. All its other bands hit
        # on the predicting tile, which fills those remaining 24 Q4 bands.
        hits, hit_bytes = (384, 12140544) if i>=2 else (0, 0)
        if i==1 and tiles:
            hits, hit_bytes = 360, 12140544-24*28672
        x=dict(fills=384 if i==1 else 0,hits=hits,fill_bytes=12140544 if i==1 else 0,
               hit_bytes=hit_bytes,ready=384 if i else 0)
        if row!=f"TBRQ,QKV,i={i},"+",".join(f"{k}={v}" for k,v in x.items()):
            raise ValueError("TBRQ incomplete Q/K/V/O residence")
        records.append(x)
    result=resident(base, prompt=prompt, tiles=tiles, extra_hits=extra_hits+sum(x["hits"] for x in records),
                    decision_cap=decision_cap)
    for p,x in zip(result["phases"],records,strict=True):
        w=p["operators"]["attention"]
        if (x["fills"]+x["hits"]!=w["chunks"] or
                x["fill_bytes"]+x["hit_bytes"]!=w["sectors"]*512 or
                bool(w["sd"])!=bool(x["fills"]) or bool(w["pi"])!=bool(x["ready"])):
            raise ValueError("TBRQ inconsistent attention service")
        p["resident_attention"]=x
        p["sd_bytes"]-=x["hit_bytes"]
        p["sd_calls"]-=x["hits"]
    result["media"]["build"]="tbrq28"
    result["terminal"]=rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
