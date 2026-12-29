"""TBRG. Stream after TBRF. Reconcile the LIST subset against actual demand."""
try:
    from tinybrain_staged_resident_frequency_log import validate as frequency
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    frequency=run_path(str(Path(__file__).with_name("resident_frequency_receipt.py")))["validate"]


READY="TBRG,READY,aux=54425247"
START="TBRG,START,aux=54425247"


def fields(row,names):
    pairs=[x.partition("=") for x in row.split(",")[2:]]
    if [x[0] for x in pairs]!=names.split() or not all(v.isdecimal() for _,_,v in pairs):
        raise ValueError("TBRG field schema")
    return {k:int(v) for k,_,v in pairs}


def validate(lines, *, physical=True):
    if isinstance(lines,str):
        lines=lines.splitlines()
    rows=[s.strip() for s in lines if s.startswith("TBRG,")]
    if (not physical or len(rows)<3 or rows[:2]!=[READY,START] or
            not rows[2].startswith("TBRG,MEDIA,build=tbrga28,") or
            any(s.startswith(("TBRG,READY,", "TBRG,START,")) for s in rows[2:])):
        raise ValueError("TBRG requires one fresh AUX start before media")
    rows=rows[2:]
    base=[]
    stats=[]
    for j,row in enumerate(rows):
        if row.startswith("TBRG,LIST,"):
            i=len(stats)
            if (not j or not rows[j-1].startswith(f"TBRG,USED,i={i},layer=11," if i else "TBRG,EXP,i=0,")
                    or j+2>=len(rows) or not rows[j+1].startswith("TBRG,SPAN,")
                    or not rows[j+2].startswith(f"TBRG,OP,i={i},op=0,")):
                raise ValueError("TBRG list position")
            x=fields(row,"i lists posted joined hints closed pending quiet")
            y=fields(rows[j+1],"i setup publish wait off settle close pi_pending pi_quiet")
            if x.pop("i")!=i or y.pop("i")!=i:
                raise ValueError("TBRG list phase")
            stats.append({**x,**y})
        elif row.startswith("TBRG,SPAN,"):
            if not j or not rows[j-1].startswith("TBRG,LIST,"):
                raise ValueError("TBRG orphan span")
        else:
            base.append(row.replace("TBRG,","TBRF,",1).replace("build=tbrga28,","build=tbrf28,"))
    result=frequency(base)
    for p,m in zip(result["phases"],stats,strict=True):
        n=p["resident_expert"]["bypass"]//28
        gate=p["operators"]["gate"]
        if (m["lists"]!=n or m["closed"]!=n or m["posted"]!=16*n or m["joined"]!=16*n
                or m["hints"]!=8*n or m["pending"]+m["quiet"]!=16*n or m["quiet"]<4*n
                or bool(m["pi_pending"])!=bool(m["pending"]) or bool(m["pi_quiet"])!=bool(m["quiet"])
                or (not n and any(m.values())) or (n and not min(m[k] for k in ("setup","publish","wait","off")))
                or m["settle"]<n*(result["hz"]//200) or m["off"]+m["settle"]>m["close"]
                or m["setup"]+m["publish"]>p["rail"]["select"] or m["wait"]>gate["sd"]
                or m["close"]>p["rail"]["restore"] or m["pi_pending"]+m["pi_quiet"]>gate["pi"]
                or sum(m[k] for k in ("setup","publish","wait","close","pi_pending","pi_quiet"))>gate["rail"]):
            raise ValueError("TBRG list coverage, shutdown or service mismatch")
        p["follow"]=m
    result["media"]["build"]="tbrga28"
    result["start_aux"]=0x54425247
    result["terminal"]=rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
