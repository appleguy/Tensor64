"""TBJR adds actual ordered route IDs to the TBMA receipt."""
import re
try:
    from tinybrain_staged_mixed_head_log import validate as projection
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    projection=run_path(str(Path(__file__).with_name("projection_receipt.py")))["validate"]

END="TBJR,END,prompt=23,steps=1,bad=0,drain=1,release=1"


def validate(lines, *, physical=True, grouped=False):
    if isinstance(lines,str):
        lines=lines.splitlines()
    rows=[s.strip() for s in lines if s.startswith("TBJR,")]
    if not physical and rows==["TBJR,NO_CART,issued=0"]:
        return dict(physical=False,terminal=rows[0],issued=0)
    if (not physical or len(rows)!=77 or rows[-1]!=END or
        not rows[0].startswith("TBJR,MEDIA,build=tbjr28,")):
        raise ValueError("TBJR coverage")
    base=[row.replace("TBJR,","TBMA,",1).replace("build=tbjr28,","build=tbma28,")
          for row in rows[:50]+rows[-3:]]
    result=projection(base,all_roles=True,grouped=grouped)
    routes=[]
    batches=[0,0,0]
    for j,line in enumerate(rows[50:-3]):
        phase,layer=1+j//12,j%12
        start=23 if phase==2 else 22 if layer==11 else 0
        n=1 if start else 23
        prefix=f"TBJR,ROUTE,i={phase},layer={layer},start={start},n={n},ids="
        if not line.startswith(prefix) or not re.fullmatch("[A-X]{%d}"%(4*n),line[len(prefix):]):
            raise ValueError("TBJR route layout")
        ranks=[ord(ch)-65 for ch in line[len(prefix):]]
        batches[phase]+=len(set(ranks))
        for i in range(n):
            ids=ranks[i*4:i*4+4]
            if len(set(ids))!=4:
                raise ValueError("TBJR duplicate expert")
            routes.append(dict(phase=phase,layer=layer,position=start+i,ids=ids))
    if batches!=[p["mix"]["batches"] for p in result["phases"]]:
        raise ValueError("TBJR route and batch counts disagree")
    result.update(routes=routes,terminal=END)
    result["media"]["build"]="tbjr28"
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
