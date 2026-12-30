"""Stream after same-pin mixed, mixed_trace and mixed_head."""
import re
try:
    from tinybrain_staged_mixed_head_log import validate as projection
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    projection = run_path(str(Path(__file__).with_name("projection_receipt.py")))["validate"]


def validate(lines, *, physical=True, prompt=23, sd_hits=0, tiles=(), decision_cap=None):
    if isinstance(lines, str):
        lines=lines.splitlines()
    rows=[s.strip() for s in lines if s.startswith("TBM3,")]
    if not physical and rows==["TBM3,NO_CART,issued=0"]:
        return dict(physical=False, terminal=rows[0], issued=0)
    if decision_cap is not None and (tiles or not 1 <= prompt <= 32 or not 1 <= decision_cap <= 11):
        raise ValueError("unsupported linked workload")
    if decision_cap is None and (prompt, tiles) not in ((23, ()), (24, ()), (25, ()), (33, (1, 32)), (33, (16, 17)), (33, (32, 1))):
        raise ValueError("unexpected prompt length")
    end=re.fullmatch(rf"TBM3,END,prompt={prompt},steps=([0-9]|10|11),stop=([01]),bad=0,drain=1,release=1",
                     rows[-1] if rows else "")
    if not physical or not end or not rows[0].startswith("TBM3,MEDIA,build=tbm328,"):
        raise ValueError("TBM3 missing media or terminal")
    steps,stop=map(int,end.groups())
    # Share the projection phase parser. Only the outer envelope differs.
    base=[row.replace("TBM3,","TBMA,",1).replace("build=tbm328,","build=tbma28,")
          for row in rows[:-1]]
    base.append("TBMA,END,prompt=23,steps=1,bad=0,drain=1,release=1")
    result=projection(base, prompt=prompt, tiles=tiles, all_roles=True,series=steps, sd_hits=sd_hits,
                      decision_cap=decision_cap)
    if result["ids"]["stop"]!=stop:
        raise ValueError("TBM3 stop mismatch")
    result["media"]["build"]="tbm328"
    result["terminal"]=rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
