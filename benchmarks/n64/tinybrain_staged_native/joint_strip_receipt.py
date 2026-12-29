"""Indexed TBDE with six Q4 role counters and a post-decision sample replay."""
import re

try:
    from tinybrain_down_pages_log import validate as down
    from tinybrain_joint_cache_log import bind_cache
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    down = run_path(str(Path(__file__).with_name("down_pages_receipt.py")))["validate"]
    bind_cache = run_path(str(Path(__file__).with_name("joint_cache_receipt.py")))["bind_cache"]

ROLES = ("q","k","o","gate","up","down_q4")
FIELDS = ("i","r","calls","ticks","first","fold","tiles")
CHECK = ("strip","mask","words","diff","ticks")
ROW = re.compile("QSTRIP" + "".join(f",{k}=([0-9]+)" for k in FIELDS))
VERIFY = re.compile("QCHECK" + "".join(f",{k}=([0-9]+)" for k in CHECK))


def validate(lines, *, physical=True, active):
    tag = "TB4S" if active else "TB4C"
    build = tag.lower()+"29"
    if isinstance(lines,str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5]==","]
    def first(kind):
        return next((i for i,r in enumerate(rows) if r.startswith(tag+","+kind+",")), -1)
    cache, pages, start = map(first, ("DCACHE","PAGES","QSTRIP"))
    check = len(rows)-4
    if (not 0 < cache < pages < start < check or any(not r.startswith(tag+",") for r in rows)
            or not rows[0].startswith(tag+",MEDIA,build="+build+",")
            or not rows[cache-1].startswith(tag+",ATPI,")
            or not rows[start-1].startswith(tag+",DPAGE,")
            or not rows[check+1].startswith(tag+",IDS,")):
        raise ValueError(f"{tag} missing or misplaced strip counters")
    base = ["TBDE,"+r[5:] for r in rows[:cache]+rows[pages:start]+rows[check+1:]]
    base[0] = base[0].replace(build,"tbde29",1)
    result = down(base,physical=physical,active=True)
    bind_cache(result,rows[cache:pages],tag,True)
    phases = result["phases"][1:]
    if check-start != 6*len(phases):
        raise ValueError(f"{tag} incomplete Q4 role set")
    for p in phases:
        i = p["i"]
        # TB_LAST_ONLY prunes Q/O and expert work at layer 11. All six
        # Q4 down layers are full. K still visits every prompt position.
        full = 23 if i==1 else 1
        used = 11*full+1
        counts = (12*used,48*full,12*used,32*used,32*used,288*full)
        bins = {}
        for r,name in enumerate(ROLES):
            match = ROW.fullmatch(rows[start][5:])
            start += 1
            if not match:
                raise ValueError(f"{tag} invalid QSTRIP row")
            values = tuple(map(int,match.groups()))
            _,_,calls,ticks,first_ticks,fold,tiles = values
            if (values[:3]!=(i,r,counts[r]) or tiles!=(16 if r==5 else 24)
                    or not 0 < fold <= first_ticks <= ticks):
                raise ValueError(f"{tag} phase {i} invalid {name} sample")
            bins[name] = dict(zip(FIELDS,values))
        for op,roles in (("attention",ROLES[:3]),("gate",ROLES[3:5]),("down",ROLES[5:])):
            operator = p["operators"][op]
            if sum(bins[k]["ticks"] for k in roles)>operator["wall"]-operator["reader"]:
                raise ValueError(f"{tag} phase {i} {op} clocks exceed non-reader time")
        p["qstrip"] = bins
    sample = VERIFY.fullmatch(rows[check][5:])
    if not sample:
        raise ValueError(f"{tag} missing QCHECK")
    values = tuple(map(int,sample.groups()))
    if values[:4]!=(int(active),63,384,0) or not 0 < values[-1] <= result["ids"]["finish"]:
        raise ValueError(f"{tag} opposite-kernel sample or finish timing mismatch")
    result["qcheck"] = dict(zip(CHECK,values))
    result["media"]["build"] = build
    result["terminal"] = rows[-1]
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
