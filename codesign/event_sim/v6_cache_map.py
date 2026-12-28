"""Compare specific physical destinations at constant cache admission and size.

The two boot surfaces and the moved surface never scan banks 0, 4, 5 or 6.
Only bank 3 intersects the proposed packed cache. Preserve every redirected
miss and price only the affected fraction, then rerun all subsequent joins.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from multiprocessing import get_context

from . import v6_cache_audit as audit
from . import v6_cache_search as search
from .sc64_pi_wide import END, PERIOD, SEAM

PLANS = dict(admit3=("admit",3),layer4=("layer",4),exposure4=("exposure",4),
             exposure8=("exposure",8),exposure10=("exposure",10),
             exposure39=("exposure",39))
MIB=1<<20
BASE=0x80000000
BANK4=BASE+4*MIB
BANK7=BASE+7*MIB
SLOT=0x1a000
FRACTION=(END-SEAM)/PERIOD


def inputs(root, tag):
    data=audit.inputs(root,tag)
    directory=root/"console-cycle-20261227/joint/placement/wide"
    rows=json.loads((directory/"score.json").read_bytes())["by_size"]
    data["placement"]=[rows[str(n)]["same_control_active"]["effect_count"]["mean"]
                       for n in (audit.LINE,52224,audit.BAND)]
    data["bank3"]=rows[str(audit.LINE)]["crossing"]["after"]["same"]["effect_count"]["mean"]
    data["terminal"]=True
    return data


def addresses(capacity, high):
    """Leave the persistent head, controller and expired-row owners unchanged."""
    start=capacity["start"]
    if high and capacity["lines"]:
        start=max(start,BANK4)
    high_water=start+capacity["lines"]*capacity["stride"]
    stage=max(audit.HOT[0],audit.align(high_water,4096))
    end=stage+2*SLOT
    if stage<BASE+6*MIB or end>BANK7 or start<capacity["persistent"][1]:
        raise ValueError("no room between cold and hot slots")
    return dict(cache=[start,high_water],hot=[stage,stage+SLOT],end=end,
                spare=BANK7-end,bank3_unused=start-capacity["start"],
                extra_high_water=end-audit.HOT[-1]-SLOT,lines=capacity["lines"])


def mapping(data,mode,h):
    visits,info,rows=audit.history(data,mode,h)
    fixed=addresses(info["capacity"],False)
    raised=addresses(info["capacity"],True)
    addresses_seen=Counter()
    cold=Counter()
    for r in rows:
        address=r[-1]
        if not fixed["cache"][0]<=address<=fixed["cache"][1]-audit.LINE:
            raise ValueError("fill outside arena")
        n=audit.overlap(address,audit.LINE,3)
        addresses_seen[n]+=1
        if r[3]==1:
            cold[n]+=1
        if audit.overlap(address+raised["bank3_unused"],audit.LINE,3):
            raise ValueError("hot mapping still intersects display bank 3")
    return visits,dict(fixed=fixed,raised=raised,histogram=addresses_seen,cold=cold,
                       totals=info["totals"],clock_count=len(visits))


def job(spec):
    name,donor=spec
    data=audit.STATE
    mode,h=PLANS[name]
    visits,layout=mapping(data,mode,h)
    runs={}
    for bridge in (False,True):
        for label,duty in (("separate",0),("field",FRACTION),("active",1),
                           ("field_after",FRACTION*data["bank3"]/data["placement"][0])):
            if not bridge and label not in ("separate","field"):
                continue
            # All physical landing slots occupy bank 6 and all misses that
            # move high are disjoint. Reuse the exact separated clock for them.
            r=audit.score(data,visits,bridge=bridge,donor=donor,vi_bank=3 if duty else None,
                          duty=duty,include_rows=True)
            histogram=r["terminal_histogram"]
            if sum(x[-1] for x in histogram)!=11*len(visits):
                raise ValueError("missing rank-D terminal")
            if duty:
                mapped=sum(n*f for n,f in layout["histogram"].items())
                if r["counters"].get("fill_shared_bytes",0)!=mapped:
                    raise ValueError("omitted or duplicated fill")
            runs[f"{int(bridge)}/{label}"]=r
    return (name,donor,layout,runs)


def study(data,workers):
    audit.STATE=data
    audit.body_clock.cache_clear()
    work=[(p,d) for p in PLANS for d in search.DONORS]
    out=dict(paired_count=data["placement"],bank3_post_crossing=data["bank3"],
             duty=FRACTION,frames={"frame0":0x292a00,"frame1":0x2dda40,"frame2":0x700000},
             positions=[[f,i] for f,i,_ in data["positions"]],plans={})
    with get_context("fork").Pool(workers) as pool:
        for name,donor,layout,runs in pool.map(job,work,chunksize=1):
            p=out["plans"].setdefault(name,dict(layout=layout,donors={}))
            p["donors"][donor]=runs
    return out


def evaluate(stream,data,args):
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    options=parser.parse_args(args)
    print(json.dumps(study(data,options.workers),separators=(",",":"),allow_nan=False))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22
