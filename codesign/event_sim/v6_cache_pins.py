"""Rebind native expert routes after a change to permanent cartridge storage.

Feed the exact depths and first demand sequence back to the four-rank clock.
Keep earlier issue conditional on the current source and real PI ownership.
Report absolute demand, so no cart saving can be stacked with an RDRAM hit.
"""
from argparse import ArgumentParser
from functools import cache
from itertools import product
import json
from multiprocessing import get_context
from statistics import fmean

from . import v6_cache_audit as audit
from . import v6_cache_map as display
from .v6_cache_search import DONORS
from .v6_schedule import LAYERS, MS, TOP

PLANS = ("layer4","admit3","exposure4","exposure8","exposure10","exposure39")
CAPS = (0,16,32,48,62,63,"retain","cursor62")


def rebind(positions, rows, phase_shift=0):
    result=[]
    depth_changes = phase_changes = 0
    for (fold,step,prev), (f,s,layers) in zip(positions,rows,strict=True):
        if (f,s)!=(fold,step) or len(layers)!=LAYERS:
            raise ValueError("wrong decode cohort")
        current=[]
        for (keys,depth,phase),(new_keys,new_depth,early,slate) in zip(prev,layers,strict=True):
            if (new_keys!=keys or len(set(new_keys))!=TOP or len(new_depth)!=TOP or
                    any(not 0<=d<=4 for d in new_depth) or len(slate)!=8 or early<0):
                raise ValueError("rank, depth or early slate mismatch")
            first=(early+phase_shift+len(slate))%64
            current.append([keys,new_depth,first])
            phase_changes += first!=phase
            depth_changes += depth!=new_depth
        result.append([f,s,current])
    return result,dict(depth_changes=depth_changes,phase_changes=phase_changes)


def inputs(root):
    folder=root/"console-cycle-20261227/joint/placement/wide"
    read=lambda p:json.loads((folder/p).read_bytes())
    data=display.inputs(root,"v8-matched")
    routes=read("tight-pins/price.json")["schedules"]
    lazy=read("retain/price.json")["schedules"]
    if lazy["0"]["rows"]!=routes["0"]["rows"]:
        raise ValueError("on-use policy changed its control")
    data["absolute"]=True
    data["tapes"]={}
    data["changed"]={}
    for cap in CAPS:
        schedule=(lazy["62"] if cap=="retain" else
                  routes["62"] if cap=="cursor62" else routes[str(cap)])
        rows,stats=rebind(data["positions"],schedule["rows"],62 if cap=="cursor62" else 0)
        if not cap and rows!=data["positions"]:
            raise ValueError("base calendar changed")
        data["tapes"][str(cap)]=rows
        data["changed"][str(cap)]=stats
    control=read("experts.json")
    data["targets"]={name:{d:{k:r["gain_ms"] for k,r in p["donors"][d].items()}
                            for d in DONORS} for name,p in control["plans"].items()}
    return data


@cache
def visits_for(cap,p):
    data=audit.STATE
    current=dict(data,positions=data["tapes"][str(cap)])
    mode,h=display.PLANS[p]
    visits,summary,_=audit.history(current,mode,h)
    return visits,summary["totals"]


def compare(task):
    d,media,frame,p=task
    data=audit.STATE
    result={}
    for cap in CAPS:
        if (media or p!="exposure8") and cap not in (0,62,63,"retain"):
            continue
        v,t=visits_for(cap,p)
        r=audit.score(data,v,bridge=True,donor=d,media=media,
                      vi_bank=3 if frame else None,duty=display.FRACTION if frame else 0,
                      include_rows=True)
        if not cap and not media:
            key="1/field" if frame else "1/separate"
            if abs(r["gain_ms"]-data["targets"][p][d][key])>1e-10:
                raise ValueError("calendar zero must reproduce signed exposure")
        elapsed=[round(bare-gain/MS) for bare,gain in zip(r["bare_count"],r["positions_ms"],strict=True)]
        if not cap:
            reference=elapsed
            neutral=r["bare_count"]
        delta=[a-b for a,b in zip(reference,elapsed,strict=True)]
        base=[a-b for a,b in zip(neutral,r["bare_count"],strict=True)]
        legal=r["terminal_histogram"]
        if sum(x[-1] for x in legal)!=(LAYERS-1)*len(v):
            raise ValueError("missing terminal eligibility")
        cold=[x for x,(_,step,_) in zip(delta,data["positions"],strict=True) if step==1]
        result[cap]=dict(gain_ms=fmean(delta)*MS, cold_ms=fmean(cold)*MS,
                         bare_gain_ms=fmean(base)*MS,bare_relative_count=base,
                         elapsed_ms=fmean(elapsed)*MS,
                         before_head_gain_ms=r["gain_ms"],relative_count=delta,
                         faster=sum(x>0 for x in delta),slower=sum(x<0 for x in delta),
                         totals=t,counters=r["counters"],terms=r["cost_ms"],
                         minimum_terminal=min(x[1] for x in legal),histogram=legal)
    return f"{d}/{media}/frame{frame}/{p}",result


def evaluate(stream,data,args):
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    options=parser.parse_args(args)
    audit.STATE=data
    audit.body_clock.cache_clear()
    visits_for.cache_clear()
    work=list(product(DONORS,[0],(0,1),PLANS))
    work.extend(product(DONORS,(10,20),(1,),("exposure4","exposure8")))
    with get_context("fork").Pool(options.workers) as pool:
        results=dict(pool.map(compare,work,chunksize=1))
    print(json.dumps(dict(unit="positive gain is faster at fixed policy relative to zero added cart pages",
                          cohort=[x[:2] for x in data["positions"]],changes=data["changed"],
                          results=results),separators=(",",":"),allow_nan=False))

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22
