"""Apply paired Image C pin observations to the native two-page b18 chain.

The only moving cost is the extra time from launching the next SD read
before draining the previous page over PI. Both endpoints stay unchanged.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean, median

from ..v8_native_buffers import STEPS, chains, projection_runs, simulate
from ..v8_sd_profile import HZ, ORDERS, observations
from .firmware_pi import BUS, check_bus
from .firmware_read import FIELDS
from .ledger import check
from .replay_score import records
from .run import read_log

PAIR = ("case slot lba sectors old_lba old_sectors delay done started ended "
        "pi_ticks acks stores rx pause blocked errors peak").split()
POLL = dict(check=32,poll=256,reserve=256)


def load_inputs(paths):
    census,physical,tape,routes,scalar = paths
    clocks = observations(json.loads(physical.read_text()))
    parts,_ = projection_runs(json.loads(census.read_text()),clocks,tape.read_text(),
                              routes.read_text(),json.loads(scalar.read_text()))
    groups = [chunk for phase in STEPS for chunk in chains(parts[phase],"chain")]
    return groups,clocks


def lead(clocks,width,rep):
    r = clocks[width][rep]["charges"]["fast"]
    return r["publish_cache"] + r["fast_arm"] + r["pi_issue"]


def ticks(count):
    return (count*32+7)//15


def shape(a,b):
    return a.sectors,b.sectors


def vectors(groups,clocks):
    found = {}
    for group in groups:
        for a,b in zip(group,group[1:]):
            check(a.index+1==b.index and b.boundary in ("within","between"),"invalid next band")
            key = shape(a,b)
            if key not in found:
                found[key] = dict(old_idx=a.index,new_idx=b.index,
                                  args=[a.sector,a.sectors,b.sector,b.sectors,
                                        *(ticks(lead(clocks,a.sectors,r)) for r in range(2))],
                                  count=0)
            found[key]["count"] += 1
    return list(found.values())


def ages(group,rep,options):
    trace=[]
    simulate(group,rep,2,trace=trace,**options)
    events = {(evt,i):t for evt,i,_,t in trace if evt in ("issued","begin_drain")}
    ages = [events["begin_drain",a.index]-events["issued",b.index]
            for a,b in zip(group,group[1:])]
    check(all(t>=0 for t in ages),"next issue delayed past current drain")
    return ages


def classify(groups,clocks):
    kinds=Counter()
    skipped=Counter()
    for g in groups:
        for rep in range(len(ORDERS)):
            for a,b,age in zip(g,g[1:],ages(g,rep,POLL)):
                remaining=b.costs[rep][1]-POLL["reserve"]-lead(clocks,a.sectors,rep)-age
                kind="fresh" if not age else "done" if remaining<=0 else "partial"
                kinds[kind]+=1
                if kind=="partial":
                    skipped[shape(a,b),age]+=1
    return dict(kinds=kinds,partial_shapes=len(skipped),most=skipped.most_common(8))



def waited_samples(groups,clocks):
    # Cover nonzero ages where the command may still be transferring
    # by the start of payload PI. Re-evaluate at the fitted ages below.
    extra={}
    for g in groups:
        for rep in range(len(ORDERS)):
            for blocked in (False,True):
                for a,b,age in zip(g,g[1:],ages(g,rep,{**POLL,"wire_blocked":blocked})):
                    if age<=0 or age+lead(clocks,a.sectors,rep)>=b.costs[rep][1]-POLL["reserve"]:
                        continue
                    key=(*shape(a,b),age)
                    extra[key]=dict(old_idx=a.index,new_idx=b.index,count=0,age=age,
                                    args=[a.sector,a.sectors,b.sector,b.sectors,
                                          *(ticks(age+lead(clocks,a.sectors,r)) for r in range(2))])
    return list(extra.values())


def startup(clocks,pins):
    # The original firmware-join fixture used 10k synthetic 50 MHz clocks.
    # Attribute the median missing wait to startup as a sensitivity only.
    samples=[]
    for r in pins["commands"][:pins["metrics"]["widths"]]:
        for c in clocks[r["sectors"]]:
            observed=ticks(c["charges"]["fast"]["sd_wait"])
            samples.append((observed-r["reply"])/2)
    return pins["settings"]["lat"]+round(median(samples))


def write_manifest(samples,build):
    with (build/"pair.txt").open("x") as f:
        print(len(samples),file=f)
        for v in samples:
            print(*v["args"],file=f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",nargs=5,type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("build",type=Path)
    args=p.parse_args()
    groups,clocks=load_inputs(args.inputs)
    samples=vectors(groups,clocks)+waited_samples(groups,clocks)
    write_manifest(samples,args.build)
    print(len(samples),sum(row["count"] for row in samples),classify(groups,clocks))
    print("card_startup",startup(clocks,json.loads(args.prior.read_text())))
