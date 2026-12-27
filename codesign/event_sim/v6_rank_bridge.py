"""Carry the first PI of an observed next rank across the previous Down.

A three-bit mask shares the 625-byte split-order table. Train without the
range clock, test on actual ring phases with that clock. All policies use
the same placement, physical issue order within a band, and expert IDs.
"""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
import json
from multiprocessing import get_context
from os import cpu_count
from platform import node
from statistics import mean
from time import perf_counter, process_time

from . import v6_event_trial as trial
from .v6_pi_lookahead import RankBridge, simulate
from .v6_schedule import BANDS, MS


COSTS = {"low": RankBridge(branch=128, extra_work=543, to_len=43, lead=135, join=436),
         "central": RankBridge(),
         "high": RankBridge(branch=512, extra_work=2250, join=616)}
FEATURES = trial.FEATURES + ("warm_bridge","cold_bridge","bridge_blocked","idle","polls","first","high")
POLICIES = ("baseline","all","warm","table")
WITNESS = (2,108)


def inputs(root):
    data = trial.inputs(root)
    folder = root/"console-cycle-20261227"
    sched = json.loads((folder/"search/event-cost/schedule.json").read_bytes())
    token = json.loads((folder/"token/sim/timeline.json").read_bytes())
    data["retuned"] = sched["masks"]
    data["means"] = {k:v["retune_gain"]["mean_ms"] for k,v in sched["summary"].items()}
    data["witness"] = {k:dict(wall=v["wall"],layers=v["layers"]) for k,v in token["runs"].items()}
    return {k:data[k] for k in ("donors","ledger","half","routes","outside","retuned","masks","means","witness")}


def clocks(data):
    hosts = {k:trial.fit(data["ledger"][k],continuous=True)
             for k in ("depth","order","choice","range")}
    media = [trial.idle.prices(d,"phase")[0] for d in data["donors"]]
    return hosts,media


def schedule(d,split,mask,host,media,config=None,detail=False):
    return simulate(media, **trial.task(d,mask,"range",split),timing=host,
                    bridge=config,detail=detail,fast_idle=True)


def unpack(r):
    return (r["ticks"], *(r["stats"].get(k,0) for k in FEATURES))


def warm(d):
    return sum((d[i+1]>0)<<i for i in range(3))


def terms(base,r):
    return {k:base["stats"].get(k,0)-r["stats"].get(k,0) for k in trial.FEATURES}


def diagnose(base,r):
    def carries(z):
        return {p["band"] for p in z["pi"] if p["overlap"]!="sync"}
    def boundaries(z):
        return [p for p in z["pi"] if p["band"] and p["band"]%BANDS==0]
    crosses = []
    for a,b in zip(boundaries(base),boundaries(r),strict=True):
        crosses.append(dict(band=b["band"],need=b["need"],head=b["head"],overlap=b["overlap"],
                            first_join_advance=a["joined"]-b["joined"],ack=b["ack"]))
    if (len(crosses)!=3 or r["jobs"]!=base["jobs"] or r["ticks"]!=trial.partition(r["timeline"])["total"]
            or any(c["ack"]!=102 or c["need"]>c["head"] for c in crosses)):
        raise ValueError("rank bridge changed coverage, readiness or timing ledger")
    return dict(baseline=base["ticks"],candidate=r["ticks"],saved=base["ticks"]-r["ticks"],
                saved_terms=terms(base,r),changed_posts=[(x[0],y[0],x[-1]-y[-1])
                   for x,y in zip(base["posts"],r["posts"],strict=True)],
                lost=sorted(carries(base)-carries(r)),added=sorted(carries(r)-carries(base)),
                boundaries=crosses,peak=r["peak"])


def witness(data,chosen=None):
    hosts,media = clocks(data)
    s,h = media[0],hosts["range"]
    i = next(j for j,t in enumerate(data["routes"]) if tuple(t[:2])==WITNESS)
    source = data["routes"][i]
    output = {}
    for name,table in (("retuned",data["retuned"]),("old",data["masks"])):
        original = data["witness"][name]
        cases = {}
        for price,cost in COSTS.items():
            rows = []
            for layer,(*depth,slot) in enumerate(source[2:]):
                d = tuple(depth)
                code = trial.index(d)
                mask = table[code]
                split = trial.idle.phase_cuts(d)[slot]
                args = d,split,mask,h,s
                base = schedule(*args,detail=True)
                frozen = original["layers"][layer]
                if (base["ticks"],mask,slot)!=(frozen["demand_count"],frozen["mask"],frozen["first_demand"]%64):
                    raise ValueError("unable to reconstruct original witness")
                opts = {"all":7,"warm":warm(d)}
                if chosen is not None and name=="retuned":
                    opts["table"] = chosen[code]
                tests = {k:diagnose(base,schedule(*args,replace(cost,mask=m),True))
                         for k,m in opts.items()}
                rows.append(dict(layer=layer,depths=d,mask=mask,slot=slot,tests=tests))
            by_plan = {}
            for plan in opts:
                changes = [row["tests"][plan] for row in rows]
                gain = sum(v["saved"] for v in changes)
                by_plan[plan] = dict(saved=gain,saved_ms=gain*MS,wall_ms=(original["wall"]-gain)*MS,
                    gained=sum(len(r["added"]) for r in changes),
                    lost=sum(len(r["lost"]) for r in changes),
                    crossings=sum(x["overlap"]=="rank" for r in changes for x in r["boundaries"]),
                    terms_ms={k:sum(v["saved_terms"][k] for v in changes)*MS for k in trial.FEATURES})
            cases[price] = dict(summary=by_plan,layers=rows)
        output[name] = cases
    return output


def init(hosts,media):
    global _hosts,_media
    _hosts,_media = hosts,media


def optimize(job):
    d,splits,mask = job
    start = process_time()
    gains = [[] for _ in range(8)]
    runs = 0
    # Pick the worst-case saving over the earlier clocks. The three
    # checks are charged even on a zero entry. Baseline pays none.
    for k,h in _hosts.items():
        if k=="range":
            continue
        for s in _media:
            args = d,-1,mask,h,s
            base = schedule(*args)["ticks"]
            runs += 1
            for cost in COSTS.values():
                for m in range(8):
                    gains[m].append(base-schedule(*args,replace(cost,mask=m))["ticks"])
                    runs += 1
    selected = max(range(8),key=lambda m:(min(gains[m]),sum(gains[m]),-m.bit_count(),-m))
    result = {}
    for split in splits:
        for s in _media:
            args = d,split,mask,_hosts["range"],s
            base = unpack(schedule(*args))
            runs += 1
            for name,cost in COSTS.items():
                options = (7,warm(d),selected)
                priced = {m:unpack(schedule(*args,replace(cost,mask=m))) for m in set(options)}
                runs += len(priced)
                result[split,s.name,name] = (base,*(priced[m] for m in options))
    return d,selected,min(gains[selected]),result,runs,process_time()-start


def aggregate(data,states,values,media,price):
    totals = []
    counters = [Counter() for _ in POLICIES]
    folds = [[] for _ in range(7)]
    for i,token in enumerate(states):
        folds[data["routes"][i][0]].append(i)
        fixed = data["outside"][media][i]+data["half"][media][i]
        items = [values[d][split,media,price] for d,split in token]
        row = []
        for j,policy in enumerate(POLICIES):
            # Same split-table lookup once per layer in all arms.
            row.append(fixed+sum(entry[j][0]+256 for entry in items))
            for f,series in zip(FEATURES,zip(*(entry[j][1:] for entry in items),strict=True),strict=True):
                counters[j][f] += sum(series)
        totals.append(row)
    reference = [x[0] for x in totals]
    expected = data["means"]["range_"+media]
    if abs(mean(reference)*MS-expected)>1e-8:
        raise ValueError("baseline mismatch")
    out = {}
    for j,key in enumerate(POLICIES[1:],start=1):
        row = [x[j] for x in totals]
        cmp = trial.compare(reference,row,folds)
        costs = {k:(counters[0][k]-counters[j][k])*MS/len(totals) for k in trial.FEATURES}
        if abs(sum(costs.values())-cmp["gain_ms"])>1e-8:
            raise ValueError("unbalanced wall")
        cmp.update(terms_ms=costs,counts={k:counters[j][k] for k in FEATURES[len(trial.FEATURES):]},
                   regular_carries_lost=sum(counters[0][k]-counters[j][k] for k in ("first","high")))
        out[key] = cmp
    return dict(control_ms=expected,plans=out,counts=dict(counters[0]),ticks=totals)


def run(data,workers):
    hosts,media = clocks(data)
    states = trial.idle.states(data)
    phases = {d:set() for d in product(range(5),repeat=4)}
    for token in states:
        for d,split in token:
            phases[d].add(split)
    jobs = [(d,tuple(sorted(p)),data["retuned"][trial.index(d)]) for d,p in phases.items()]
    jobs.sort(key=lambda j:-len(j[1]))
    begin = perf_counter()
    if workers == 1:
        init(hosts,media)
        rows = list(map(optimize,jobs))
    else:
        with get_context("fork").Pool(workers,initializer=init,initargs=(hosts,media)) as p:
            rows = p.map(optimize,jobs,chunksize=2)
    elapsed = perf_counter()-begin
    values = {r[0]:r[3] for r in rows}
    masks = [0]*len(rows)
    margins = [0]*len(rows)
    for d,m,margin,*_ in rows:
        masks[trial.index(d)] = m
        margins[trial.index(d)] = margin
    counts = Counter(masks[trial.index(d)] for t in states for d,_ in t)
    packed = [(m<<4)|n for m,n in zip(masks,data["retuned"],strict=True)]
    metrics = dict(tokens=len(states),layers=sum(map(len,states)),layouts=len(rows),
                   tested_states=sum(map(len,phases.values())),evaluations=sum(r[4] for r in rows),
                   seconds=elapsed,cpu_seconds=sum(r[5] for r in rows),workers=workers,
                   used_table_zero=counts[0],training_nonpositive=sum(x<=0 for x in margins))
    results = {}
    for s in media:
        for price in COSTS:
            tag = s.name+"_"+price
            v = results[tag] = aggregate(data,states,values,s.name,price)
            metrics[tag+"_control_ms"] = v["control_ms"]
            for plan,p in v["plans"].items():
                for k in ("gain_ms","mean_ms","losses","worst_ms","best_ms"):
                    metrics[tag+"_"+plan+"_"+k] = p[k]
    return dict(metrics=metrics,host=node(),costs={k:asdict(v) for k,v in COSTS.items()},
                plans=POLICIES,masks=masks,packed=packed,training_margin=margins,
                frequencies=dict(counts),results=results,witness=witness(data,masks))


def evaluate(_,data,args):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--witness",action="store_true")
    opt = parser.parse_args(args)
    if not 1 <= opt.workers <= cpu_count():
        parser.error("invalid parallelism")
    result = witness(data) if opt.witness else run(data,opt.workers)
    print(json.dumps(result,allow_nan=False,indent=2))
