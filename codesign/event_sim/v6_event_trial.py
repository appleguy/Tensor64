"""Validate host operation prices and search PI choices at fixed addresses."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from multiprocessing import get_context
from os import cpu_count
from platform import node
from statistics import mean
from time import perf_counter, process_time

from . import v6_idle as idle
from .v6_event_cost import fit, observations
from .v6_cart_leases import place
from .v6_lease_search import index, compare
from .v6_pi_lookahead import simulate, Policy
from .v6_schedule import MS, summarize


SOURCES = ("rank","depth","order","choice","range")
METHODS = ("prior","pooled","layout","slope","same","local_slope")
FEATURES = ("host_gap","publish","read_cost","work","exposed","idle_wait","gate_cost")


def inputs(root):
    base = root/"console-cycle-20261227"
    ledger = {}
    for name,path in zip(SOURCES,("v6/rank","search/depth/bench","search/lookahead/bench",
                                  "search/lookahead/rank-choice","search/leases/bench"),strict=True):
        raw = json.loads((base/path/"measured/comparison.json").read_bytes())
        if raw["mode"]!="image_c" or not raw["timing_usable"]:
            raise ValueError("invalid event source")
        ledger[name] = [observations(c) for c in raw["cases"]]
    old = json.loads((base/"search/idle/evidence.json").read_bytes())
    watch = json.loads((base/"v6/rank-watch/measured/comparison.json").read_bytes())
    if watch["mode"]!="image_c" or not watch["timing_usable"] or len(watch["cases"])!=20:
        raise ValueError("incomplete rank-watch series")
    # The name late refers to hot rank B, not longer-first PI.
    controls = [dict(c,mask=0) for c in idle.samples(watch["cases"],"watch")]
    return dict(idle.inputs(root),ledger=ledger,watch=controls,
                reference={k:old[k]["errors"] for k in ("phase","retry")})


def hold(depths, source):
    d = tuple(depths)
    # For cross-layout pairs, omit both competing layouts from training.
    if source=="depth" and sum(depths) in (5,6):
        return {x for x in ((2,3,0,0),(3,2,0,0),(3,3,0,0),(4,2,0,0)) if sum(x)==sum(d)}
    return {d}


def train(data, source, omitted, method):
    previous = SOURCES[SOURCES.index(source)-1]
    if method in ("same","local_slope"):
        scope = [source]
    elif method=="pooled":
        scope = SOURCES[:SOURCES.index(source)]
    else:
        scope = [previous]
    controls = [r for g in scope for r in data["ledger"][g] if tuple(r["depths"]) not in omitted]
    if not controls:
        raise ValueError("no independent donor")
    return fit(controls,by_size=method!="layout",continuous=method.endswith("slope"))


def task(d,mask,guard,split=-1):
    return dict(depths=d,policy=Policy(longer=True,rank_mask=mask),split=split,
                placement=place(d,d,10,guard=guard), redispatch=True)


def assess(data, method):
    results = {}
    for source, targets in data["target"].items():
        rows,clocks = [],{}
        for i,t in enumerate(targets):
            key = frozenset(hold(t["depths"],source))
            if key not in clocks:
                clocks[key] = train(data,source,key,method)
            timing = clocks[key]
            s,_ = idle.prices(data["donors"][i//6],"phase")
            spec = task(tuple(t["depths"]),t["mask"],"range" if t["release"] else True)
            r = simulate(s,**spec,timing=timing,detail=True)
            fast = simulate(s,**spec,timing=timing,detail=True,fast_idle=True)
            if r != fast:
                raise ValueError("different guest ordering under retry batching")
            carried = [p["band"] for p in r["pi"] if p["overlap"]!="sync"]
            posts = [x[0] for x in r["posts"]]
            rows.append(dict(name=t["name"],donors=timing.donors,concurrent=timing.count_per_byte,
                             predicted=r["ticks"],measured=t["wall"],error=r["ticks"]-t["wall"],
                             retries=r["stats"].get("idle",0),observed_retries=t["retry"]["waits"],
                             changed=sorted(set(carried)^set(t["carried"])),posts=posts,
                             observed_posts=t["posts"],ledger={k:r["stats"].get(k,0) for k in FEATURES}))
        pairs = []
        for a,b in idle.PAIRS[source]:
            u,v = rows[a],rows[b]
            if u["donors"]!=v["donors"]:
                raise ValueError("unequal training evidence for a comparison")
            pred = u["predicted"]-v["predicted"]
            obs = u["measured"]-v["measured"]
            pairs.append(dict(a=u["name"],b=v["name"],predicted=pred,measured=obs,
                              error=pred-obs,correct=pred*obs>0))
        results[source] = dict(rows=rows,pairs=pairs)
    return results


def choose(costs, old):
    """Maximize the worst improvement over the old mask. Keep ties simple."""
    def key(mask):
        diffs = [a-b for a,b in zip(costs[old],costs[mask],strict=True)]
        return min(diffs), sum(diffs), mask==old, -mask.bit_count(), -mask
    return max(range(16),key=key)


def partition(events):
    """Split active and gap time using equal endpoints on both clocks."""
    spent = Counter()
    gaps = Counter()
    previous = "begin"
    for kind,key,gap,cost in events:
        gaps[previous+"/"+kind] += gap
        spent["idle_wait" if kind=="idle" else "host_gap"] += gap
        if kind in ("idle","read_join","read_consume","read_pi"):
            spent["read_cost"] += cost
        elif kind=="carry":
            spent["work"] += key[4]
            spent["exposed"] += cost-key[4]
        else:
            label = dict(consume="work",post="publish",sync="exposed",gate="gate_cost")
            if cost:
                spent[label[kind]] += cost
        previous = kind
    return dict(spent=spent,gaps=gaps,total=spent.total())


def anchor(events, release, band):
    """From end of a publication to start of HEAD after a specific carry."""
    start = next(i for i,(k,m,*_) in enumerate(events) if k=="post" and m[0]==release)
    end = next(i for i,(k,m,*_) in enumerate(events) if k=="carry" and m[0]+1==band)
    if end<=start or events[end+1][0]!="read_join":
        raise ValueError("missing carry poll")
    rows = [("post",(),0,0), *events[start+1:end+1], ("read_join",(),events[end+1][2],0)]
    r = partition(rows)
    r["post_end"] = partition(events[:start+1])["total"]
    r["read_lo"] = r["post_end"]+r["total"]
    return r


def compare_anchor(data):
    checks = {}
    for i in (4,7):
        row = data["target"]["range"][i]
        d = tuple(row["depths"])
        actual = data["ledger"]["range"][i]
        s,_ = idle.prices(data["donors"][i//6],"phase")
        clock = train(data,"range",{d},"slope")
        out = simulate(s,**task(d,row["mask"],True),timing=clock,detail=True)
        if partition(out["timeline"])["total"]!=out["ticks"]:
            raise ValueError("misaligned host timeline")
        a = anchor(actual["rows"],1,46)
        b = anchor(out["timeline"],1,46)
        delta = {k:b["spent"][k]-a["spent"][k] for k in FEATURES}
        if sum(delta.values())!=b["total"]-a["total"]:
            raise ValueError("unassigned interval")
        checks[row["name"]] = dict(actual=a,model=b,delta=delta)
    return checks


def rank_transfer(data):
    """Another archived binary, two mirrored blocks. All use low-first PI.

    Exclude every watch depth from the separate depth donor. Evaluate
    same-page-count arrangements, not trivial differences in total work.
    """
    layouts = {tuple(c["depths"]) for c in data["watch"]}
    donors = [c for c in data["ledger"]["depth"] if tuple(c["depths"]) not in layouts]
    timing = fit(donors,continuous=True)
    summary = {}
    for version in ("phase","slope"):
        rows = []
        for i,t in enumerate(data["watch"]):
            s,_ = idle.prices(data["donors"][i%10//5],"phase")
            spec = task(tuple(t["depths"]),0,True)
            sim = simulate(s,**spec,timing=timing if version=="slope" else None,detail=True)
            predicted = sim["ticks"]
            carries = {p["band"] for p in sim["pi"] if p["overlap"]!="sync"}
            rows.append(dict(name=t["name"],measured=t["wall"],predicted=predicted,
                             error=predicted-t["wall"], retries=sim["stats"].get("idle",0),
                             observed_retries=t["retry"]["waits"],observed_posts=t["posts"],
                             posts=[p[0] for p in sim["posts"]],changed=sorted(carries^set(t["carried"]))))
        pairs = []
        for base in (0,10):
            for p,q in ((1,2),(1,3),(2,3),(8,7),(8,6),(7,6)):
                a,b = rows[base+p],rows[base+q]
                model = a["predicted"]-b["predicted"]
                obs = a["measured"]-b["measured"]
                pairs.append(dict(a=a["name"],b=b["name"],predicted=model,measured=obs,
                                  error=model-obs,correct=model*obs>0))
        result = dict(rows=rows,pairs=pairs)
        summary[version] = dict(result,errors=idle.errors({"watch":result})["all"])
    return dict(summary,donors=timing.donors)


_CLOCKS = {}


def _init(clocks):
    global _CLOCKS
    _CLOCKS = clocks


def sweep(job):
    d,old,splits = job
    start = process_time()
    count = 0
    def one(mask,guard,split,profiles):
        nonlocal count
        spec = task(d,mask,guard,split)
        values = []
        for s,timing in profiles:
            r = simulate(s,timing=timing,**spec)
            values.append([r["ticks"],*(r["stats"].get(k,0) for k in FEATURES)])
            count += 1
        return values
    # All 625 entries are chosen without the token routes or test clock.
    # Use the same ten scratch pages and known depths. Rank choice is made
    # once per layer and before the observed post-router schedule begins.
    trained = [x for name,x in _CLOCKS.items() if not name.startswith("range_")]
    costs = [[v[0] for v in one(m,"range",-1,trained)] for m in range(16)]
    best = choose(costs,old)
    margin = min(a-b for a,b in zip(costs[old],costs[best],strict=True))
    observed = {}
    for split in splits:
        memo = {}
        for guard,mask in {(True,old),("range",0),("range",old),("range",best)}:
            memo[guard,mask] = one(mask,guard,split,_CLOCKS.values())
        observed[split] = [memo[True,old],memo["range",0],memo["range",old],memo["range",best]]
    return d, best, margin, observed, count, process_time()-start


def route_report(rows, scores, data, clocks, masks):
    summary = {}
    folds = [[i for i,row in enumerate(data["routes"]) if row[0]==fold] for fold in range(7)]
    changes = Counter()
    for token in rows:
        for d,_ in token:
            changes[data["masks"][index(d)],masks[index(d)]] += 1
    # Retain the link between the offline table and an actual witness.
    # Selection above did not consult frequencies or held-out host prices.
    counts = Counter(t for token in rows for t in token)
    witness = {}
    for i,token in enumerate(rows):
        for layer,(d,split) in enumerate(token):
            witness.setdefault(d, [*data["routes"][i][:2],layer,split])
    layouts = []
    for d in witness:
        code = index(d)
        old, new = data["masks"][code],masks[code]
        if old==new:
            continue
        gain = {name:sum((cost[2][j][0]-cost[3][j][0])*counts[d,split]
                         for split,cost in scores[d].items())*MS/len(rows)
                for j,name in enumerate(clocks)}
        layouts.append(dict(code=code,depths=d,old=old,new=new,witness=witness[d],
                            uses=sum(counts[d,s] for s in scores[d]),contribution_ms=gain))
    for j,name in enumerate(clocks):
        donor = clocks[name][0].name
        walls = ([],[],[],[])
        mean_ledger = [Counter() for _ in walls]
        fees = (256,0,256,256)
        for i,token in enumerate(rows):
            fixed = data["outside"][donor][i]+data["half"][donor][i]
            for which,wall in enumerate(walls):
                samples = [scores[d][split][which][j] for d,split in token]
                wall.append(fixed+sum(x[0]+fees[which] for x in samples))
                for k,v in zip(FEATURES,zip(*(x[1:] for x in samples)),strict=True):
                    mean_ledger[which][k] += sum(v)
        a,b,c,e = walls
        summaries = summary[name] = dict(
            old_guard_ms=mean(a)*MS,ordinary_range_ms=mean(b)*MS,
            range_gain=compare(a,c,folds),order_gain=compare(b,c,folds),
            retune_gain=compare(c,e,folds),new_vs_low=compare(b,e,folds),
            new_control_p95_ms=summarize(e)["p95"]*MS)
        for key,u,v in (("release",0,2),("mask",2,3)):
            sums = summaries[key+"_terms_ms"] = {k:(mean_ledger[u][k]-mean_ledger[v][k])*MS/len(rows)
                                                    for k in FEATURES}
            if abs(sum(sums.values())-(mean(walls[u])-mean(walls[v]))*MS) > 1e-7:
                raise ValueError("unbalanced operation ledger")
    if any(abs(sum(x["contribution_ms"][k] for x in layouts)-v["retune_gain"]["gain_ms"])>1e-7
           for k,v in summary.items()):
        raise ValueError("layout contributions do not reconcile")
    return dict(summary=summary,changed_layers=sum(n for (i,j),n in changes.items() if i!=j),
                layouts=sorted(layouts,key=lambda r:(-r["uses"],r["code"])),
                transitions=sorted([i,j,n] for (i,j),n in changes.items()))


def search(data,opts):
    profiles = [idle.prices(d,"phase")[0] for d in data["donors"]]
    clocks = {}
    for group in ("depth","order","choice","range"):
        timing = fit(data["ledger"][group],continuous=True)
        for s in profiles:
            clocks[group+"_"+s.name] = s,timing
    rows = idle.states(data)
    phases = {d:set() for d in product(range(5),repeat=4)}
    for t in rows:
        for d,split in t:
            phases[d].add(split)
    jobs = [(d,data["masks"][index(d)],tuple(sorted(splits))) for d,splits in phases.items()]
    jobs.sort(key=lambda j:-len(j[-1]))
    if opts.pilot:
        jobs = jobs[:opts.pilot]
    t0 = perf_counter()
    if opts.workers==1:
        _init(clocks)
        results = list(map(sweep,jobs))
    else:
        with get_context("fork").Pool(opts.workers,initializer=_init,initargs=(clocks,)) as pool:
            results = pool.map(sweep,jobs,chunksize=1)
    elapsed = perf_counter()-t0
    cost = sum(x[-1] for x in results)
    metrics = dict(geometry=len(results),variants=16*len(results),workers=opts.workers,
                   calls=sum(x[-2] for x in results),cpu=cost,elapsed=elapsed,
                   utilization=cost/elapsed/opts.workers)
    if opts.pilot:
        return dict(metrics=metrics)
    ordered = sorted(results)
    masks = [r[1] for r in ordered]
    if any(index(r[0])!=i or r[2]<0 for i,r in enumerate(ordered)):
        raise ValueError("unmatched or dominated table entry")
    metrics["changed_codes"] = sum(i!=j for i,j in zip(masks,data["masks"],strict=True))
    metrics["strict_codes"] = sum(m>0 for d,i,m,*_ in ordered)
    output = route_report(rows,{r[0]:r[3] for r in ordered},data,clocks,masks)
    metrics["changed_uses"] = output["changed_layers"]
    for name,info in output["summary"].items():
        for field in ("range_gain","order_gain","retune_gain","new_vs_low"):
            for k in ("gain_ms","losses"):
                metrics[name+"_"+field+"_"+k] = info[field][k]
    return dict(output,metrics=metrics,masks=masks,
                coefficient={k:t.count_per_byte for k,(s,t) in clocks.items()})


def evaluate(_,data,args):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--search", action="store_true")
    p.add_argument("--pilot", type=int)
    p.add_argument("--workers", type=int, default=1)
    o = p.parse_args(args)
    if not 1<=o.workers<=cpu_count() or (o.pilot is not None and not 1<=o.pilot<=625):
        raise ValueError("invalid sweep sizes")
    if o.search or o.pilot:
        print(json.dumps(dict(host=node(),args=args,**search(data,o)),indent=2,allow_nan=False))
        return
    results = dict(host=node(),reference=data["reference"],anchors=compare_anchor(data),
                   watch=rank_transfer(data))
    metrics={}
    for method in METHODS:
        tests = assess(data,method)
        errors = idle.errors(tests)
        results[method] = dict(tests=tests,errors=errors)
        for source,row in errors.items():
            for k in ("pair_mae","wall_mae","posts","changed","correct","retry_mae"):
                metrics[f"{method}_{source}_{k}"] = row[k]
    for version in ("slope","phase"):
        for k,v in results["watch"][version]["errors"].items():
            metrics[f"watch_{version}_{k}"] = v
    results["metrics"] = metrics
    print(json.dumps(results,indent=2,allow_nan=False))
