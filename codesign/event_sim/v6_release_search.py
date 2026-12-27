"""Search two-part suffix publications after the router, without seeing any future event.

A cut is a logical K144 endpoint. The total number of commands and the start
phase of every later layer are invariant. Every alternative keeps all byte
ranges, activation order, PI cuts and ring fences. Share a replay across
ring phases only when the same post, if any, straddles entry 63.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import product
import json
from multiprocessing import get_context
from os import cpu_count
from platform import node
from time import perf_counter, process_time

from .v6_prefix_depth import simulate
from .v6_schedule import MS, Service, profiles

CONTROL = (6,6,6)


def inputs(root, *, rescore=False):
    def read(rel):
        return json.loads((root/rel).read_bytes())
    donors = profiles(read("chain-resident-watch-measured/comparison.json"),
                      read("chain-resident-measured/comparison.json"))
    archive = read("console-cycle-20261227/search/decision/impact/histograms.json")
    ids = {p["4"]["fixed8"] for p in archive["index"].values()}
    if len(ids)!=1:
        raise ValueError("expected one common fixed-8 depth-4 histogram")
    hist = archive["histograms"][ids.pop()]
    data = dict(services=[asdict(d) for d in donors],histogram=hist)
    if rescore:
        data["screens"] = [read(f"console-cycle-20261227/search/release/{name}.json")
                           for name in ("search", "flat")]
    return data


def posts(depths, cuts):
    return (10-depths[0],)+tuple(n for d,k in zip(depths[1:],cuts,strict=True)
                                  for n in (k-d,10-k))


def splits(depths, cuts):
    """Constant over phases between post boundaries. End exactly at 64 is free."""
    phase = [-1]*64
    start = 0
    for j,count in enumerate(posts(depths,cuts)):
        if count <= 0:
            raise ValueError("empty release")
        stop = start+count
        phase[65-stop:64-start] = [j]*(count-1)
        start = stop
    return phase


def adjusted(donor, cuts, rate):
    if not rate or cuts==CONTROL:
        return donor
    delta = [0]
    for c in cuts:
        delta.extend((rate*(c-6),rate*(6-c)))
    prices = tuple(a+b for a,b in zip(donor.post,delta,strict=True))
    if min(prices)<=0:
        raise ValueError("invalid publication price")
    return replace(donor,post=prices)


def menu(depths, mode):
    """Include the control first for stable ties."""
    yield CONTROL
    levels = [range(max(5 if mode=="common" else 1,d+1),10) for d in depths[1:]]
    for cuts in product(*levels):
        if cuts!=CONTROL:
            yield cuts


def encode(cuts):
    return 100*cuts[0]+10*cuts[1]+cuts[2]


def solve(args):
    depths, weights, donors, mode, rate = args
    start = process_time()
    phases = sorted(weights)
    baseline = None
    calls = 0
    best = {}
    winner = None
    common = {}
    for count,cuts in enumerate(menu(depths,mode),1):
        where = splits(depths,cuts)
        required = {where[p] for p in phases}
        # A single 350 Count fee only on a split publication. Re-simulate
        # after charging that post because the delay can cross a HEAD poll.
        services = [adjusted(d,cuts,rate) for d in donors]
        result = {j:tuple(simulate(s,depths,cuts=cuts,split=j)["ticks"] for s in services)
                  for j in required}
        calls += len(required)*len(donors)
        values = {p:result[where[p]] for p in phases}
        if baseline is None:
            baseline = values
        change = {p:tuple(a-b for a,b in zip(baseline[p],values[p])) for p in phases}
        score = tuple(sum(weights[p]*change[p][i] for p in phases) for i in range(len(donors)))
        code = encode(cuts)
        if min(cuts)>=5:
            common[code] = score
        # Choose one policy for both donors. Break ties in favor of the
        # weaker donor then keep the original release if still tied.
        rating = (sum(score),min(score))
        if winner is None or rating>winner[0]:
            winner = rating,code,score
        for p,v in change.items():
            key = (sum(v),min(v))
            if p not in best or key>best[p][0]:
                best[p] = key,code,v
    phase_score = tuple(sum(weights[p]*best[p][2][i] for p in phases) for i in range(len(donors)))
    return dict(depths=depths, observations=sum(weights.values()), candidates=count, calls=calls,
                cpu=process_time()-start, common=common, code=winner[1], gain=winner[2],
                baseline=tuple(sum(weights[p]*baseline[p][i] for p in phases) for i in range(len(donors))),
                phase_gain=phase_score,
                phases=[[p,weights[p],best[p][1],*best[p][2]] for p in phases])


def transfer(screen, hist, donors, rate):
    """Change service, keeping the actual set of decisions frozen.

    Table entries depend only on prefix hits known at router and the next
    ring index. Unseen entries retain 666. Both screens used the same routes,
    so this checks price sensitivity, not generalization to new prompts.
    """
    records = {tuple(r["depths"]):r for r in screen["records"]}
    if set(records) != set(hist) or screen["mode"] != "all":
        raise ValueError("incomplete screen")
    stats = {name: Counter() for name in ("constant", "depth", "phase")}

    @lru_cache(None)
    def price(d, code, split):
        cut = tuple(map(int, str(code)))
        return tuple(simulate(adjusted(s, cut, rate), d, cuts=cut, split=split)["ticks"]
                     for s in donors)

    def values(d, p, code):
        return price(d, code, splits(d, tuple(map(int, str(code))))[p])

    for d, weights in hist.items():
        row = records[d]
        phases = {p: (n, code) for p, n, code, *_ in row["phases"]}
        if {p: n for p, (n, _) in phases.items()} != weights:
            raise ValueError("ring weights changed")
        for p, n in weights.items():
            base = values(d, p, 666)
            for name, code in (("constant", screen["metrics"]["common_best"]),
                               ("depth", row["code"]), ("phase", phases[p][1])):
                v = stats[name]
                v["observations"] += n
                v["changed"] += n*(code != 666)
                for s, a, b in zip(donors, base, values(d, p, code), strict=True):
                    v[s.name] += n*(a-b)
                    v["worse_"+s.name] += n*(a < b)
    for name, v in stats.items():
        # A dense table uses a 16-bit packed cut tuple. No table for a literal.
        v["bytes"] = {"constant": 0, "depth": 2*5**4, "phase": 2*5**4*64}[name]
        for s in donors:
            key = {"constant":"common_gain", "depth":"gain", "phase":"phase_gain"}[name]
            ms = v[s.name]*MS/535
            if rate == screen["metrics"]["rate"] and abs(
                    ms-screen["metrics"][key+"_"+s.name]) > 1e-8:
                raise ValueError("replay differs from search")
            v["ms_"+s.name] = ms
            v["break_even_count_"+s.name] = v[s.name]/v["observations"]
    return stats


def evaluate(_, data, args):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--mode",choices=("common","all"),default="all")
    parser.add_argument("--rate",type=int,default=200)
    parser.add_argument("--slice",type=int,nargs=2)
    parser.add_argument("--rescore",action="store_true")
    opt = parser.parse_args(args)
    if not 1<=opt.workers<=cpu_count():
        raise ValueError("invalid worker count")
    donors = []
    for record in data["services"]:
        r = dict(record)
        r["pi"] = {int(k):v for k,v in r["pi"].items()}
        donors.append(Service(**r))
    hist = defaultdict(Counter)
    for *d,p,n in data["histogram"]:
        if not 0<=p<64 or n<=0:
            raise ValueError("invalid phase or weight")
        hist[tuple(d)][p] += n
    if opt.rescore:
        if sum(sum(w.values()) for w in hist.values()) != 535*12:
            raise ValueError("expected full depth-4 replay")
        start = perf_counter()
        profiles = {}
        metrics = {}
        for screen in data["screens"]:
            trained = screen["metrics"]["rate"]
            for rate in (0, 200):
                key = f"from_{trained}_to_{rate}"
                row = transfer(screen, hist, donors, rate)
                profiles[key] = row
                for name, v in row.items():
                    for s in donors:
                        metrics[f"{key}_{name}_ms_{s.name}"] = v["ms_"+s.name]
            for k, v in screen["metrics"].items():
                field = "worker_utilization" if k == "efficiency" else k
                metrics[f"search_{trained}_{field}"] = v
        print(json.dumps(dict(host=node(), wall=perf_counter()-start,
                              profiles=profiles, metrics=metrics), separators=(",",":")))
        return
    keys = sorted(hist,key=lambda d:(-sum(hist[d].values()),d))
    if opt.slice:
        lo,hi = opt.slice
        keys = keys[lo:hi]
    if opt.limit:
        keys = keys[:opt.limit]
    requests = [(d,hist[d],donors,opt.mode,opt.rate) for d in keys]
    start = perf_counter()
    if opt.workers==1:
        stream = map(solve,requests)
        pool = None
    else:
        pool = get_context("fork").Pool(opt.workers)
        stream = pool.imap_unordered(solve,requests)
    common = defaultdict(lambda:[0,0])
    records = []
    curve = []
    try:
        for r in stream:
            for code,v in r.pop("common").items():
                for i,n in enumerate(v):
                    common[code][i] += n
            records.append(r)
            if len(records) in (1,8,32,64,128,256,len(requests)):
                curve.append(dict(done=len(records),wall=perf_counter()-start,
                                  observations=sum(q["observations"] for q in records),
                                  cpu=sum(q["cpu"] for q in records),calls=sum(q["calls"] for q in records)))
    finally:
        if pool:
            pool.close()
            pool.join()
    elapsed = perf_counter()-start
    cpu = sum(r["cpu"] for r in records)
    best = max(common,key=lambda c:(sum(common[c]),min(common[c]),c==666))
    metrics = dict(wall=elapsed,cpu=cpu,workers=opt.workers,efficiency=cpu/opt.workers/elapsed,
                   patterns=len(records),live_bins=sum(len(r["phases"]) for r in records),
                   observations=sum(r["observations"] for r in records),
                   candidates=sum(r["candidates"] for r in records),calls=sum(r["calls"] for r in records),
                   common_best=best,rate=opt.rate)
    for i,donor in enumerate(donors):
        for k in ("baseline","gain","phase_gain"):
            metrics[k+"_"+donor.name] = sum(r[k][i] for r in records)*MS/535
        metrics["common_gain_"+donor.name] = common[best][i]*MS/535
    print(json.dumps(dict(metrics=metrics,host=node(),mode=opt.mode,curve=curve,common=common,
                          units="Scores in Count. Aggregate time and gain metrics in ms per original step (535).",
                          records=sorted(records,key=lambda r:r["depths"])),separators=(",",":")))

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.8
