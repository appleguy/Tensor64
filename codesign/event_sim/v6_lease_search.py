"""Price causal buffer layouts on the fixed v6 route archive.

A table uses only post-router depths, optionally the already-known ring
cursor. Its entries minimize the largest loss relative to the same PI
order over the two media donors and the two host clocks. No subsequent
raw service or next token is visible. Reported speed is simulated.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache, partial
from itertools import product
import json
from math import isclose
from multiprocessing import get_context
from os import cpu_count
from platform import node
from statistics import mean
from time import perf_counter, process_time

from . import v6_pi_queue as queue
from .v6_cart_leases import place
from .v6_pi_lookahead import Policy, simulate
from .v6_release_search import splits, CONTROL
from .v6_schedule import IDLE_COUNT, MS, Service, summarize, LAYERS

CLOCKS = ("services", "host")
SPARES = (0, 1, 2, 3, 4, 6, 8, 10)
FULL = (0, 0, 0, 0)


def inputs(root):
    base = root/"console-cycle-20261227/search/leases"
    data = queue.inputs(root)
    for key in ("routes", "overhead", "control", "exact_adjustment"):
        data[key] = json.loads((base/"prices"/(key+".json")).read_bytes())
    for key in ("live", "permanent", "orders"):
        data[key] = json.loads((base/"landing"/(key+".json")).read_bytes())
    return data


def services(data):
    result = {}
    for group in CLOCKS:
        for row in data[group]:
            s = Service(**row)
            result[group+"_"+s.name] = replace(s, pi={int(k):v for k,v in s.pi.items()})
    return result


@lru_cache(None)
def phase_cuts(d):
    return splits(d, CONTROL)


def landing(d, owners, permanent, order):
    """Temporary slots, ordered from scratch outward. Never use a page
    still held by this rank or a future rank. Prior ranks keep their
    physical lease until the fragment containing the final byte joins.
    """
    if sorted(order) != list(range(8)) or len(owners) != 8 or not 0 <= permanent < 16:
        raise ValueError("invalid post-input list")
    hot = [[None]*n for n in d]
    limits = [8]*4
    for r, n in enumerate(d):
        if permanent >> r & 1:
            if not n:
                raise ValueError("invalid permanent page")
            hot[r][0] = 18+r
    for p, slot in enumerate(order):
        owner = owners[slot]
        if owner == -1:
            continue
        r, j = divmod(owner, 4)
        if not 0 <= r < 4 or j >= d[r] or hot[r][j] is not None:
            raise ValueError("duplicate or invalid landing")
        hot[r][j] = 10+p
        for earlier in range(r+1):
            limits[earlier] = min(p, limits[earlier])
    if any(None in row for row in hot):
        raise ValueError("missing prefix")
    return tuple(limits), tuple(tuple(row) for row in hot)


def layout_menu(d, extra, exhaustive=False):
    """Offsets from the left of the scratch reservation, in aligned pages."""
    hi = tuple(n+k for n,k in zip(d, extra, strict=True))
    yield "same", d
    if exhaustive:
        for c in product(*(range(end+1) for end in hi)):
            if c != d:
                yield "".join(format(i,"x") for i in c), c
        return
    yield "pack", FULL
    yield "right", hi
    yield "zig", (hi[0],0,hi[2],0)
    yield "zag", (0,hi[1],0,hi[3])
    yield "zig_end", (hi[0],0,hi[2],d[3])
    yield "front", (hi[0],0,0,0)
    yield "back", (0,0,hi[2],0)
    yield "middle", (hi[0],hi[1],0,0)
    yield "slide", (hi[0],2*hi[1]//3,hi[2]//3,0)
    yield "rise", (0,hi[1]//3,2*hi[2]//3,hi[3])
    yield "reverse", (hi[0],hi[1]//2,hi[2],hi[3]//2)
    yield "last", (hi[0],hi[1],hi[2],0)


def index(d):
    a,b,c,e = d
    return 125*a+25*b+5*c+e


def decision_key(values, base):
    delta = [a-b for a,b in zip(values,base,strict=True)]
    return max(delta),sum(delta)


def row_price(row, service, fee):
    a = row["stats"]
    return (row["ticks"]+fee, a["exposed"], a.get("idle",0)*IDLE_COUNT,
            a.get("polls",0)*service.poll, row["peak"])


def run_depth(task, *, clocks, flags):
    """Compare only schedules with the same admitted placements and clocks."""
    d, requests, mask = task
    begin = process_time()
    policy = Policy(longer=True, rank_mask=mask, test=flags.test) if flags.table else Policy()
    paid = 256 if flags.table else 0
    names = tuple(clocks)
    results = []
    calls = considered = 0
    cache = {}

    def trials(p, split):
        nonlocal calls
        k = split,p.signature()
        if k not in cache:
            out = []
            for s in clocks.values():
                row = simulate(s,d,policy,placement=p,split=split,redispatch=True)
                out.append(row_price(row,s,paid))
            cache[k] = tuple(out)
            calls += len(out)
        return cache[k]

    for split, configs in requests.items():
        ref = place(d,d,10)
        base = trials(ref,split)
        for name, prices in zip(names,base,strict=True):
            check = simulate(clocks[name],d,policy,split=split,redispatch=True)
            if prices != row_price(check,clocks[name],paid):
                raise ValueError("control clock changed")
        baseline = tuple(v[0] for v in base)
        for key, extra, hot in configs:
            best, winner, chosen, row = (0,0),"control",d,base
            oracle = list(baseline)
            fixed = {}
            seen = {}
            menu = (("same",d),) if flags.range_only else layout_menu(d,extra,flags.all)
            for name,cold in menu:
                if cold in seen:
                    fixed[name] = seen[cold]
                    continue
                considered += 1
                cap = 18 if hot is not None else 10+extra[0]
                spec = place(d,cold,cap,guard=not flags.ack_only,hot=hot)
                rows = trials(spec,split)
                if flags.range_only:
                    explicit = place(d,d,cap,guard="range",hot=hot)
                    if rows != trials(explicit,split):
                        raise ValueError("explicit K144 HEAD thresholds changed dispatch")
                times = tuple(r[0] for r in rows)
                if not flags.all:
                    fixed[name] = seen[cold] = times
                cost = decision_key(times,baseline)
                if cost < best or flags.range_only:
                    best,winner,chosen,row = cost,name,cold,rows
                for i,v in enumerate(times):
                    oracle[i] = min(oracle[i],v)
            results.append((key,split,base,row,winner,chosen,tuple(oracle),fixed))
        # Different split positions change a publication clock.
        cache.clear()
    return d,results,calls,considered,process_time()-begin


def jobs(data, opt):
    """Observations with the same state may share a simulation. Never
    identify states on a summary like total free bytes or hit count.
    """
    requests = defaultdict(lambda: defaultdict(dict))
    history = {}
    for tag in opt.layouts:
        temp = tag in ("ahead","reverse","shared","layer")
        spare = 0 if temp else int(tag)
        traces = data["routes"][str(spare)]
        trial = []
        for token, (f,t,*layers) in enumerate(traces):
            if len(layers) != LAYERS:
                raise ValueError("incomplete route")
            if temp:
                uses, pins = data["live"][token], data["permanent"][token]
                if uses[:2] != [f,t] or pins[:2] != [f,t]:
                    raise ValueError("misaligned temporary ownership")
            rows = []
            for layer,(*values,phase) in enumerate(layers):
                d = tuple(values)
                split = phase_cuts(d)[phase]
                hot = None
                extra = (spare,)*4
                if temp:
                    if tag in ("ahead","reverse"):
                        order = range(8) if tag == "ahead" else range(7,-1,-1)
                    else:
                        trained = data["orders"][f]
                        if trained["fold"] != f:
                            raise ValueError("wrong held-out prompt")
                        table = trained["shared"] if tag == "shared" else trained["layer"][layer]
                        order = table["order"]
                    extra,hot = landing(d,uses[2+layer],pins[2+layer],order)
                block = requests[d][split]
                key = (extra,hot)
                item = block.setdefault(key,len(block))
                rows.append((d,split,item))
            trial.append(rows)
        history[tag] = trial
    tasks = [(d, {s: [(i,*k) for k,i in variants.items()] for s,variants in splits_.items()},
              data["masks"][index(d)]) for d,splits_ in requests.items()]
    tasks.sort(key=lambda t:-sum(len(v) for v in t[1].values()))
    return tasks,history


def compare(reference, row, folds):
    gains = [(a-b)*MS for a,b in zip(reference,row,strict=True)]
    return dict(mean_ms=mean(row)*MS, p95_ms=summarize(row)["p95"]*MS,
                gain_ms=mean(gains), losses=sum(v<0 for v in gains),
                ties=gains.count(0), worst_ms=min(gains), best_ms=max(gains),
                p05_ms=-summarize([-v for v in gains])["p95"],
                per_fold_ms=[mean(gains[k] for k in group) for group in folds])


def aggregate(data, history, solved, names, opt):
    """Charge selector work even when the table leaves the control unchanged."""
    baseline = {}
    result, outputs = {}, {}
    fee = opt.fee
    for tag, trace in history.items():
        spare = tag if tag.isnumeric() else "0"
        folds = defaultdict(list)
        labels = Counter()
        sums = [defaultdict(list) for _ in names]
        peaks = 0
        for t,steps in enumerate(trace):
            f = data["routes"][spare][t][0]
            folds[f].append(t)
            entries = [solved[key] for key in steps]
            labels.update(row[2] for row in entries)
            for j,s in enumerate(names):
                donor = s.split("_")[1]
                outside = data["overhead"][spare][donor][t]
                gauge = data["exact_adjustment"][donor][t]
                a = outside+sum(r[0][j][0] for r in entries)
                if s.startswith("services_") and not opt.table and a != data["control"][spare][donor][t]:
                    raise ValueError(f"control wall changed for {tag}/{s}/{t}")
                b = outside+sum(r[1][j][0]+fee for r in entries)
                totals = sums[j]
                totals["base"].append(a+gauge)
                totals["wall"].append(b+gauge)
                totals["oracle"].append(outside+gauge+sum(r[4][j] for r in entries))
                peaks = max(peaks,max(r[1][j][4] for r in entries))
                for column, name in enumerate(("pi", "idle", "poll"),1):
                    totals[name].append(sum(r[0][j][column]-r[1][j][column] for r in entries))
                for label in entries[0][5]:
                    totals["static_"+label].append(outside+gauge+sum(r[5][label][j] for r in entries))
        summary = result[tag] = dict(choices=labels,peak_jobs=peaks,clocks={})
        outputs[tag] = {}
        for name, v in zip(names,sums,strict=True):
            ref = baseline.setdefault(name,v["base"])
            item = compare(ref,v["wall"],list(folds.values()))
            item.update(same_capacity_gain_ms=(mean(v["base"])-mean(v["wall"]))*MS,
                        oracle_gain_ms=(mean(ref)-mean(v["oracle"]))*MS,
                        control_ms=mean(v["base"])*MS,
                        components_ms={k:mean(v[k])*MS for k in ("pi","idle","poll")},
                        fixed_gain_ms={k[7:]:(mean(ref)-mean(x))*MS for k,x in v.items()
                                       if k.startswith("static_")})
            summary["clocks"][name] = item
            if opt.steps:
                outputs[tag][name] = dict(wall=v["wall"],control=v["base"])
    return result,outputs


def evaluate(_, data, args):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--layouts",default="0,1,2,3,4,6,8,10")
    p.add_argument("--ack-only",action="store_true",help="allow earlier TAIL after all overlapping readers join")
    p.add_argument("--range-only",action="store_true",help="apply matching HEAD thresholds unconditionally, no lookup")
    p.add_argument("--table",action="store_true",help="use previously frozen longer-first rank table")
    p.add_argument("--test", type=int,default=128)
    p.add_argument("--fee", type=int,default=256)
    p.add_argument("--all",action="store_true",help="enumerate every feasible aligned rank start")
    p.add_argument("--steps",action="store_true")
    p.add_argument("--pilot",type=int,help="profile only the first N states")
    opt = p.parse_args(args)
    opt.layouts = opt.layouts.split(",")
    if opt.range_only:
        if opt.layouts != ["0"] or opt.all:
            raise ValueError("range-only requires --layouts 0 with fixed addresses")
        opt.fee = 0
        opt.ack_only = True
    legal = {str(n) for n in SPARES} | {"ahead","reverse","shared","layer"}
    if (opt.layouts[0] != "0" or not set(opt.layouts) <= legal or
            not 1 <= opt.workers <= cpu_count() or min(opt.test,opt.fee) < 0):
        raise ValueError("include the zero-spare control first and use legal budgets")
    before = perf_counter()
    clocks = services(data)
    tasks,history = jobs(data,opt)
    if opt.pilot:
        tasks = tasks[:opt.pilot]
    run = partial(run_depth,clocks=clocks,flags=opt)
    start = perf_counter()
    if opt.workers == 1:
        records = list(map(run,tasks))
    else:
        with get_context("fork").Pool(opt.workers) as pool:
            records = pool.map(run,tasks,chunksize=1)
    end = perf_counter()
    solved = {}
    for d,results,*_ in records:
        for key,split,*values in results:
            solved[d,split,key] = values
    cpu = sum(r[4] for r in records)
    met = dict(states=len(solved),patterns=len(records),trials=sum(r[2] for r in records),
               placements=sum(r[3] for r in records),workers=opt.workers,seconds=end-start,
               setup=start-before,cpu=cpu,utilization=cpu/((end-start)*opt.workers))
    out = dict(metrics=met,host=node(),arguments=args)
    if not opt.pilot:
        summary,steps = aggregate(data,history,solved,list(clocks),opt)
        met["aggregate"] = perf_counter()-end
        met["positions"] = len(history["0"])
        out.update(summary=summary,steps=steps)
        if all(k.isnumeric() for k in opt.layouts):
            # Build the causal lookup from the actual state mapping, never
            # from an implicit order of cases in the workers' local caches.
            out["selection"] = {tag:sorted({(index(d),s,solved[d,s,k][2],solved[d,s,k][3])
                                            for trial in rows for d,s,k in trial})
                                for tag,rows in history.items()}
    print(json.dumps(out,separators=(",",":"),allow_nan=False))


def report(root):
    """Reconcile phase accounting and compare the constant schedule to search."""
    tests = ("pilot","guarded","ack","edge","rank","fixed_grid","tight","range_plain","range")
    runs = {tag:json.loads((root/(tag+".json")).read_bytes()) for tag in tests}
    def reading(tag,clock,layout="0"):
        return runs[tag]["summary"][layout]["clocks"][clock]
    def saved(tag,clock):
        row = runs[tag]["steps"]["0"][clock]
        return [(a-b)*MS for a,b in zip(row["control"],row["wall"],strict=True)]
    metrics = dict(trials=sum(t["metrics"]["trials"] for t in runs.values()),
                   placements=runs["tight"]["metrics"]["placements"],
                   search_seconds=runs["tight"]["metrics"]["seconds"],
                   cores_used=runs["tight"]["metrics"]["workers"])
    for clock in runs["range"]["summary"]["0"]["clocks"]:
        for arm,table in (("range","rank"),("range_plain","ack")):
            row = reading(arm,clock)
            if (not isclose(row["gain_ms"],reading(table,clock)["fixed_gain_ms"]["same"],abs_tol=1e-9)
                    or not isclose(row["gain_ms"],sum(row["components_ms"].values()),abs_tol=1e-9)
                    or not isclose(row["gain_ms"],mean(saved(arm,clock)),abs_tol=1e-9)):
                raise ValueError("matched publication or phase accounting mismatch")
            metrics[arm+"_"+clock+"_ms"] = row["gain_ms"]
            metrics[arm+"_"+clock+"_losses"] = row["losses"]
        if any(runs[tag]["steps"]["0"][clock]["control"] != runs["range"]["steps"]["0"][clock]["control"]
               for tag in ("fixed_grid","tight","rank")):
            raise ValueError("different transfer order or baseline")
        metrics["original_grid_ceiling_"+clock] = reading("fixed_grid",clock)["oracle_gain_ms"]
        metrics["early_grid_ceiling_"+clock] = reading("tight",clock)["oracle_gain_ms"]
        metrics["temp_order_"+clock] = reading("rank",clock,"ahead")["gain_ms"]
        metrics["double_buffer_"+clock] = reading("rank",clock,"10")["gain_ms"]
    return metrics


if __name__ == "__main__":
    from pathlib import Path
    parser = ArgumentParser(description="Summarize the v6 lease study files")
    parser.add_argument("root",type=Path)
    print(json.dumps(report(parser.parse_args().root),allow_nan=False,indent=2))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.19
