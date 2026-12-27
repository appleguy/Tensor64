"""Fit the cost of dropping tail pages, then replay decisions made on past polls.

The deployed rule has two cumulative Count thresholds and three small counters.
It never sees the route outcome, an SD trace, or this window's state before
choosing the issue limit. All variants reserve 69 permanent and eight temporary
pages. Comparisons are retrospective on the existing autoregressive histories.
"""
import argparse
from collections import Counter
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter, process_time

from . import v6_depth_value as value
from . import v6_discovery as d
from . import v6_feedback as fb
from .buffer_feedback import Budget, Price
from .v6_prefetch import resolve
from .v6_schedule import MS, LAYERS, summarize

# Deliberately above the observed cost of ready4. No measurement of this
# decision is assumed. Include the same charge on misses and hits.
FEE = 200
DEFAULT = "cost1_p4_s1"
MENUS = {f"cost{rate}_p{p}_s{s}": (multiplier,p,s)
         for (rate,multiplier),p,s in product((("half",1),("1",2),("2",4)), (1,2,3,4,6,8), (1,2,"2r"))}
CONTROLS = ("fixed8","ready4")
ROUNDED = "integer"
BENCH = Price(8,(0,65536,147456),4,2,retry_once=True)


def inputs(root):
    score = root / "console-cycle-20261227/search/controller/measured/score.json"
    return dict(**d.inputs(root),score=json.loads(score.read_bytes()))


def fit(model, hold, pins):
    """Compressed opportunity counts on the six other prompts only.

    Each training slate comes from a table fitted without the prompt being
    scored or the outer fold. Charge the change in demand and refund only
    per-slot host work. Ring wraps and timing are repriced at replay.
    """
    groups = Counter()
    static = [{k for k in range(24) if mask>>k&1} for mask in pins]
    for j in range(len(model.prompts)):
        if j == hold:
            continue
        for step in model.fold(j,pins,exclude=hold)["steps"]:
            for fixed,row in zip(static,step["layers"],strict=True):
                slate = [divmod(a,2) for a in row["slates"]["table128"]]
                if len(slate) != 8:
                    raise ValueError("incomplete slate")
                groups[tuple(resolve(slate[:n],fixed,row["keys"])[0]
                             for n in (8,7,6))] += 1
    return groups


def charges(hist, costs):
    """Quantize cumulative net benefits of the last one and two requests."""
    menu = costs["prefix"]
    host = costs["host"]["table128"]
    total = sum(hist.values())
    if not total:
        raise ValueError("empty price sample")
    result = [0]
    for j in (1,2):
        value_sum = sum(freq*(menu[k[j]]-menu[k[0]]) for k,freq in hist.items())
        avg = (value_sum+total//2)//total - (host[8]-host[8-j])
        result.append(max(result[-1], avg))
    return tuple(result)


def policy(spec, cost):
    twice, probe, patience = spec
    return Price(8,tuple((c*twice+1)//2 for c in cost),probe,
                 2 if patience=="2r" else patience, retry_once=patience=="2r")


def select(pricer, modes, prices, *, layers=LAYERS):
    """Causal policy over a sequence with exogenous changes in service."""
    if len(modes)%layers:
        raise ValueError("partial step")
    state = Budget(pricer.capacity)
    choices = []
    # Memoize the pure integer transition only. No cost credit for doing so.
    lookup = {}
    for index,m in enumerate(modes):
        n = state.count
        choices.append(n)
        w = prices[m]["windows"][index%layers][n]
        if w is None:
            raise ValueError("policy used an unobserved depth")
        key = state, w["ready"], w["drain"]
        if key not in lookup:
            lookup[key] = pricer.after(*key)
        state = lookup[key]
    return tuple(tuple(choices[j:j+layers]) for j in range(0,len(modes),layers))


def scenarios(models, profile, service, prompt, blocks):
    for src,model in models.items():
        prices = [model.costs(profile+t) for t in d.STRESS]
        for test in fb.PATTERNS:
            yield src+"/"+test, prices, fb.trace(test,prompt.hold,prompt.count)
    # Recorded sequences provide per-source duration samples. Apply the
    # same horizon and service to every policy. A new choice is a replay,
    # not a physical result from the previously measured controller.
    route = models["r"].costs(profile)["attention"]
    modes = tuple(int(value.PATTERNS[k%8]=="c") for k in range(prompt.count*LAYERS))
    for a,b in value.PAIR:
        samples = value.sampled_media(blocks,a,b)
        for horizon in (value.OBSERVE, None):
            prices = [value.mixed(route,service,samples[key],horizon) for key in "jc"]
            yield f"block{a}/"+("short" if horizon else "normal"), prices, modes


def price_case(prompt, modes, prices, cost, names, ready_fee, fee):
    """All controller choices pay exact demand, host work and publication wraps."""
    rows = {}
    windows = [p["windows"] for p in prices]
    grouped = {}
    for name in names:
        if name in CONTROLS:
            selected = fb.actions(fb.POLICIES[name],modes,windows)
            decision = ready_fee if name == "ready4" else 0
        else:
            pricer = BENCH if name==ROUNDED else policy(MENUS[name],cost)
            selected = select(pricer,modes,prices)
            decision = fee
        grouped.setdefault((selected,decision),[]).append(name)
    for (selected,decision),labels in grouped.items():
        entries = []
        for k,mode in enumerate(modes):
            j,i = divmod(k,LAYERS)
            n = selected[j][i]
            body = prices[mode]["body"][i]
            entries.append((n,body[8],body[n],decision))
        results,wraps = prompt.price(selected,entries)
        product_row = dict(gains=[r["net"] for r in results],
                           fixed=[r["fixed"] for r in results], wraps=wraps,
                           totals={k:sum(r[k] for r in results) for k in
                            ("skipped8","skipped_more","useful8","useful_more",*value.COLUMNS[:-1])})
        rows.update(dict.fromkeys(labels,product_row))
    return rows


def worker(hold):
    models,refs,profiles,blocks,ready_fee,names,fee = _shared
    model = models["r"]
    start, cpu = perf_counter(),process_time()
    pins,_ = d.control(model,hold,value.POOL,8)
    hist = fit(model,hold,pins)
    fitted = perf_counter()
    data = {}
    for profile in profiles:
        p = value.Prompt(model,hold,profile,refs[value.POOL][profile][hold])
        if p.fold["pins"] != pins or p.base["rdram"]+16 > 8<<20:
            raise ValueError("controller layout mismatch")
        cost = charges(hist,p.normal)
        cases = {test:price_case(p,modes,prices,cost,names,ready_fee,fee)
                 for test,prices,modes in scenarios(models,profile,model.services[profile],p,blocks)}
        data[profile] = dict(cases=cases, unique=len(p.cache), charges=cost,
                             train_windows=sum(hist.values()),steps=p.count)
    return dict(data=data,elapsed=perf_counter()-start,cpu=process_time()-cpu,fit=fitted-start)


def combine(parts):
    steps = sum(len(row["gains"]) for row in parts)
    fixed = [t for row in parts for t in row["fixed"]]
    gains = [t for row in parts for t in row["gains"]]
    elapsed = [MS*(t-v) for t,v in zip(fixed,gains,strict=True)]
    aggregated = {k:sum(row["totals"][k] for row in parts) for k in parts[0]["totals"]}
    skipped = aggregated["skipped8"] + aggregated["skipped_more"]
    useful = aggregated["useful8"] + aggregated["useful_more"]
    return dict(gain=mean(gains)*MS, elapsed=summarize(elapsed),
                worse=sum(t<0 for t in gains), skipped=skipped, useful=useful,
                foregone=(aggregated["demand8"]+aggregated["deeper"])*MS/steps,
                wait_saved=aggregated["transport"]*MS/steps,
                host_saved=aggregated["host"]*MS/steps,
                wrap_saved=aggregated["ring"]*MS/steps,
                wraps=sum(row["wraps"] for row in parts),
                fee=aggregated["decision"]*MS/steps,
                per_prompt=[mean(row["gains"])*MS for row in parts])


def report(results, profiles, names):
    cases,training = {},{}
    for profile in profiles:
        parts = [row["data"][profile] for row in results]
        training[profile] = [{k:v for k,v in part.items() if k!="cases"} for part in parts]
        if sum(p["steps"] for p in parts) != 535:
            raise ValueError("not the reference replay")
        for test in parts[0]["cases"]:
            label = profile+"/"+test
            rows = {name:combine([p["cases"][test][name] for p in parts]) for name in names}
            best = max(row["gain"] for row in rows.values())
            for row in rows.values():
                row["regret"] = best-row["gain"]
            cases[label] = rows
    # Scenarios are sensitivities with no assumed frequency. Report both
    # maxima and the unweighted mean, without fitting a deployment mixture.
    summary = {}
    for name in names:
        pairs = {k:v[name] for k,v in cases.items()}
        worst = max(pairs,key=lambda k:pairs[k]["regret"])
        summary[name] = dict(worst=worst, regret=pairs[worst]["regret"],
                             floor=min(r["gain"] for r in pairs.values()),
                             average=mean(r["gain"] for r in pairs.values()))
    best = min(names,key=lambda n:summary[n]["regret"])
    # A separate conservative choice limits the worst mean loss to the
    # price of running the controller. Do not silently replace minimax.
    safe = [n for n in names if all(r[n]["gain"]+r[n]["fee"] >= -1e-8 for r in cases.values())]
    protected = min(safe,key=lambda n:summary[n]["regret"])
    return dict(summary=summary, best=best, protected=protected, cases=cases, folds=training)


def evaluate(stream, data, argv):
    parser = argparse.ArgumentParser(description=__doc__)
    if data is None:
        parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,choices=range(1,8),default=1)
    parser.add_argument("--fee",type=int,default=FEE)
    parser.add_argument("--controls-only",action="store_true")
    args = parser.parse_args(argv)
    if args.fee < 0:
        parser.error("negative decision time")
    if data is None:
        data = inputs(args.root)
    blocks = value.observed_blocks(data["score"])
    arms,_ = d.read_trace(stream)
    services = [d.Service(**dict(s,pi={int(k):v for k,v in s["pi"].items()}))
                for s in data["services"]]
    prompts = list(arms[8,"free"].values())
    models = {k:d.Model(prompts,services,data["transport"],media=data["media"][k])
              for k in value.SOURCE}
    names = (*CONTROLS,ROUNDED,*([DEFAULT] if args.controls_only else MENUS))
    ready_fee = data["score"]["metrics"]["ready4_mean_decision"]
    global _shared
    _shared = models,data["reference"],d.PROFILES,blocks,ready_fee,names,args.fee
    start = perf_counter()
    if args.workers == 1:
        results = list(map(worker,range(len(prompts))))
    else:
        with get_context("fork").Pool(args.workers) as pool:
            results = pool.map(worker,range(len(prompts)))
    replay = perf_counter()-start
    output = report(results,d.PROFILES,names)
    output.update(policy=DEFAULT,integer=vars(BENCH),menu={n:MENUS[n] for n in names if n in MENUS},
                  controls=CONTROLS,fee_count=args.fee,ready_fee=ready_fee,
                  workers=args.workers,replay_seconds=replay,
                  unique_replays=sum(p["unique"] for rows in output["folds"].values() for p in rows),
                  worker_seconds=[{k:r[k] for k in ("cpu","fit","elapsed")} for r in results],
                  seconds=perf_counter()-start)
    print(json.dumps(output,separators=(",",":")))


if __name__=="__main__":
    evaluate(sys.stdin,None,sys.argv[1:])

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.4
