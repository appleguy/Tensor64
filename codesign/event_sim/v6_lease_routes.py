"""Causal v6 depth-four layouts for scratch lease search.

Only the permanent page budget changes.  Publish eight post-input pages,
then replay all four routed experts in source order with the same release
cuts. Count vectors include every position of each held-out prompt.
"""
from collections import Counter
import json
from statistics import mean

from . import v6_horizon as horizon
from . import v6_prefix_depth as depth
from . import v6_schedule as schedule
from .v6_window import DEPTH

SPARES = (0, 1, 2, 3, 4, 6, 8, 10)
PROFILES = depth.PROFILES
WIDTH = horizon.WIDTH
PINS = horizon.PINS
PAGE = schedule.PI_PAGE_BYTES


def inputs(root):
    """Keep the original service donors, admission policy and fixed-eight anchors."""
    data = horizon.inputs(root)
    saved = json.loads((root/"console-cycle-20261227/search/depth/search.json").read_bytes())
    data.update(weights=saved["weights"],
                gains={s: saved["step_gain_count_vs_fixed8"]["fixed"][s]["4"] for s in PROFILES})
    return data


def fit(prompts, hold, weights):
    """All frequency ranks and conditional priorities exclude the entire target."""
    return depth.Tables([p for j,p in enumerate(prompts) if j != hold], weights)


def layout(tables, seq, spare):
    """Rebuild pins, recent history and the complete eight-page slate for this size."""
    if spare not in SPARES:
        raise ValueError("unsupported staging capacity")
    pins = tables.programs.order[:PINS-spare]
    warm = [[0]*horizon.KEYS for _ in range(schedule.LAYERS)]
    for layer,page in pins:
        if page%2 or warm[layer][page//2]:
            raise ValueError("duplicate or non-first permanent page")
        warm[layer][page//2] = 1
    if len(pins) + spare + WIDTH != len(depth.SLOTS):
        raise ValueError("bad cart capacity")
    # causal() opens an empty per-prompt history on each call. order()
    # uses only the input, earlier positions and a revealed predecessor.
    # plan() calls slate before using each layer's keys to resolve depths.
    plans = [depth.plan(order,warm,step.layers,depth.CAP)
             for order,step in zip(tables.causal(seq),seq[1:],strict=True)]
    masks = [sum(1<<k for k,p in enumerate(layer) if p) for layer in warm]
    return masks,plans


def issue_step(engine, codes, start, wrap):
    """Read each first demand slot from the actual publication cursor."""
    rows = []
    expert = splits = 0

    def record(v, first):
        nonlocal expert,splits
        run,split = engine(v,first)
        if run["jobs"] != schedule.TOP*len(schedule.K144)-sum(v):
            raise ValueError("prefix does not account for posted jobs")
        rows.append([*v,first%DEPTH])
        expert += run["ticks"]
        splits += split
        return run,split

    total,end,wraps,peak,_ = horizon.issue(record,codes,start,0,wrap)
    if len(rows)!=schedule.LAYERS or total-expert != (wraps-splits)*wrap:
        raise ValueError("non-expert wrap mismatch")
    return rows,end,expert,total-expert,wraps,peak


def compare(plans, baseline):
    """Count exact warm rank prefixes against the same revealed demand."""
    traffic = depth.count_traffic(plans,baseline)
    pages = sum(sum(v) for p in plans for v in p["codes"])
    groups = len(plans)*schedule.LAYERS
    sectors = groups*schedule.TOP*schedule.BUNDLE - pages*schedule.PAGE
    demand = sectors*schedule.SECTOR
    return Counter(traffic, positions=len(plans), warm=pages, pins_used=pages-traffic["useful"],
                   demand_bytes=demand, sd_bytes=demand+traffic["posted"]*PAGE,
                   checks=sum(p["checks"] for p in plans))


def summary(traffic, controls, outside, stats):
    report = {}
    for spare,t in traffic.items():
        ref = traffic[0]
        if (t["lost"]-t["new"] != ref["warm"]-t["warm"] or
                t["sd_bytes"]-ref["sd_bytes"] != (t["lost"]-t["new"])*PAGE):
            raise ValueError("displaced prefixes disagree with demand bytes")
        item = dict(traffic=dict(t), permanent=PINS-spare, temp=WIDTH,
                    spill=[depth.SLOTS[PINS-spare],depth.SLOTS[PINS]],
                    sd_extra_bytes=t["sd_bytes"]-ref["sd_bytes"],
                    lost_pins=ref["pins_used"]-t["pins_used"],
                    post_recovered=t["useful"]-ref["useful"])
        for clock,walls in controls.items():
            result = item[clock] = {}
            for s,wall in walls[spare].items():
                delta = [a-b for a,b in zip(wall,walls[0][s],strict=True)]
                if len(wall)!=t["positions"]:
                    raise ValueError("missing control positions")
                by_fold = []
                for begin,end in stats["folds"]:
                    by_fold.append(mean(delta[begin:end])*schedule.MS)
                result[s] = dict(
                    wall_ms=schedule.summarize([x*schedule.MS for x in wall]),
                    penalty_ms=schedule.summarize([x*schedule.MS for x in delta]),
                    penalty_by_fold_ms=by_fold,
                    faster=sum(x<0 for x in delta),slower=sum(x>0 for x in delta),
                    expert_count=sum(wall)-sum(outside[spare][s]),
                    overhead_count=sum(outside[spare][s]))
        report[spare] = item
    return report


def study(stream,data):
    model,samples = horizon.setup(stream,data)
    clocks = {"archived":False,"control":True}
    costs = {k:{s:depth.Price(model.services[s],wrap=model.wrap_cost,redispatch=retry)
                for s in PROFILES} for k,retry in clocks.items()}
    routes = {k:[] for k in SPARES}
    overhead = {k:{s:[] for s in PROFILES} for k in SPARES}
    walls = {name:{k:{s:[] for s in PROFILES} for k in SPARES} for name in clocks}
    traffic = {k:Counter() for k in SPARES}
    masks = {k:[] for k in SPARES}
    stats = dict(folds=[],profiles=list(PROFILES),wrap_count=model.wrap_cost,post_jobs=WIDTH,
                 demand_cuts=[6,6,6],page_bytes=PAGE,steps=0,clocks=clocks)
    for hold,(fixed,plan,fold) in enumerate(samples):
        seq = model.prompts[hold]
        tables = fit(model.prompts,hold,data["weights"])
        # Recover non-expert work from the unchanged .11 fixed-eight control.
        # Its archived demand price includes the *old* post-input wraps.
        fixed_cost = {}
        for s in PROFILES:
            base = horizon.Replay(model,fold,plan,s,data).baseline
            wall = data["control"][hold]["runs"][s]["wall"]
            fixed_cost[s] = [round(ms/schedule.MS)-ticks
                             for ms,(ticks,_) in zip(wall,base,strict=True)]
        start = stats["steps"]
        stats["steps"] += len(seq)-1
        stats["folds"].append([start,stats["steps"]])
        for spare in SPARES:
            pins,plans = layout(tables,seq,spare)
            masks[spare].append(pins)
            if spare==0:
                if tuple(pins)!=fixed:
                    raise ValueError("fixed pins differ from .11")
                baseline = plans
            traffic[spare].update(compare(plans,baseline))
            sent = 0
            for j,p in enumerate(plans):
                step = start+j
                fee = depth.extra(p,depth.CAP)
                signature = None
                for name,prices in costs.items():
                    for s,engine in prices.items():
                        rows,end,expert,post,wraps,peak = issue_step(engine,p["codes"],sent,model.wrap_cost)
                        if signature is None:
                            signature = rows,end,post,wraps
                            routes[spare].append([hold,j+1,*rows])
                            traffic[spare].update(jobs=end-sent,wraps=wraps,
                                                  post_wraps=post//model.wrap_cost)
                        if signature!=(rows,end,post,wraps) or peak>schedule.RING_SLOTS:
                            raise ValueError("layout not invariant across service clocks")
                        out = fixed_cost[s][j]+fee+post
                        if name=="archived":
                            overhead[spare][s].append(out)
                            if spare==0:
                                ref = data["control"][hold]["runs"][s]["wall"][j]
                                target = round(ref/schedule.MS)-data["gains"][s][step]
                                if out+expert!=target:
                                    raise ValueError(f"changed .11.6 wall at {hold}/{j+1} {s}")
                        elif overhead[spare][s][step]!=out:
                            raise ValueError("clock-dependent outside work")
                        walls[name][spare][s].append(out+expert)
                sent = end
    if stats["steps"]!=535 or len(samples)!=7:
        raise ValueError("expected the original v6 c128 history")
    report = summary(traffic,walls,overhead,stats)
    return dict(routes=routes,overhead=overhead,pins=masks,summary=dict(meta=stats,layouts=report),
                **walls)


def evaluate(stream,data,args):
    if args:
        raise ValueError("no route search options")
    # One line per artifact lets the existing in-memory Flux loader stream
    # results without exporting the source route corpus or writing on Flux.
    for name,payload in study(stream,data).items():
        print(name,json.dumps(payload,separators=(",",":"),allow_nan=False))

# Author · tensor64-sim · Codex GPT-6.3 Astra Extra High · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-dlq.12.45.11.19.1
