"""Joint choice of a dense cold map, cart staging and issue policy.

Graph preparation uses public_tick. The solver sees only priced whole schedules,
entry/exit signatures and reservation sizes. Historical controls are never
silently repacked or repriced as feasible candidates.
"""
import argparse
from dataclasses import replace
import json
from math import ceil
from pathlib import Path
from time import perf_counter

from .buffer_replay import cart_buffers, peak_live
from .buffer_search import Lease, Option, optimize, place
from .cart_regions import KIB, PAGE, SPLIT, USB, assign
from .cart_schedule import (EarlySD, InsufficientCartCapacity, RAM, RESOURCES, StagedRead,
                            early_issue, issue)
from .pi_cuts import pi_cuts
from .projection_tick import PI_SETUP_US, TICK_HZ
from .resource_dag import Task, schedule_tasks

MS = 1000 / TICK_HZ
SLOTS = (1, 2, 3)
LIMITS = {"held": USB, "split": SPLIT}


def prepare(root):
    """Reconstruct the original .43 placements. Keep the graph off the solver path."""
    from .public_tick import describe, plans, _embedding_program

    def read(name):
        return json.loads((root / (name+".json")).read_text())

    g, stages, memory = describe("smol", 128, 8)
    saved = read("prefix")
    maps, programs = [], {}
    for limit in LIMITS.values():
        for n in SLOTS:
            for layout, (base, placement, transfers, _) in plans(
                    g, stages, memory, rings=(1024,), slots=n, cart_limit=limit):
                idx, = [i for i,r in enumerate(saved) if r["slots"] == n
                        and r["cart_limit_bytes"] == limit and r["revision"] == g.graph["revision"]
                        and all(r[k] == v for k,v in layout.items())]
                stream = int(layout["streamed_head"])
                if stream not in programs:
                    tasks = _embedding_program(g, base, layout, 10.3)
                    programs[stream] = [vars(t) for t in tasks]
                maps.append(dict(index=idx, original=n, limit=limit, layout=layout,
                                 first=list(placement[0].items()), transfers=transfers))
    if sorted(m["index"] for m in maps) != list(range(len(saved))):
        raise ValueError("incomplete .43 map set")
    return dict(maps=maps, programs=[programs[i] for i in (0,1)], memory=memory,
                revision=g.graph["revision"], legacy=read("legacy"),
                prior={k:[r["ms"] for r in rows] for k, rows in
                       (("early", saved), ("full", read("full")))})


def geometry(mapping, slots):
    """Change only the number of available staging banks. Never evict another weight."""
    layout = mapping["layout"]
    size = layout["sd_bank_bytes"]
    layout = dict(layout, cart_bytes=layout["cart_bytes"] + (slots-mapping["original"])*size)
    rows = mapping["first"]
    banks = {name:i % slots for i,(_, (name,_,_)) in enumerate(rows)}
    transfers = {}
    readers = {name:[] for name in banks}
    for name,t in mapping["transfers"].items():
        if "refill" in t:
            ref = t["refill"]
            t = dict(t, sd_bank=banks[ref])
            readers[ref].append((name, t["sd_bank_offset"]+t["size"]))
        transfers[name] = t
    after = ("embedding.sd",) if layout["streamed_head"] else ()
    batches = [StagedRead(ref, count, tuple(readers[ref]), after) for _,(ref,count,_) in rows]
    return layout, transfers, batches


def static_issue(base, batches, slots):
    """Legacy single-command proxy per refill, even for >128 KiB. Comparator only."""
    first, cold, leases = {}, {}, []
    for i, batch in enumerate(batches):
        deps = [batches[i-1].name] if i else []
        if i >= slots:
            deps.append(batches[i-slots].readers[-1][0])
        readers = tuple(r for r,_ in batch.readers)
        first[readers[0]] = (batch.name, batch.size, tuple(deps))
        cold.update(dict.fromkeys(readers, batch.name))
        leases.append(dict(slot=i % slots, publish=batch.name, readers=readers))
    return list(issue(base, (first, cold, {}), "concurrent")), leases


def page_prices(base, transfers, fit):
    """Keep a PI slab atomic through its last piece and charge extra setup only."""
    added = {}
    for name, start in fit["offsets"].items():
        parts = list(pi_cuts(start, transfers[name]["size"], PAGE))
        if len(parts) > 1:
            added[name] = (len(parts)-1)*ceil(PI_SETUP_US*TICK_HZ/1e6)
    return [replace(t, ticks=t.ticks+added[t.name]) if t.name in added else t for t in base]


def ring_peak(spans, transfers, ring):
    """Verify each actual circular destination from PI start to final reader."""
    events = []
    for name, t in transfers.items():
        start, end = spans[name].start, spans[t["reader"]].end
        lo, size = t["staging_offset"], t["size"]
        if not 0 <= lo < lo+size <= ring or end <= start:
            raise ValueError("invalid ring interval")
        events.extend(((start, size, lo), (end, -size, lo)))
    live = {}
    used = high = 0
    for _, size, lo in sorted(events):
        if size < 0:
            if live.pop(lo) != -size:
                raise ValueError("wrong release")
        else:
            if any(lo < a+b and a < lo+size for a,b in live.items()):
                raise ValueError("ring write before final reader")
            live[lo] = size
        used += size
        high = max(high, used)
    return high


def price(base, batches, layout, transfers, slots, policy, *, witness=False, trace=None):
    if policy == "static":
        tasks, leases = static_issue(base, batches, slots)
    else:
        control = EarlySD(slots, layout["sd_bank_bytes"], prefix=policy != "full")
        if policy == "host":
            control = replace(control, publish_us=10, observe_us=2, visibility_us=50)
        tasks, leases, _ = early_issue(base, batches, control)
    plan = schedule_tasks(tasks, RESOURCES)
    spans = {s.name:s for s in plan.spans}
    if trace is not None:
        trace.update(spans)
    live = cart_buffers(spans, leases)
    peak, at, owners = peak_live(live)["cart"]
    result = dict(ticks=plan.makespan_ticks, ms=plan.makespan_ticks*MS,
                  cart_peak=peak, peak_tick=at, owners=[b.owner for b in owners])
    if witness:
        result["ring_peak_bytes"] = ring_peak(spans, transfers, layout["ring_bytes"])
    return result, live


def changes(raw, cut):
    """Locate the largest changes in time from signal to legal PI-idle HEAD."""
    def event(spans, name):
        h = spans[name]
        ready = max(spans[d].end for d in h.dependencies)
        blockers = [dict(task=s.name, start=s.start, end=s.end)
                    for s in spans.values() if s.start <= ready < s.end and
                    set(s.resources).intersection(h.resources)]
        return dict(ready=ready, join=h.end, wait=h.wait_ticks, blockers=blockers)
    heads = sorted((k for k in raw if ".head." in k),
                   key=lambda k:cut[k].wait_ticks-raw[k].wait_ticks)
    return [dict(head=k, raw=event(raw,k), priced=event(cut,k)) for k in heads[:3]]


def menu(rows, policy, column):
    """One state per cold map. Storage is reserved even before the first post."""
    maps, choices = {}, []
    for r in rows:
        if column not in r or policy not in r[column]:
            continue
        i = r["map"]
        maps[i] = Option(str(i), 0, (Lease("cart",0,1,r["static_bytes"]),
                                    Lease("ram",0,1,r["ram_bytes"])), leave=i)
        p = r[column][policy]
        choices.append(Option(r["name"], p["ticks"],
                              (Lease("cart",0,1,r["bank"]*r["slots"]),
                               Lease("slots",0,1,p["cart_peak"])), enter=i))
    return [tuple(maps.values()), choices]


def choose(rows, limit, policy, column, *, cap=3):
    options = menu([r for r in rows if r["slots"] <= cap], policy, column)
    answer = optimize(options, {"cart":limit, "ram":RAM, "slots":cap})
    r, = [r for r in rows if r["name"] == answer.choices[-1].name]
    return dict(name=r["name"], ms=answer.cost*MS, transitions=answer.transitions,
                lower_ms=answer.lower_bound*MS, retained=answer.retained)


def certificate(mapping, slots, base, policy):
    """Materialize actual whole banks. Bank identity is fixed by the raw schedule."""
    layout, transfers, batches = geometry(mapping, slots)
    fit = assign(layout, transfers, limit=mapping["limit"], slots=slots)
    raw, cut = {}, {}
    price(base,batches,layout,transfers,slots,policy,trace=raw)
    result, live = price(page_prices(base, transfers, fit), batches, layout, transfers,
                         slots, policy, witness=True, trace=cut)
    pools = {str(i):[a] for i,a in enumerate(fit["stage_bases"])}
    leases = tuple(replace(b.lease, pool=str(b.slot)) for b in live)
    choice = optimize([[Option(policy, result["ticks"], leases)]], {k:1 for k in pools})
    addresses = place(choice, pools, atom_bytes={k:layout["sd_bank_bytes"] for k in pools})
    intervals = [dict(owner=b.owner, slot=b.slot, start=b.lease.begin, end=b.lease.end,
                      address=addresses[0,i][0]) for i,b in enumerate(live)]
    return dict(map=mapping["index"], layout=layout, fit=fit, result=result, leases=intervals,
                head_changes=changes(raw,cut))


def evaluate(data):
    programs = [[Task(**dict(t, resources=tuple(t["resources"]), depends_on=tuple(t["depends_on"])))
                 for t in base] for base in data["programs"]]
    rows, metrics, winners, certificates = [], {}, {}, {}
    controls = ("static", "full", "early")
    start = perf_counter()
    maps = {m["index"]:m for m in data["maps"]}
    for i,m in maps.items():
        base = programs[m["layout"]["streamed_head"]]
        for n in SLOTS:
            layout, transfers, batches = geometry(m,n)
            bank = layout["sd_bank_bytes"]
            row = dict(name=f"map{i}_n{n}", map=i, origin_slots=m["original"], slots=n,
                       limit=m["limit"], bank=bank, streamed=layout["streamed_head"],
                       cart_bytes=layout["cart_bytes"], static_bytes=layout["cart_bytes"]-n*bank,
                       ram_bytes=layout["rdram_bytes"], sd_bytes=layout["sd_bytes"],
                       gather=layout["gather_sd_bytes"])
            rows.append(row)
            row["raw"] = {k:price(base,batches,layout,transfers,n,k)[0] for k in controls}
            if n == m["original"]:
                for k in ("early", "full"):
                    if abs(row["raw"][k]["ms"]-data["prior"][k][i]) > MS/2:
                        raise ValueError(f"changed .43 timing for {i}/{k}")
            if layout["cart_bytes"] > m["limit"] or layout["rdram_bytes"] > RAM:
                row["reject"] = "capacity"
                continue
            try:
                fit = assign(layout, transfers, limit=m["limit"], slots=n)
            except InsufficientCartCapacity as exc:
                row["reject"] = str(exc)
                continue
            row["regions"] = {k:v for k,v in fit.items() if k != "offsets"}
            adjusted = page_prices(base, transfers, fit)
            row["priced"] = {k:price(adjusted,batches,layout,transfers,n,k,witness=True)[0]
                             for k in ("full","early","host")}
    metrics["replay_seconds"] = perf_counter()-start
    start = perf_counter()
    for label,limit in LIMITS.items():
        subset = [r for r in rows if r["limit"] == limit]
        valid = [r for r in subset if "priced" in r]
        best = winners[label] = {}
        metrics[label+"_maps_slots"] = len(subset)
        metrics[label+"_rejected"] = len(subset)-len(valid)
        metrics[label+"_capacity_rejected"] = sum(r.get("reject")=="capacity" for r in subset)
        metrics[label+"_native_rejected"] = sum(r["slots"]==r["origin_slots"] and "reject" in r for r in subset)
        for policy in controls:
            optimistic = min(subset, key=lambda r:r["raw"][policy]["ticks"])
            best[policy+"_optimistic"] = dict(name=optimistic["name"], **optimistic["raw"][policy])
            best[policy+"_budget"] = choose(subset, limit, policy, "raw")
            if policy != "static":
                best[policy] = choose(valid, limit, policy, "priced")
        for n in SLOTS:
            exact = [r for r in valid if r["slots"] == n]
            best[f"early_{n}"] = choose(exact,limit,"early","priced",cap=n)
        best["host"] = choose(valid,limit,"host","priced")
        for name,v in best.items():
            metrics[f"{label}_{name}_ms"] = v["ms"]
    metrics["search_seconds"] = perf_counter()-start
    for label,best in winners.items():
        for policy in ("full","early"):
            r, = [r for r in rows if r["name"] == best[policy]["name"]]
            cert = certificate(maps[r["map"]], r["slots"], programs[r["streamed"]], policy)
            if cert["result"] != r["priced"][policy]:
                raise ValueError("materialized schedule changed")
            certificates[label+"_"+policy] = cert
    legacy = {x["mode"]:dict(ms=x["ms"], cart=x["cart_bytes"], count=len(x["placements"]),
              fits_split=sum(p["cart_bytes"]<=SPLIT for p in x["placements"])) for x in data["legacy"]}
    return dict(metrics=metrics, revision=data["revision"], memory=data["memory"], legacy=legacy,
                rows=rows, winners=winners, certificates=certificates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory of .43 simulation receipts")
    print(json.dumps(evaluate(prepare(parser.parse_args().root))))


if __name__ == "__main__":
    main()
