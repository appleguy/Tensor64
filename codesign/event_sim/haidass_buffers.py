"""Haidass Instruct c128 on the dense Tick schedule and bank search.

Reuse the weight-free graph, public_tick state placement, cart regions and the
same dense pricing and menu functions. A program has one PI ring, one writable
KV scratch layer and one SD engine. No observed service times enter the search.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from math import ceil
from pathlib import Path
from time import perf_counter

from .buffer_search import Lease, Option, optimize, place
from .cart_regions import KIB, PAGE, USB, assign
from .cart_schedule import CART, RAM, InsufficientCartCapacity, refills
from .pi_cuts import pi_cuts
from .projection_tick import PI_SETUP_US, TICK_HZ
from .resource_dag import Task
from .smol_buffers import LIMITS, MS, SLOTS, choose, geometry, page_prices, price

STRICT = 7_597_480
RINGS = (256,512,1024)
BANKS = (128,256,512)
POLICIES = ("full","early","host")


def prepare(receipt):
    """Make task templates for each ring and KV budget. No weights are read."""
    from .public_tick import describe, plans, _embedding_program
    g, calls, memory = describe("haidass",128,8)
    old, = [r for r in json.loads(receipt.read_text()) if r["model"] == "haidass"
            and r["context"] == 128 and r["head_bits"] == 8 and r["mode"] == "concurrent"]
    if g.graph["revision"] != old["revision"] or memory != old["memory"]:
        raise ValueError("different graph or memory contract")
    templates = []
    for capacity in (RAM, STRICT):
        # Ask place_state to keep RAM-capacity bytes unavailable. Remove that
        # synthetic reservation from the reported footprint after lowering.
        hold = RAM-capacity
        adjusted = dict(memory, rdram_bytes=memory["rdram_bytes"]+hold)
        for layout,(tasks,_,transfers,_) in plans(g,calls,adjusted,rings=RINGS,banks=(128,)):
            layout["rdram_bytes"] -= hold
            layout["local_only_bytes"] -= hold
            base = _embedding_program(g,tasks,layout,10.3)
            for t in transfers.values():
                for key in ("refill","sd_offset","sd_bank","sd_bank_offset"):
                    t.pop(key,None)
            templates.append(dict(capacity=capacity, layout=layout, transfers=transfers,
                                  tasks=[vars(t) for t in base]))
    return dict(memory=memory, old=old, templates=templates)


def build(template, limit, n, bank, pad, index):
    layout = template["layout"]
    transfers = {k:dict(v) for k,v in template["transfers"].items()}
    image = layout["image_bytes"]+pad
    first,_,storage = refills(transfers,image+layout["gather_sd_bytes"],bank*KIB,
                              stream_head=layout["streamed_head"],slots=n,cart_limit=limit)
    layout = dict(layout, **storage)
    layout.update(image_bytes=image,sd_bytes=storage["sd_weight_bytes"]+512+layout["gather_sd_bytes"])
    return dict(index=index, limit=limit, original=n, layout=layout,
                first=list(first.items()), transfers=transfers)


def tasks(template):
    return [Task(**dict(t, resources=tuple(t["resources"]), depends_on=tuple(t["depends_on"])))
            for t in template["tasks"]]


def lookup_fence(base, batches):
    """Join the independent document-row PI before opening the refill queue.

    Key and document history are ready at token entry. No projected activation
    determines this row. Do not let it cut ahead of already published SD work.
    """
    row, = [t.name for t in base if t.name.endswith(".row_pi")]
    return [replace(batch, address_after=(*batch.address_after,row)) for batch in batches]


def spill_pieces(layout, fixed):
    """Read the old KV prefix, then write one new position for each spilled layer."""
    count, stride = layout["spill_layers"], layout["spill_scratch_bytes"]
    read, write = (layout["spill_pi_"+k+"_bytes"]//count for k in ("read","write"))
    if read+write != stride or fixed+count*stride != layout["image_bytes"]-layout["projection_bytes"]:
        raise ValueError("wrong KV extent")
    cuts = []
    for i in range(count):
        start = fixed+i*stride
        cuts.append(dict(read=list(pi_cuts(start,read,PAGE,cap=65536)),
                         write=list(pi_cuts(start+read,write,PAGE,cap=65536))))
    return cuts


def whole_slabs(layout, transfers, limit, slots):
    """Recover first-fit misses by solving the two-region resident subset exactly.

    Only the allocation iteration changes. The graph, SD groups, PI order,
    bank identities and reservation sizes are never permuted.
    """
    try:
        return assign(layout,transfers,limit=limit,slots=slots), False
    except InsufficientCartCapacity:
        if limit <= USB or layout["cart_bytes"] > limit:
            raise
    # The upper region can leave at most the total available slack unused.
    high = (limit-USB)//8
    low = max(0, high-(limit-layout["cart_bytes"])//8)
    groups = defaultdict(list)
    for name,t in transfers.items():
        if "refill" not in t:
            groups[t["size"]//8].append(name)
    mask = (1 << (high+1))-1
    reachable, steps = 1, []
    for size,names in groups.items():
        # Binary batches make repeated slabs cheap, retaining a witness.
        start, batch = 0, 1
        while start < len(names):
            items = names[start:start+batch]
            delta = size*len(items)
            steps.append((reachable,delta,items))
            reachable |= (reachable << delta) & mask
            start += len(items)
            batch *= 2
    target = reachable.bit_length()-1
    if target < low:
        raise InsufficientCartCapacity("no whole-slab partition across the USB gap")
    upper = set()
    for previous,delta,items in reversed(steps):
        if not (previous >> target) & 1:
            upper.update(items)
            target -= delta
    # The lower group fits by construction. Any upper items which also fit
    # in the remaining lower slack can only reduce upper occupancy.
    ordered = {name:transfers[name] for name in sorted(transfers,key=upper.__contains__)}
    return assign(layout,ordered,limit=limit,slots=slots), True


def physical(base, layout, transfers, fit, fixed):
    cuts = spill_pieces(layout,fixed)
    costs = {}
    for kind in ("read","write"):
        names = [t.name for t in base if t.name.endswith(".spill_"+kind)]
        for name,layer in zip(names,cuts,strict=True):
            parts = layer[kind]
            original = ceil(sum(n for _,n in parts)/65536)
            costs[name] = (len(parts)-original)*ceil(PI_SETUP_US*TICK_HZ/1e6)
    adjusted = page_prices(base,transfers,fit)
    return [replace(t,ticks=t.ticks+costs[t.name]) if t.name in costs else t
            for t in adjusted], cuts


def legacy(data):
    """Replay the selected historical schedule before changing the address budget."""
    old = data["old"]
    template, = [t for t in data["templates"] if t["capacity"] == RAM
                 and all(t["layout"][k]==old[k] for k in ("ring_bytes","streamed_head"))]
    m = build(template,CART,2,old["sd_bank_bytes"]//KIB,0,-1)
    layout, transfers, batches = geometry(m,2)
    result,_ = price(tasks(template), batches, layout, transfers, 2, "static", witness=True)
    if any(layout[k] != old[k] for k in layout) or abs(result["ms"]-old["ms"])>MS/2:
        raise ValueError("historical Haidass timing or placement changed")
    return dict(result=result, layout=layout, placements=len(old["placements"]),
                fits={k:sum(p["cart_bytes"]<=lim for p in old["placements"]) for k,lim in LIMITS.items()})


def replay(m,n,base,fixed,*,materialize=False):
    layout, transfers, batches = geometry(m,n)
    row = dict(name=f"map{m['index']}_n{n}", map=m["index"], origin_slots=m["original"],
               slots=n, bank=layout["sd_bank_bytes"], static_bytes=layout["cart_bytes"]-n*layout["sd_bank_bytes"],
               ram_bytes=layout["rdram_bytes"], layout=layout)
    if not materialize:
        row["raw"] = {k:price(base,batches,layout,transfers,n,k)[0] for k in ("static","early")}
    if layout["cart_bytes"] > m["limit"]:
        return dict(row, reject="capacity")
    try:
        fit, row["repacked"] = whole_slabs(layout,transfers,m["limit"],n)
    except InsufficientCartCapacity as exc:
        return dict(row, reject=str(exc))
    adjusted,cuts = physical(base,layout,transfers,fit,fixed)
    if materialize:
        raw = {}
        price(base,batches,layout,transfers,n,"early",trace=raw)
        row["before_fence"] = {s.name:[s.start,s.end] for s in raw.values()
                               if s.name.endswith((".row_sd",".row_pi")) or s.name=="refill.0.post"}
    batches = lookup_fence(base,batches)
    if materialize:
        row["fenced_uncut"] = price(base,batches,layout,transfers,n,"early")[0]
    row["regions"] = {k:v for k,v in fit.items() if k!="offsets"}
    row["priced"] = {}
    for policy in POLICIES:
        trace = {} if materialize else None
        p, live = price(adjusted,batches,layout,transfers,n,policy,witness=True,trace=trace)
        row["priced"][policy] = p
        if materialize and policy == "early":
            pools = {str(i):[a] for i,a in enumerate(fit["stage_bases"])}
            leases = tuple(Lease(str(b.slot),b.lease.begin,b.lease.end) for b in live)
            ans = optimize([[Option("early",p["ticks"],leases)]],{k:1 for k in pools})
            assigned = place(ans,pools,atom_bytes={k:row["bank"] for k in pools})
            row["leases"] = [dict(owner=b.owner,slot=b.slot,start=b.lease.begin,end=b.lease.end,
                                  address=assigned[0,i][0]) for i,b in enumerate(live)]
            row["offsets"] = fit["offsets"]
            row["spill_pieces"] = cuts
            row["lookup"] = {s.name:[s.start,s.end] for s in trace.values()
                             if s.name.endswith((".keys",".row_sd",".row_pi",".read"))
                             or s.name in ("embedding.sd","refill.0.post")}
    return row


def select(rows,limit):
    valid = [r for r in rows if "priced" in r]
    best = {k:choose(valid,limit,k,"priced") for k in POLICIES}
    for k in ("static","early"):
        optimistic = min(rows,key=lambda r:r["raw"][k]["ticks"])
        best[k+"_unbounded"] = dict(name=optimistic["name"],ms=optimistic["raw"][k]["ms"],
                                    over=optimistic["layout"]["cart_bytes"]-limit)
        best[k+"_capacity"] = choose(rows,limit,k,"raw")
    for n in SLOTS:
        best[f"slots_{n}"] = choose([r for r in valid if r["slots"]==n],limit,"early","priced",cap=n)
    for ring in RINGS:
        best[f"ring_{ring}"] = choose([r for r in valid if r["layout"]["ring_bytes"]==ring*KIB],
                                      limit,"early","priced")
    # Keep the historical winner's ring, bank, slot count and streamed head.
    matched, = [r for r in rows if r["origin_slots"]==r["slots"]==2 and r["bank"]==PAGE
                and r["layout"]["ring_bytes"]==512*KIB and r["layout"]["streamed_head"]]
    return dict(best=best,matched=matched["name"],count=len(rows),placed=len(valid),
                repacked=sum(r["repacked"] for r in valid),
                overflow=sum(r.get("reject")=="capacity" for r in rows),
                native_rejected=sum("reject" in r and r["slots"]==r["origin_slots"] for r in rows))


def evaluate(data):
    memory = data["memory"]
    prior = legacy(data)
    pad = -memory["cart_fixed_bytes"]%512
    fixed = memory["cart_fixed_bytes"]+pad
    results = {}
    metrics = dict(legacy_ms=prior["result"]["ms"], prefix_pad=pad)
    for capacity,mode in ((RAM,"physical"),(STRICT,"strict")):
        for label,limit in LIMITS.items():
            key = mode+"_"+label
            start = perf_counter()
            inputs, rows = [], []
            for t in data["templates"]:
                if t["capacity"] != capacity:
                    continue
                base = tasks(t)
                for n in SLOTS:
                    for bank in BANKS:
                        m = build(t,limit,n,bank,pad,len(inputs))
                        inputs.append((t,n,bank))
                        for slots in SLOTS:
                            r = replay(m,slots,base,fixed)
                            if r["ram_bytes"]>capacity:
                                raise ValueError("RDRAM budget exceeded")
                            rows.append(r)
            elapsed = perf_counter()-start
            start = perf_counter()
            study = select(rows,limit)
            search = perf_counter()-start
            winner, = [r for r in rows if r["name"]==study["best"]["early"]["name"]]
            t,n,bank = inputs[winner["map"]]
            cert = replay(build(t,limit,n,bank,pad,winner["map"]),winner["slots"],tasks(t),
                          fixed,materialize=True)
            if cert["priced"] != winner["priced"]:
                raise ValueError("changed schedule while materializing")
            results[key] = dict(study,rows=rows,selected=cert,limit=limit,capacity=capacity)
            metrics[key+"_replay_s"] = elapsed
            metrics[key+"_search_s"] = search
            for name,entry in study["best"].items():
                metrics[key+"_"+name+"_ms"] = entry["ms"]
            metrics[key+"_rejected"] = len(rows)-study["placed"]
            metrics[key+"_repacked"] = study["repacked"]
    return dict(revision=data["old"]["revision"],memory=memory,fixed=fixed,legacy=prior,
                studies=results,metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path,help="original public Tick dense.json")
    print(json.dumps(evaluate(prepare(parser.parse_args().receipt))))


if __name__ == "__main__":
    main()
