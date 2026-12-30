"""Audit a live boundary with the linked mixed reader and Tick queue selector."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import json
import sys

import cloudpickle
from decision_remote import remote
from whole_v6 import wp, TokenInputs, Replay, calibrated, hv, price, save, v
from codesign.tick_e2e import whole_queue as queue


def owners(inp, layer, slots):
    counts = Counter(e for r in inp.routes if r["phase"]==inp.prompt_phase and r["layer"]==layer
                     for e in r["ids"])
    ranked = sorted(counts,key=lambda e:(-counts[e],e))[:len(slots)]
    if sum(1<<e for e in ranked)!=inp.score["resident_expert"]["pin"][layer]:
        raise ValueError("prompt acknowledgement mismatch")
    return dict(zip(ranked,slots,strict=True))


def admitted(inp, layers, layout, clocks, layer, route, ready):
    batches = list(v.batches(layers[layer][2]))
    doc = inp.description
    if (len(route)!=doc["top_k"] or len(set(route))!=len(route)
            or sorted(route)!=[e for e,_ in batches]):
        raise ValueError("not a complete ranked admission")
    source = SimpleNamespace(layers=layers,layout=layout,price=inp.ring_price)
    calls = []
    for expert,reqs in batches:
        v.desc.expert_packets(doc,reqs)
        for r in reqs:
            for use in r.consumers:
                obs = layers[layer][5][use]
                if (r.band.layer!=layer or r.band.expert!=expert or
                        obs["expert"]!=expert or obs["rank"]!=route.index(expert)):
                    raise ValueError("cross-admission request")
        if expert in ready:
            slot = ready[expert]
            waves = hv.expert_waves(layers,doc,slot,v.grant(layout),layer,expert,
                                    ack=hv.receipt(doc,reqs,slot))
        else:
            waves = (Replay.rolling(source,layer,reqs),)
        group = doc["expert_layers"][layer]["group"]
        calls.append((expert,tuple(price(w,group,clocks) for w in waves)))
    return calls


def benchmark(inputs, held):
    results = []
    for calls in inputs:
        # Relative descriptor origin. Absolute sequence remains controller-owned.
        limit = min(w.ring.depth for _,waves in calls for w in waves if w.ring)
        profiles = [queue.price_batch(calls,first=0,depth=d,exclusions=held)
                    for d in range(limit,0,-1)]
        audit = queue.choose(profiles,seconds=.25)
        fallback = queue.choose(profiles,seconds=0)
        assert fallback["index"]==0 and fallback["status"]=="UNKNOWN"
        results.append(audit)
    return results


def compile_credit(inp, layout, clocks, groups, depth, *, ring_issue="auto", early_masks=None,
                   current_windows=None):
    """Seal bypass templates; explicit masks are keyed by full bypass group ID."""
    from codesign.event_sim.v8_layer_replay import admit_layer
    masks = {} if early_masks is None else dict(early_masks)
    expected = {f"experts.{i}.bypass" for i in range(len(inp.description["expert_layers"]))}
    if not masks.keys() <= expected or any(mask is None for mask in masks.values()):
        raise ValueError("rolling PI mask must name a bypass template and its ordinals")
    if masks and ring_issue != "auto":
        raise ValueError("explicit rolling PI masks conflict with issue controls")
    archive = inp.physical["phases"][inp.phase_index]
    updates = {}
    layers = []
    for i,info in enumerate(inp.description["expert_layers"]):
        ids = sorted({int(x["id"].split(".")[2][1:]) for x in archive["expert_demand_unordered"]
                      if x["id"].startswith(f"v8.l{i}.")})
        observations = dict(positions=[dict(layer=i,phase=archive["phase"],position=0,ids=ids)])
        layers.append(admit_layer(inp.physical,observations,i,description=inp.description,
                                  phase_index=inp.phase_index))
        source = SimpleNamespace(layers=layers,layout=layout,price=inp.ring_price)
        _,batch = next(iter(v.batches(layers[i][2])))
        wave = price(Replay.rolling(source,i,batch),info["group"],clocks)
        if depth>wave.ring.depth:
            raise ValueError("credit exceeds hardware")
        w = replace(wave,ring=replace(wave.ring,managed=True,close=False,depth=depth))
        if current_windows is not None:
            from cart_pages_v6 import bind_wave
            w = bind_wave(w, current_windows)
        name = f"experts.{i}.bypass"
        row = wp.record(w, ring_issue=ring_issue, early_mask=masks.get(name))
        g = groups[name]
        for req,ref in zip(row["requests"],g["requests"],strict=True):
            if any(req[k]!=ref[k] for k in req if k!="lba"):
                raise ValueError("queue profile moved a packet")
        updates[name] = dict(actions=row["actions"], ticks=row["ticks"])
    for name, update in updates.items():
        groups[name].update(update)


def run(timed, old, folder):
    inp = TokenInputs.deployed(timed,old)
    layout = tuple(map(tuple,json.loads((folder/"decision.json").read_text())["layout"]))
    policy = json.loads((folder/"policy.json").read_text())
    compact = json.loads((folder/"whole_compact.json").read_text())
    slots = policy["placement"]["slots"]
    held = [tuple(x["allocation"]) for x in slots]+[inp.attention_cart,inp.head_cart]
    clocks = calibrated(timed)[1]
    groups = {g["id"]:g for g in compact["groups"]}
    baseline = {key:g["actions"] for key,g in groups.items()}
    compile_credit(replace(inp,routes=()),layout,clocks,groups,1)
    layers = inp.layers()
    calls = []
    for i,info in enumerate(policy["placement"]["layers"]):
        grant = [(slots[k]["payload"][0],slots[k]["payload"][1]-slots[k]["payload"][0])
                 for k in info["slots"]]
        ready = owners(inp,i,grant)
        route = inp.ranked()[i]["ids"]
        calls.append(admitted(inp,layers,layout,clocks,i,route,ready))
    cloudpickle.register_pickle_by_value(queue)
    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    result = remote(benchmark,calls,held)
    totals = {}
    for i,audit in enumerate(result):
        rows = audit["rows"]
        for row in rows:
            count = totals.setdefault(row["depth"],Counter())
            count.update(row["metrics"])
            count["ticks"] += row["wall"]
            # All admitted misses must have the same identity-free actions
            # before using this as a single per-layer issue template.
            miss = [c["actions"] for c in row["calls"] if c["peak"]]
            if not miss or any(m!=miss[0] for m in miss):
                raise ValueError("route-specific queue row")
            if row is rows[0]:
                if miss[0]!=baseline[f"experts.{i}.bypass"]:
                    raise ValueError("incumbent issue order changed")
                for expert,waves in calls[i]:
                    hits=[c for c in row["calls"] if c["owner"]==expert and not c["peak"]]
                    for role,hit in zip(("gate","down") if hits else (),hits,strict=True):
                        if groups[f"experts.{i}.{role}"]["actions"]!=hit["actions"]:
                            raise ValueError("resident issue order changed")
            if row["depth"]==1:
                if groups[f"experts.{i}.bypass"]["actions"]!=miss[0]:
                    raise ValueError("credit plan changed with admission")
    for key,counts in totals.items():
        print(key,dict(counts))
        if (counts["posts"],counts["sd_bytes"])!=(inp.score["ring"]["posted"],inp.score["ring"]["bytes"]):
            raise ValueError("first decision differs from witnessed demand")
    print("selected", [r["rows"][r["index"]]["depth"] for r in result])
    save(folder/"queue_prices.json",dict(totals=totals,layers=result))
    save(folder/"whole_compact_credit1.json",compact)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
