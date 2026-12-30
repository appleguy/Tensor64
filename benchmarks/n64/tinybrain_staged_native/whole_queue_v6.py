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
                   current_windows=None, credit_layout=None, selected_group=None):
    """Seal bypass templates; explicit masks are keyed by full bypass group ID."""
    from codesign.event_sim.v8_layer_replay import admit_layer
    masks = {} if early_masks is None else dict(early_masks)
    expected = {f"experts.{i}.bypass" for i in range(len(inp.description["expert_layers"]))}
    if not masks.keys() <= expected or any(mask is None for mask in masks.values()):
        raise ValueError("rolling PI mask must name a bypass template and its ordinals")
    if selected_group is not None and (selected_group not in expected or set(groups) != {selected_group}):
        raise ValueError("single-group compilation requires exactly the selected bypass")
    if masks and ring_issue != "auto":
        raise ValueError("explicit rolling PI masks conflict with issue controls")
    if credit_layout is not None:
        from cart_pages_v6 import page_spans
        plan, pages, limits = credit_layout
        if current_windows is not None or depth not in (4, 8) or len(pages) != depth:
            raise ValueError("credit layout must bind one guarded page per credit")
        current_windows = page_spans(plan, pages, limits)
    archive = inp.physical["phases"][inp.phase_index]
    updates = {}
    layers = []
    for i,info in enumerate(inp.description["expert_layers"]):
        name = f"experts.{i}.bypass"
        ids = sorted({int(x["id"].split(".")[2][1:]) for x in archive["expert_demand_unordered"]
                      if x["id"].startswith(f"v8.l{i}.")})
        observations = dict(positions=[dict(layer=i,phase=archive["phase"],position=0,ids=ids)])
        layers.append(admit_layer(inp.physical,observations,i,description=inp.description,
                                  phase_index=inp.phase_index))
        if selected_group is not None and name != selected_group:
            continue
        source = SimpleNamespace(layers=layers,layout=layout,price=inp.ring_price)
        _,batch = next(iter(v.batches(layers[i][2])))
        wave = price(Replay.rolling(source,i,batch),info["group"],clocks)
        expand = credit_layout is not None and depth == 8
        if depth>wave.ring.depth and not expand:
            raise ValueError("credit exceeds hardware")
        w = replace(wave,ring=replace(wave.ring,managed=True,close=False,depth=depth))
        if current_windows is not None:
            from cart_pages_v6 import bind_wave
            w = bind_wave(w, current_windows, expand=expand)
        row = wp.record(w, ring_issue=ring_issue, early_mask=masks.get(name))
        g = groups[name]
        requests = g["requests"]
        if credit_layout is not None:
            requests = [dict(r,cart=pages[j % depth]) for j,r in enumerate(requests)]
        for req,ref in zip(row["requests"],requests,strict=True):
            if any(req[k]!=ref[k] for k in req if k!="lba"):
                raise ValueError("queue profile moved a packet")
        updates[name] = dict(actions=row["actions"], ticks=row["ticks"])
        if credit_layout is not None:
            updates[name]["requests"] = requests
    for name, update in updates.items():
        groups[name].update(update)


def price_credit_group(export, group, packets, *, retained=0, boundary=None,
                       boundary_ticks=0, publish_ticks=0):
    """Price an already checked export with independently provided services."""
    from codesign.tick_e2e.prefix_timeline import action_timeline

    if len(group["requests"]) != len(packets):
        raise ValueError("credit prices do not cover every exported request")
    return action_timeline(packets, group["actions"], pages=len(export["rolling_pages"]),
                           landings=len(export["layout"]), retained=retained, boundary=boundary,
                           boundary_ticks=boundary_ticks, publish_ticks=publish_ticks)


def select_ready_group(export, group, packets, *, target, boundary, boundary_ticks,
                       publish_ticks, host_time):
    """Compare eager READY with the first legal post-release READY and PI pair.

    The controller has no mid-projection action hook. Deferring a blocking
    READY therefore moves its dependent PI past the predecessor's release.
    This changes neither descriptor publication order nor landing bindings.
    """
    from codesign.tick_e2e.joint_ring import advanced_ordinals
    from codesign.tick_e2e.prefix_timeline import action_timeline
    from ring_pi_v8 import check

    eager = [list(row) for row in group["actions"]]
    pages, landings = len(export["rolling_pages"]), len(export["layout"])
    if len(packets) != len(group["requests"]) or not 0 < boundary < len(packets):
        raise ValueError("READY comparison needs every packet and the activation cut")
    check(eager, len(packets), group["id"], landings, boundary, pages)
    if type(target) is not int or target not in advanced_ordinals(eager):
        raise ValueError("target has no eager READY and PI to defer")
    moved = [row for row in eager if row[:2] in ([target, "SD_READY"], [target, "PI_ISSUE"])]
    latest = [row for row in eager if row not in moved]
    release = next(i for i, row in enumerate(latest) if row[:2] == [target - 1, "RELEASE"])
    latest[release + 1:release + 1] = moved
    check(latest, len(packets), group["id"], landings, boundary, pages)
    if advanced_ordinals(latest) != advanced_ordinals(eager) - {target}:
        raise ValueError("deferring READY changed another PI lifetime")

    prices = dict(pages=pages, landings=landings, boundary=boundary,
                  boundary_ticks=boundary_ticks, publish_ticks=publish_ticks, host_time=host_time)
    alternatives = {name: dict(actions=rows, timing=action_timeline(packets, rows, **prices))
                    for name, rows in (("eager", eager), ("after_release", latest))}
    choice = min(alternatives, key=lambda name: alternatives[name]["timing"]["elapsed"])
    return dict(target=target, selected=choice, alternatives=alternatives)


def select_credit(exports, demand, prices, *, objective, placement, granted_pages,
                  granted_landings, eligible_depths, seconds):
    """Choose one complete checked export for explicitly admitted demand.

    demand maps group IDs to nonnegative counts for full, partial and resident.
    prices maps those IDs to packets, boundary_ticks, publish_ticks and source.
    This is a modeled row selection, not a prediction of future admissions.
    """
    from cart_pages_v6 import bank, page_spans, score_pending
    from codesign.tick_e2e import joint_horizon
    from codesign.tick_e2e.joint_ring import advanced_ordinals
    from math import isfinite
    from ring_pi_v8 import check

    if (objective != "admitted elapsed ticks" or not exports or not demand or
            not isinstance(seconds,(int,float)) or isinstance(seconds,bool) or
            not isfinite(seconds) or seconds <= 0 or
            not granted_pages or len(set(granted_pages)) != len(granted_pages) or
            not eligible_depths or any(type(d) is not int or d not in (4,8) for d in eligible_depths)):
        raise ValueError("missing explicit selection inputs")
    if set(prices) != set(demand):
        raise ValueError("prices must cover exactly the admitted demand")
    if any(set(v) != {"full","partial","resident"} or
           any(type(n) is not int or n < 0 for n in v.values()) for v in demand.values()):
        raise ValueError("invalid admitted demand")
    if not any(sum(v.values()) for v in demand.values()):
        raise ValueError("empty admitted demand")
    landings = tuple(map(tuple,granted_landings))
    if (len(landings) != 2 or any(len(w) != 2 or any(type(x) is not int for x in w)
                                  or w[0] >= w[1] for w in landings) or
            landings[0][0] < landings[1][1] and landings[1][0] < landings[0][1]):
        raise ValueError("landing grants must be distinct nonoverlapping windows")
    reference = exports[0]
    baseline = {g["id"]:g for g in reference["groups"]}
    if len(baseline) != len(reference["groups"]) or not set(demand) <= set(baseline):
        raise ValueError("unknown or duplicate group")
    rows = []
    for export in exports:
        pages = export["rolling_pages"]
        depth = len(pages)
        groups = {g["id"]:g for g in export["groups"]}
        if (depth not in eligible_depths or depth not in (4,8) or
                len(set(pages)) != depth or not set(pages) <= set(granted_pages) or
                len(groups) != len(export["groups"]) or set(groups) != set(baseline) or
                any(export[k] != reference[k] for k in ("image","layout","rolling_domain")) or
                len(export["layout"]) != 2 or
                tuple(map(tuple,export["layout"])) != landings):
            raise ValueError("export exceeds the grant or differs from the reference")
        windows = page_spans(placement,pages,export["rolling_domain"])
        metrics = Counter()
        details = []
        for name, group in groups.items():
            original = baseline[name]
            if (any(group[k] != original[k] for k in ("id","layer","kind","mode","role")) or
                    len(group["requests"]) != len(original["requests"]) or
                    any(dict(a,cart=b["cart"]) != b for a,b in
                        zip(original["requests"],group["requests"])) or
                    any(r["cart"] != pages[j % depth] for j,r in enumerate(group["requests"]))):
                raise ValueError("group identity or packet binding changed")
            cut = next(i for i,r in enumerate(group["requests"]) if r["role"] == "down")
            check(group["actions"],len(group["requests"]),name,2,cut,depth)
            for ordinal,op,page,slot in group["actions"]:
                if op != "PI_ISSUE":
                    continue
                request = group["requests"][ordinal]
                sectors, size, valid, skip = (request[k] for k in
                                                ("sectors","pi_bytes","valid_bytes","skip"))
                if (any(type(x) is not int for x in (sectors,size,valid,skip)) or
                        min(sectors,size,valid) <= 0 or skip < 0 or skip+valid > size or
                        size > sectors*512 or sectors*512 > windows[page][1]-windows[page][0] or
                        request["cart"] != windows[page][0] or
                        request["ram"] != landings[slot][0] or
                        size > landings[slot][1]-landings[slot][0]):
                    raise ValueError("PI transfer is outside its indexed grants")
            suffix = [[i-cut,op,page,ram] for i,op,page,ram in group["actions"] if i >= cut]
            check(suffix,len(group["requests"])-cut,name,2,0,depth)
            score_pending([group],pages,bank)
            score_pending([dict(requests=group["requests"][cut:],actions=suffix)],pages,bank)
            if name not in demand:
                continue
            spec = prices[name]
            if (set(spec) != {"packets","boundary_ticks","publish_ticks","source"} or
                    not isinstance(spec["source"],str) or not spec["source"].strip() or
                    len(spec["packets"]) != len(group["requests"]) or
                    any(type(spec[k]) is not int or spec[k] < 0
                        for k in ("boundary_ticks","publish_ticks"))):
                raise ValueError("missing packet prices or provenance")
            for mode, retained in (("full",0),("partial",cut),("resident",len(group["requests"]))):
                count = demand[name][mode]
                if not count:
                    continue
                priced = price_credit_group(export,group,spec["packets"],retained=retained,
                                             boundary=cut,boundary_ticks=spec["boundary_ticks"],
                                             publish_ticks=spec["publish_ticks"])
                metrics.update({k:count*v for k,v in priced.items()})
                details.append(dict(group=name,mode=mode,count=count,source=spec["source"],
                                    elapsed=priced["elapsed"]))
        issues = tuple(bool(advanced_ordinals(groups[k]["actions"])) for k in sorted(groups))
        rows.append(dict(depth=depth,windows=export["layout"],early=any(issues),issues=issues,
                         wall=metrics["elapsed"],metrics=dict(metrics),details=details))
    audit = joint_horizon.select_rows(rows,{"wall":1},seconds)
    chosen = audit["index"] if audit["status"] == "OPTIMAL" else 0
    best = rows[chosen]["wall"]
    reason = ("optimality unproved; first supplied incumbent" if audit["status"] != "OPTIMAL" else
              "minimum modeled admitted elapsed; first supplied on a tie" if
              sum(row["wall"] == best for row in rows) > 1 else "minimum modeled admitted elapsed")
    return dict(selected=exports[chosen],index=chosen,reason=reason,objective=objective,
                status=audit["status"],alternatives=rows,measurement="modeled")


def credit_patches(config, base, split, candidates):
    """Solve matched rolling action patches against two fixed expert placements."""
    from cart_pages_v6 import bank, bounds, extend_pages, score_pending
    from codesign.tick_e2e.joint_ring import advanced_ordinals
    from joint_placement_v8 import load

    def inputs(bundle):
        return {k:bundle.parent/v for k,v in json.loads(bundle.read_text())["inputs"].items()}

    source, alternate = inputs(base), inputs(split)
    doc = json.loads(source["model-description"].read_text())
    if doc != json.loads(alternate["model-description"].read_text()):
        raise ValueError("different model descriptions")
    plans = [load(paths["placement"],description=doc) for paths in (source,alternate)]
    spec = json.loads(config.read_text())
    domain = spec["rolling_domain"]
    deployed = json.loads(alternate["whole-schedule"].read_text())
    if deployed["rolling_domain"] != bounds(domain):
        raise ValueError("rolling domain differs from deployed placement")
    original = deployed["rolling_pages"]
    extended = extend_pages(plans,domain,original,candidates)
    timed = config.parent/spec["timed"]
    inp = TokenInputs.deployed(timed,config.parent/spec["lane"],routes=(),description=doc,
                               binding=config.parent/spec["binding"])
    clocks = calibrated(timed)[1]
    whole = json.loads(source["whole-schedule"].read_text())
    if whole["image"] != deployed["image"]:
        raise ValueError("different packed images")
    layout = tuple(map(tuple,whole["layout"]))
    base_groups = {g["id"]:g for g in whole["groups"] if g["id"].endswith(".bypass")}
    masks = {key:advanced_ordinals(g["actions"]) for key,g in base_groups.items()}
    patches = {}
    for name,pages in (("four",original),("eight",extended)):
        groups = {key:dict(g) for key,g in base_groups.items()}
        compile_credit(inp,layout,clocks,groups,len(pages),early_masks=masks,
                       credit_layout=(plans[0],pages,bounds(domain)))
        if name == "four" and any(g["actions"] != base_groups[k]["actions"]
                                  for k,g in groups.items()):
            raise ValueError("four-credit actions differ from the base schedule")
        score_pending(groups.values(),pages,bank)
        # Warm split hits prepost suffix SD during gate work. Down PI must
        # still wait for activation. The suffix starts with page zero.
        for g in groups.values():
            cut = next(i for i,r in enumerate(g["requests"]) if r["role"] == "down")
            suffix = [[i-cut,op,page,ram] for i,op,page,ram in g["actions"] if i >= cut]
            if [row[:2] for row in suffix[:len(pages)]] != [[i,"SD_ISSUE"] for i in range(len(pages))]:
                raise ValueError("split cannot prefetch the selected credit count")
            score_pending([dict(requests=g["requests"][cut:],actions=suffix)],pages,bank)
        patches[name] = dict(image=whole["image"],layout=layout,rolling_pages=pages,
                             rolling_domain=bounds(domain),groups=list(groups.values()))
    return patches


def final_serial_candidate(config, base, reference, name):
    """Recompile one checked bypass with its final PI issue deferred."""
    from copy import deepcopy
    from cart_pages_v6 import bank, bounds, page_spans, score_pending
    from codesign.tick_e2e.joint_ring import advanced_ordinals
    from joint_placement_v8 import load
    from ring_pi_v8 import check

    paths = {k:base.parent/v for k,v in json.loads(base.read_text())["inputs"].items()}
    doc = json.loads(paths["model-description"].read_text())
    whole = json.loads(paths["whole-schedule"].read_text())
    original = {g["id"]:g for g in whole["groups"] if g["id"].endswith(".bypass")}
    current = {g["id"]:g for g in reference["groups"]}
    depth = len(reference["rolling_pages"])
    landings = len(reference["layout"])
    if (len(current) != len(reference["groups"]) or depth not in (4,8) or landings != 2 or
            reference["image"] != whole["image"] or
            reference["layout"] != whole["layout"] or set(original) != set(current) or
            name not in current):
        raise ValueError("reference does not match the base")
    for key in current:
        group, base_group = current[key], original[key]
        if (len(group["requests"]) != len(base_group["requests"]) or
                any(dict(x,cart=y["cart"]) != y for x,y in
                    zip(base_group["requests"],group["requests"])) or
                any(r["cart"] != reference["rolling_pages"][j % depth]
                    for j,r in enumerate(group["requests"])) or
                advanced_ordinals(group["actions"]) != advanced_ordinals(base_group["actions"]) or
                (depth == 4 and group["actions"] != base_group["actions"])):
            raise ValueError("reference requests or PI mask differ from the base")
        cut = next(i for i,r in enumerate(group["requests"]) if r["role"] == "down")
        check(group["actions"],len(group["requests"]),key,landings,cut,depth)
        suffix = [[i-cut,op,page,ram] for i,op,page,ram in group["actions"] if i >= cut]
        check(suffix,len(group["requests"])-cut,key,landings,0,depth)
    target = current[name]
    last = len(target["requests"])-1
    mask = advanced_ordinals(target["actions"])
    if last not in mask:
        raise ValueError("final issue is not advanced")
    spec = json.loads(config.read_text())
    domain = bounds(spec["rolling_domain"])
    if reference["rolling_domain"] != domain:
        raise ValueError("rolling domain mismatch")
    plan = load(paths["placement"],description=doc)
    pages = reference["rolling_pages"]
    page_spans(plan,pages,domain)
    timed = config.parent/spec["timed"]
    inp = TokenInputs.deployed(timed,config.parent/spec["lane"],routes=(),description=doc,
                               binding=config.parent/spec["binding"])
    groups = {name:deepcopy(target)}
    compile_credit(inp,tuple(map(tuple,reference["layout"])),calibrated(timed)[1],groups,depth,
                   early_masks={name:mask-{last}},credit_layout=(plan,pages,domain),
                   selected_group=name)
    candidate = groups[name]
    if candidate["requests"] != target["requests"]:
        raise ValueError("candidate moved a request")
    before, after = target["actions"], candidate["actions"]
    moved = lambda a: a[0] == last and a[1] in ("SD_READY", "PI_ISSUE")
    if ([a for a in before if moved(a)] != [a for a in after if moved(a)] or
            [a for a in before if not moved(a)] != [a for a in after if not moved(a)] or
            advanced_ordinals(after) != mask-{last}):
        raise ValueError("candidate changed actions beyond the final PI deferral")
    positions = {(i,op):j for j,(i,op,_,_) in enumerate(after)}
    if not positions[last-1,"RELEASE"] < positions[last,"SD_READY"] < positions[last,"PI_ISSUE"]:
        raise ValueError("final issue was not deferred past the previous release")
    cut = next(i for i,r in enumerate(candidate["requests"]) if r["role"] == "down")
    check(after,len(candidate["requests"]),name,landings,cut,depth)
    suffix = [[i-cut,op,page,ram] for i,op,page,ram in after if i >= cut]
    check(suffix,len(candidate["requests"])-cut,name,landings,0,depth)
    score_pending([candidate],pages,bank)
    score_pending([dict(requests=candidate["requests"][cut:],actions=suffix)],pages,bank)
    result = deepcopy(reference)
    result["groups"] = [candidate if g["id"] == name else g for g in result["groups"]]
    return result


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
    if sys.argv[1:2] == ["--final-serial"]:
        import argparse
        parser = argparse.ArgumentParser(description=final_serial_candidate.__doc__)
        parser.add_argument("--final-serial",action="store_true")
        for key in ("config","base","reference","out"):
            parser.add_argument(key,type=Path)
        parser.add_argument("group")
        args = parser.parse_args()
        result = final_serial_candidate(args.config,args.base,json.loads(args.reference.read_text()),args.group)
        save(args.out,result)
    elif sys.argv[1:2] == ["--export-credits"]:
        import argparse
        parser = argparse.ArgumentParser(description=credit_patches.__doc__)
        parser.add_argument("--export-credits",action="store_true")
        for key in ("config","base","split","out"):
            parser.add_argument(key,type=Path)
        parser.add_argument("candidates",nargs="+",type=lambda value:int(value,0))
        args = parser.parse_args()
        patches = credit_patches(args.config,args.base,args.split,args.candidates)
        args.out.mkdir(parents=True,exist_ok=True)
        for name,patch in patches.items():
            save(args.out/(name+".json"),patch)
    else:
        run(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
