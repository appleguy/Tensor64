"""Compile conditional cold expert fills using the same Tick split selector as dense."""
import json
from pathlib import Path
import sys
from itertools import groupby

import joint_placement_v8 as placement
from whole_split_v6 import (captured_prompt_length, check_prompt_length, compile_rows, remote,
                            split)
from whole_v6 import calibrated, jr, v, save


def tasks(folder, doc, phase, clocks, limit, *, prompt_length=None, fanout_case="one"):
    """Build one reusable template per layer for a conditional active fill.

    "one" prices the minimum active fanout, "full" the per-expert ceiling.
    Either case leaves occupancy unknown. Legacy calls use the minimum.
    """
    if prompt_length is not None:
        check_prompt_length(prompt_length)
    if fanout_case not in ("one", "full") or (fanout_case == "full" and prompt_length is None):
        raise ValueError("full expert fanout requires the planned prompt length")
    if type(limit) is not int or not 1 <= limit <= 255:
        raise ValueError("invalid guest cursor width")
    path = folder/"policy.json"
    placement.load(path,description=doc)
    policy = json.loads(path.read_text())
    cold = json.loads((folder/"whole_cold.json").read_text())
    selected = policy["selection"]
    if (doc["image"] != cold["image"] or
            selected["rows"][selected["index"]]["windows"][0] != cold["landing"]):
        raise ValueError("incorrect cold binding")
    ram = v.grant([tuple(cold["landing"])])
    layers = policy["placement"]["layers"]
    slots = policy["placement"]["slots"]
    quota = {l["layer"]:len(l["slots"]) for l in layers if l["slots"]}
    packets = {i:[] for i in quota}
    for group in cold["groups"]:
        role,i = group["role"],group["layer"]
        if role in ("gate","up","down"):
            if (i not in packets or group["mode"]!="fill" or group["kind"]!="cold"
                    or any(p["role"]!=role for p in group["requests"])):
                raise ValueError("unexpected expert fill")
            packets[i].extend(group["requests"])
    # Singletons are the synchronous cold path and price each transfer once.
    singleton = phase["singleton"]
    submit = round(singleton["select"]/singleton["calls"])
    join = round(sum(phase["rail"][k] for k in ("cache","arm","join","restore"))/phase["calls"])
    jobs = []
    for i in quota:
        layer = doc["expert_layers"][i]
        calls = prompt_length if fanout_case == "full" and i < doc["layers"] - 1 else 1
        ordered = sorted(packets[i],key=lambda p:p["ordinal"])
        homes = [slots[j] for j in layers[i]["slots"]]
        bands = []
        for j,(p,m) in enumerate(zip(ordered,layer["packets"],strict=True)):
            role = m["role"]
            key = f"cold.{i}.{role}.{j}"
            # A shape representative, never a router input or emitted source.
            b = v.desc.matrix_band(doc,layer["roles"][role],i,role,0,m["index"],key)
            if ((p["id"],p["ordinal"],p["role"],p["row"],p["offset"],p["lba"],p["cart"],
                 p["valid_bytes"],p["pi_bytes"],p["sectors"],p["skip"]) !=
                (key,j,role,b.row,m["offset"],None,None,b.valid_bytes,b.pi_bytes,b.sd_sectors,0)):
                raise ValueError("different expert packet or fixed source")
            extent = dict(role=role,row=b.row,offset=p["offset"],valid_bytes=b.valid_bytes,
                          pi_bytes=b.pi_bytes,padded_bytes=b.sd_bytes)
            for h in homes:
                if (h["request_extents"][j]!=extent or
                        h["payload"][0]+p["offset"]+b.sd_bytes > h["payload"][1]):
                    raise ValueError("slot mismatch")
            bands.append((p,b))
        # Same packet offsets and independent lease per winner. Never issue past activation.
        for down,run in groupby(bands,key=lambda pair:pair[1].role=="down"):
            op = phase["operators"]["down" if down else "gate"]
            region = list(run)
            for start in range(0,len(region),limit):
                chunk = region[start:start+limit]
                first = chunk[0][0]["ordinal"]
                requests,windows,fixed = [],[],[]
                setup,uses,bindings = {},{},{}
                for p,b in chunk:
                    addr = homes[0]["payload"][0]+p["offset"]
                    windows.append((addr,addr+b.sd_bytes))
                    fixed.append(("cart",b.id,addr))
                    sd = round(singleton["wait"]*b.sd_bytes/singleton["bytes"])
                    pi = round(op["pi"]*b.sd_sectors/op["sectors"])
                    cost = "down_q4" if down and layer["group"]=="Q4" else b.role
                    # Kernel calibration is per call. The aggregate residual
                    # already contains all work per measured request.
                    unit = clocks.get(cost)
                    use = (unit*calls if unit is not None else
                           round((op["wall"]-op["reader"])/op["reads"]))
                    user = b.id+".all_users"
                    setup[b.id],uses[user] = v.ticks(submit),v.ticks(use)
                    bindings[user] = dict(packet=b.id,offset=p["offset"],per_call_ticks=unit,
                                          max_users=1 if i==doc["layers"]-1 else prompt_length)
                    requests.append(jr.Request(b.id,b,"route",(user,),*map(v.ticks,(sd,pi,join))))
                keys = tuple(r.id for r in requests)
                keep = jr.Policy(mode="fixed",keep=tuple(("cart",k) for k in keys),
                                 fixed_addresses=tuple(fixed),groups=(keys,))
                model = v.workload(f"fill.{i}.{first}",requests,uses,bindings)
                wave = v.Wave(model,tuple(requests),{"rdram":ram,"cart":v.grant(windows)},
                              (),keep,frozenset(keys[1:]),setup)
                jobs.append((i,first,wave))
    return jobs,quota,cold["landing"]


def observed_costs(prepared, fanout, *, prompt_length, layers):
    """Report consumer costs for captured fills using anonymous position counts.

    Each value is a sequence of counts, one per observed cold fill in the
    layer. An omitted layer is unknown. An empty sequence is observed empty.
    """
    check_prompt_length(prompt_length)
    jobs, quota, _ = prepared
    totals = {}
    for layer, counts in fanout.items():
        if type(layer) is not int or layer not in quota:
            raise ValueError("observed fanout has no planned fill template")
        positions = 1 if layer == layers - 1 else prompt_length
        if (len(counts) > quota[layer] or
                any(type(n) is not int or not 1 <= n <= positions for n in counts)):
            raise ValueError("observed fanout exceeds the prompt or fill capacity")
        totals[layer] = dict(fills=len(counts), positions=sum(counts),
                             per_call_ticks=0, per_request_ticks=0)
    for layer, _, wave in jobs:
        if layer not in totals or not totals[layer]["fills"]:
            continue
        row = totals[layer]
        for user, price in wave.model.event_prices.items():
            unit = wave.model.bindings[user]["per_call_ticks"]
            if unit is None:
                row["per_request_ticks"] += price.value*row["fills"]
            else:
                row["per_call_ticks"] += unit*row["positions"]
    return totals


def _regions(rows):
    """Only a contiguous admitted gate/up pair stream or a down stream."""
    start = 0
    regions = [[], []]
    owner = None
    gate_rows = []
    down_rows = []
    for task, chunk, price in rows:
        layer, first, w = task
        if first != start or not w.requests:
            raise ValueError("missing expert ordinal")
        down = w.requests[0].band.role == "down"
        if owner is None:
            owner = (layer, w.requests[0].band.expert)
        for req in w.requests:
            b = req.band
            if (b.layer,b.expert) != owner or (b.role == "down") != down:
                raise ValueError("expert identity or activation fence crossed")
            if down:
                down_rows.append(b.row)
            elif regions[1] or b.role != ("gate", "up")[start % 2]:
                raise ValueError("unexpected gate/up order")
            elif b.role == "gate":
                gate_rows.append(b.row)
            elif b.row != gate_rows[-1]:
                raise ValueError("unpaired gate/up rows")
            start += 1
        regions[int(down)].append((task, chunk, price))
    if (not all(regions) or start > 32 or (start-len(down_rows)) % 2
            or any(r != sorted(set(r)) or r[0] != 0 for r in (gate_rows, down_rows))):
        raise ValueError("unsupported expert executor order")
    return regions


def _joint_rows(jobs, states, extra, seconds, capacity, fanout):
    """One template per layer. Never join different live slot owners."""
    chunks, costs = compile_rows(jobs,states,extra,seconds)
    selected, trials = [], []
    records = zip(jobs,chunks,costs,strict=True)
    for layer, rows in groupby(records, key=lambda row:row[0][0]):
        for region in _regions(rows):
            tasks, base, prices = zip(*region)
            offset = tasks[0][1]
            name = "down" if offset else "gate_up"
            local = [(name,first-offset,w) for _,first,w in tasks]
            counts = fanout.get(layer)
            cases = []
            for count in counts or ():
                case = []
                for _,_,w in local:
                    case.append({u:price.value if (unit := w.model.bindings[u]["per_call_ticks"])
                                 is None else unit*count for u,price in w.model.event_prices.items()})
                cases.append(case)
            result = split.joint(local,cart_states=capacity,seconds=seconds,user_prices=cases)
            original = [dict(c,id=layer,first=c["first"]+offset) for c in result.pop("chunks")]
            runs = result.pop("runs")
            if original != list(base) or result["verified_chunks"] != sum(p["selected"] for p in prices):
                selected.extend(dict(c) for c in base)
                trials.append(dict(layer=layer,region=name,status="different incumbent",
                                   savings=0,extra=0,slots=None))
                continue
            if runs:
                if result["abi"] != "split-run-1" or result["savings"] <= 0:
                    raise ValueError("invalid one-landing advance")
                selected.extend(dict(run,id=layer,first=offset+run["first"],backend="split")
                                for run in runs)
            else:
                selected.extend(dict(c) for c in base)
            slots = result.pop("replays")
            before = sum(p["early"] for p in prices)
            trials.append(dict(result,layer=layer,region=name,extra=result["early_sd"]-before,
                               slots=None if counts is None else [
                                   dict(slot,fanout=n) for slot,n in zip(slots,counts,strict=True)]))
    return chunks,costs,selected,trials


def extend(dense, prepared, states, extra, seconds, *, joint_states=0, fanout=None):
    jobs,quota,landing = prepared
    if dense["landing"]!=landing or any(w.requests[0].band.image!=dense["image"] for _,_,w in jobs):
        raise ValueError("different cold plans")
    if type(joint_states) is not int or not 0 <= joint_states <= 32:
        raise ValueError("invalid expert cursor capacity")
    if joint_states:
        if extra or any(len(w.requests)>min(states,joint_states) for _,_,w in jobs):
            raise ValueError("joint experts require matching zero-surcharge split controls")
        fanout = {} if fanout is None else fanout
        limits = {i:next(iter(w.model.bindings.values()))["max_users"] for i,_,w in jobs}
        for i, counts in fanout.items():
            if (type(i) is not int or i not in quota or len(counts)>quota[i]
                    or any(type(n) is not int or not 1 <= n <= (limits[i] or 1) for n in counts)):
                raise ValueError("invalid expert fill fanout")
        chunks,summary,selected,trials = remote(_joint_rows,jobs,states,extra,seconds,
                                                joint_states,fanout)
    else:
        chunks,summary = remote(compile_rows,jobs,states,extra,seconds)
    experts = {i:[] for i in quota}
    for row,s,(i,first,w) in zip(chunks,summary,jobs,strict=True):
        n = len(w.requests)
        if ((row.pop("id"),row["first"],row["count"])!=(i,first,n)
                or row["backend"] not in ("compound","split")
                or (split.check(row["actions"],n) if row["backend"]=="split" else 0)!=s["early"]
                or (row["backend"]=="compound" and row["actions"])):
            raise ValueError("bad chunk result")
        experts[i].append(row)
    audit = dict(early_expert_sd_templates=sum(s["early"] for s in summary),
                 early_expert_sd_capacity=sum(s["early"]*quota[s["id"]] for s in summary),
                 expert_split_unknown=sum(s["status"]=="UNKNOWN" for s in summary),
                 modeled_expert_saving_at_capacity=sum((s["control"]-s["selected"])*quota[s["id"]]
                                                        for s in summary))
    if joint_states:
        expected = {i:sum(c["count"] for c in rows) for i,rows in experts.items()}
        experts = {i:[] for i in quota}
        for chunk in selected:
            i = chunk["id"]
            first = sum(c["count"] for c in experts[i])
            if chunk["first"] != first or chunk["count"]>joint_states:
                raise ValueError("invalid joint expert coverage")
            if chunk["backend"] == "split":
                split.check(chunk["actions"],chunk["count"])
            experts[i].append({k:v for k,v in chunk.items() if k!="id"})
        if any(sum(c["count"] for c in rows) != expected[i] for i,rows in experts.items()):
            raise ValueError("incomplete joint expert coverage")
        audit["prefill_expert"] = trials
        for trial in trials:
            quota_count = quota[trial["layer"]]
            audit["early_expert_sd_templates"] += trial["extra"]
            audit["early_expert_sd_capacity"] += trial["extra"]*quota_count
            audit["modeled_expert_saving_at_capacity"] += trial["savings"]*quota_count
            audit["expert_split_unknown"] += int(trial["status"]=="UNKNOWN")
    return dict(dense,experts=[dict(layer=i,chunks=rows) for i,rows in experts.items()]),audit


def run(timed,old,folder,score,limit=8):
    doc = v.desc.load_description(old/"description_v8.json")
    data, = json.loads(score.read_text())["baseline"]["captures"].values()
    phase = data["result"]["phases"][1]
    cold = json.loads((folder/"whole_cold.json").read_text())
    length = captured_prompt_length(phase, cold["groups"], doc["layers"])
    work = tasks(folder,doc,phase,calibrated(timed)[1],limit,prompt_length=length)
    dense = json.loads((folder/"whole_split.json").read_text())
    for suffix,states in (("",limit),("_compound",1)):
        plan,audit = extend(dense,work,states,0,.1)
        save(folder/("whole_expert"+suffix+".json"),plan)
        print(suffix,len(plan["experts"]),audit)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
