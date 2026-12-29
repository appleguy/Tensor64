"""Compile conditional cold expert fills using the same Tick split selector as dense."""
import json
from pathlib import Path
import sys
from itertools import groupby

import joint_placement_v8 as placement
from whole_split_v6 import compile_rows, remote, split
from whole_v6 import calibrated, jr, v, save


def tasks(folder, doc, phase, clocks, limit):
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
    # Count sensitivities only. Singletons are the synchronous cold path.
    singleton = phase["singleton"]
    submit = round(singleton["select"]/singleton["calls"])
    join = round(sum(phase["rail"][k] for k in ("cache","arm","join","restore"))/phase["calls"])
    jobs = []
    for i in quota:
        layer = doc["expert_layers"][i]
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
                    use = clocks.get(cost,round((op["wall"]-op["reader"])/op["reads"]))
                    user = b.id+".all_users"
                    setup[b.id],uses[user] = v.ticks(submit),v.ticks(use)
                    bindings[user] = dict(packet=b.id,offset=p["offset"])
                    requests.append(jr.Request(b.id,b,"route",(user,),*map(v.ticks,(sd,pi,join))))
                keys = tuple(r.id for r in requests)
                keep = jr.Policy(mode="fixed",keep=tuple(("cart",k) for k in keys),
                                 fixed_addresses=tuple(fixed),groups=(keys,))
                model = v.workload(f"fill.{i}.{first}",requests,uses,bindings)
                wave = v.Wave(model,tuple(requests),{"rdram":ram,"cart":v.grant(windows)},
                              (),keep,frozenset(keys[1:]),setup)
                jobs.append((i,first,wave))
    return jobs,quota,cold["landing"]


def extend(dense, prepared, states, extra, seconds):
    jobs,quota,landing = prepared
    if dense["landing"]!=landing or any(w.requests[0].band.image!=dense["image"] for _,_,w in jobs):
        raise ValueError("different cold plans")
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
    return dict(dense,experts=[dict(layer=i,chunks=rows) for i,rows in experts.items()]),audit


def run(timed,old,folder,score,limit=8):
    doc = v.desc.load_description(old/"description_v8.json")
    data, = json.loads(score.read_text())["baseline"]["captures"].values()
    work = tasks(folder,doc,data["result"]["phases"][1],calibrated(timed)[1],limit)
    dense = json.loads((folder/"whole_split.json").read_text())
    for suffix,states in (("",limit),("_compound",1)):
        plan,audit = extend(dense,work,states,0,.1)
        save(folder/("whole_expert"+suffix+".json"),plan)
        print(suffix,len(plan["experts"]),audit)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
