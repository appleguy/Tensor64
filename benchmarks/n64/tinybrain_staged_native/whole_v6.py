"""V6 application of the shared closed-wave policy. Inputs bind the linked witnesses."""
from dataclasses import replace
from itertools import groupby
from pathlib import Path
import json
import sys

import horizon_v6 as hv
import joint_v8 as v
from token_inputs import TokenInputs
from token_replay import Replay
from token_mixed import calibrated, price
from native_workload_v6 import bind_packet
from ring_pi_link import Symbols
from codesign.tick_e2e import joint_residency as jr
from codesign.tick_e2e import whole_policy as wp


def native(inp, nm, depth, init_phase):
    scratch, jobs = inp.native_sequence(nm)
    doc = inp.description
    unit = doc["sector_bytes"]
    cap = min(depth, scratch[1]-scratch[0], inp.native_cart[1]-inp.native_cart[0])
    lba, = {x['lba']-x['file_sector'] for x in jobs}
    identity = dict(doc,image=f"{hv.pv.REVISION}:native-LBA-{lba}")
    # Existing V6 mixed loader constants, external to the planner. No measured
    # bootstrap transfer prices. Unit placeholders enforce strict order only.
    init = []
    for label,start,n in (("header",0,1024),("directory",759477,767200-759477),
                          ("tail",239386336-1,1)):
        init.append(dict(jobs[0],object=label,role=label,layer=None,file_offset=start,
                         valid_bytes=n,sectors=(start%unit+n+unit-1)//unit,
                         ticks=dict(sd=1,pi=1,copy=1,reader_other=2,after_copy_operator=0)))
    block = 4096   # deployed vocab.c BLOCK_BYTES
    for j in range(init_phase["calls"]-len(init)):
        init.append(dict(init[0],object=f"vocab.{j}",role="vocab",file_offset=j*block,
                         valid_bytes=block,sectors=block//unit))
    if (sum(x["sectors"]*unit for x in init)!=init_phase["pi_bytes"] or
            sum(x["valid_bytes"] for x in init)!=init_phase["bytes"]):
        raise ValueError("unverified bootstrap schedule")
    for call, parts in groupby(init+jobs,lambda x:x["object"]):
        chunks = list(parts)
        x = chunks[0]
        length = sum(t["valid_bytes"] for t in chunks)
        start = x["file_offset"]
        dynamic = x["role"] == "embed"
        origin = start - (inp.native["input"]*length if dynamic else 0)
        actions, reqs, wall = [], [], 0
        for i,(off,sector,skip,n,count) in enumerate(wp.cuts(start,length,unit,cap)):
            # Reuse observed envelopes. Extrapolate extra posts at the call mean.
            costs = {k: max(1,round(sum(t["ticks"][k] for t in chunks) *
                     (1/len(chunks) if k=="reader_other" else count/sum(t["sectors"] for t in chunks))))
                     for k in ("reader_other","sd","pi","copy")}
            row = dict(x, id=f"{call}.{i}",object_offset=off, file_sector=sector,
                       file_offset=start+off, valid_bytes=n, pi_bytes=count*unit, skip=skip,
                       lba=lba+sector, sectors=count, destination=nm["buffer"][0]+off,
                       ticks=costs,cart_payload=[inp.native_cart[0],inp.native_cart[0]+count*unit],
                       scratch_payload=[scratch[0],scratch[0]+count*unit])
            model, requests, setup = bind_packet(identity,row)
            # Bind measured copy to an explicit closed transport call.
            graph = v.ordered_graph(row["id"],requests)
            events = tuple(replace(ev,operation="bounce_copy",resources=("cpu",))
                           if ev.id == row["id"]+".copy" else ev for ev in graph.events)
            model = replace(model,graph=replace(graph,events=events))
            requests = tuple(replace(r,known_after="route") for r in requests)
            wave = v.Wave(model,requests,{"cart":v.grant([inp.native_cart]),
                          "rdram":v.grant([(scratch[0],scratch[0]+cap)])},(),
                          jr.Policy(mode="fixed"),frozenset(),{row["id"]:setup})
            part = wp.record(wave,early=False)
            desc, = part["requests"]
            desc.update(offset=off,skip=skip)
            if dynamic:
                if (length+unit-1+unit-1)//unit*unit > cap:
                    raise ValueError("dynamic read cannot fit all alignments")
                desc.update(lba=None,sectors=None,pi_bytes=None,skip=None)
            reqs.append(desc)
            actions.extend([[i,*a[1:]] for a in part["actions"]])
            wall += part["ticks"]
        boot = x in init
        extra = dict(rows=sum(x["rows"] for x in doc["head"])) if dynamic else {}
        yield dict(**extra,id=call,bootstrap=boot,kind="native",mode="serial",layer=x["layer"],role=x["role"],
                   file_offset=origin,call_bytes=length,relocation="embed" if dynamic else "fixed",
                   requests=reqs,actions=actions,ticks=None if boot else wall+chunks[-1]["ticks"]["after_copy_operator"])



def expert(inp, layout, clocks, early):
    # Calibrate both possible modes on historical per-role services, irrespective
    # of expert identity. None of these sample routes are deployed.
    from types import SimpleNamespace
    # The calibration adapter asks for a rank vector to identify its historical
    # observations. Canonicalize the *calibration* set, never read a live route.
    from codesign.event_sim.v8_layer_replay import admit_layer
    archive = inp.physical["phases"][inp.phase_index]
    layers = []
    for i in range(inp.description["layers"]):
        members = sorted({int(r["id"].split(".")[2][1:])
                          for r in archive["expert_demand_unordered"]
                          if r["id"].startswith(f"v8.l{i}.")})
        history = dict(positions=[dict(layer=i,phase=archive["phase"],position=0,ids=members)])
        layers.append(admit_layer(inp.physical,history,i,description=inp.description,
                                  phase_index=inp.phase_index))
    source = SimpleNamespace(layers=layers, layout=layout, price=inp.ring_price)
    slots, starts = hv.placement.load(inp.placement,description=inp.description)
    for i, layer in enumerate(layers):
        g = inp.description["expert_layers"][i]
        first, batch = next(iter(v.batches(layer[2])))
        slot = slots[starts[i]]
        gu, down = hv.expert_waves(layers,inp.description,slot,v.grant(layout),i,first,
                                   ack=hv.receipt(inp.description,batch,slot))
        bypass = Replay.rolling(source,i,batch)
        for key, wave in (("gate",gu),("down",down),("bypass",bypass)):
            hit = key != "bypass"
            w = price(wave,g["group"],clocks)
            row = wp.record(w,early=early)
            for req in row["requests"]:
                req["lba"] = None
                if hit:
                    req["offset"] = req["cart"]-slot[0]
                    req["cart"] = None
            yield dict(id=f"experts.{i}.{key}",kind="expert",mode="hit" if hit else "miss",
                       role=key,layer=i,**row)


def annotate(groups):
    for g in groups:
        for i, r in enumerate(g["requests"]):
            r["id"] = f'{g["id"]}.{i}'
            r["chooser"] = dict(order="joint_guest",source="live_lookup" if g["kind"]=="expert"
                                else g.get("relocation","catalog"),destination="solver")


def prepare(timed, lane):
    ref = json.loads((lane/"decision_offset_main.json").read_text())
    link = hv.pv.link(Symbols(ref["linked"]))
    doc = v.desc.load_description(lane/"description_v8.json")
    inp = TokenInputs.deployed(timed,lane,description=doc,offsets=(0x700,),routes=[])
    layout = tuple(map(tuple,ref["layout"]))
    if (inp.landings(link)[1][0][1] != layout or ref["image"]!=doc["image"]):
        raise ValueError("stale linked layout")
    return inp, link, layout, calibrated(timed)[1]



def dense_waves(inp, layout, clocks, timed):
    pv = hv.pv
    doc = inp.description
    matrices = v.desc.attention_catalog(doc,*inp.attention_cart)
    costs = pv.resident_attention_prices(inp.attention_phase,matrices,
                                         pv.av.project_ticks(timed),pv.observed(timed)[-1])
    at = 0
    for matrix in matrices:
        w = pv.av.wave(matrix,costs[at:at+len(matrix)],layout,description=doc)
        at += len(matrix)
        yield price(w,None,clocks)
    w = v.head(inp.phase,len(layout),description=doc,aperture=inp.head_cart)
    yield replace(w,grants={**w.grants,"rdram":v.grant(layout)})


def dense_rows(waves):
    profiles = []
    for early in (True,False):
        groups = []
        for wave in waves:
            b = wave.requests[0].band
            row = wp.record(wave,early=early)
            groups.append(dict(id=f"dense.{b.role}.{b.layer}",kind="dense",role=b.role,
                               layer=b.layer,mode="resident",**row))
        profiles.append(groups)
    return profiles


def dense_remote(inp, layout, clocks, timed, lane):
    import cloudpickle
    from decision_remote import remote
    cloudpickle.register_pickle_by_value(wp)
    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    waves = tuple(dense_waves(inp,layout,clocks,timed))
    profiles = remote(dense_rows,waves)
    witness = json.loads((lane/"decision_offset_main_waves.json").read_text())
    for row, old in zip(profiles[0],witness["waves"],strict=True):
        if row["actions"] != old["actions"] or row["role"] != old["role"]:
            raise ValueError("dense control mismatch "+row["id"])
        for req, original in zip(row["requests"],old["packets"],strict=True):
            if (req["cart"],req["lba"],req["pi_bytes"],req["valid_bytes"]) != (
                    original["source"],original["lba"],original["bytes"],original["valid"]):
                raise ValueError("stale dense binding")
    return profiles



def compact(groups):
    vocab = [g for g in groups if g["role"]=="vocab"]
    first = vocab[0]
    for i,g in enumerate(vocab):
        if (g["file_offset"]!=i*first["call_bytes"] or g["call_bytes"]!=first["call_bytes"]
                or g["actions"]!=first["actions"] or len(g["requests"])!=1):
            raise ValueError("not a strided scan")
    req = dict(first["requests"][0],lba=None,skip=None,sectors=None,pi_bytes=None,
               chooser=dict(first["requests"][0]["chooser"],source="window"))
    window = dict(first,relocation="window",rows=len(vocab),requests=[req])
    return [window if g is first else g for g in groups if g["role"]!="vocab" or g is first]


def save(p, doc):
    if p.is_symlink():
        raise ValueError("symlink target")
    if p.exists():
        if json.loads(p.read_text()) != json.loads(json.dumps(doc)):
            raise ValueError("stale result "+str(p))
    else:
        with p.open("x") as f:
            json.dump(doc,f,separators=(",",":"))



def sequence(doc):
    steps = ["embed"]
    for i in range(doc["layers"]):
        route = f"router.{i}"
        steps += [f"attention_norm.{i}",*(f"dense.{k}.{i}" for k in "qkvo"),
                  f"ffn_norm.{i}",route]
        steps.append(wp.Branch(i,route,(f"experts.{i}.gate",f"experts.{i}.down"),
                               (f"experts.{i}.bypass",),doc["top_k"],
                               tuple(range(doc["top_k"],0,-1))))
    return steps+["output_norm","dense.head.0"]


def checked_live(policy, result, desc, model, grant):
    # Evaluation only, never called to price or choose a schedule.
    limits = policy["placement"]["layers"]
    fan = [w for w in result["waves"] if w["phase"]==1]
    owners = set()
    for layer,w in zip(limits,fan,strict=True):
        i = layer["layer"]
        if i!=w["layer"]:
            raise ValueError("unexpected prompt order")
        ranked = sorted((k for k,n in enumerate(w["fanout"]) if n),key=lambda k:(-w["fanout"][k],k))
        for k in ranked[:len(layer["slots"])]:
            owners.add((i,k))
    phases = result["phases"][2:]
    live = [{i:([e for e in range(desc["experts"]) if mask>>e&1],owners)
             for i,mask in enumerate(p["resident_expert"]["used"])} for p in phases]
    bind,end = wp.verify_path(policy,model,grant,live)
    table = {g["id"]:g for g in policy["groups"]}
    totals = [dict(pi=0,sd=0,hits=0) for _ in phases]
    for uid,meta in bind.items():
        if not meta:
            continue
        t = int(uid.split(".")[0])
        group = table[meta["group"]]
        if group["id"]=="embed":
            size = group["call_bytes"]
            index = phases[t]["input"]
            unit = desc["sector_bytes"]
            first = group["file_offset"]+index*size
            volume = ((first%unit+size+unit-1)//unit)*unit
        else:
            volume = sum(x["pi_bytes"] for x in group["requests"])
        totals[t]["pi"] += volume
        if group["mode"] in ("serial","miss"):
            totals[t]["sd"] += volume
        if group["mode"]=="hit" and group["role"]=="gate":
            totals[t]["hits"] += 1
    for total,p in zip(totals,phases):
        if total["pi"] != p["pi_bytes"]:
            raise ValueError(("incomplete PI coverage",total,p["pi_bytes"]))
    return totals,end


def produce(timed,lane,score,out,*,link=None):
    from shape_cases import v6_model,read
    inp,nm,layout,clocks = prepare(timed,lane)
    if link:
        nm = hv.pv.link(link)
        layout = inp.landings(nm)[1][0][1]
    doc = inp.description
    baseline, = read(score)["baseline"]["captures"].values()
    result = baseline["result"]
    control = read(lane/"placement.json")
    model = v6_model(doc,read(lane/"shape_v6_binding.json"))
    grant = read(lane/"shape_v6_grant.json")
    steps = sequence(doc)
    init = result["phases"][0]
    cap = inp.native_cart[1]-inp.native_cart[0]
    scratch,_ = inp.native_sequence(nm)
    cap = min(cap,scratch[1]-scratch[0])
    dense = dense_remote(inp,layout,clocks,timed,lane)
    old = read(lane/"decision_offset_main.json")
    packed = {}
    for early in (True,False):
        packed[early] = list(expert(inp,layout,clocks,early))
        for g in packed[early]:
            if g["actions"] != old["layers"][g["layer"]][g["role"]]["selected" if early else "control"]:
                raise ValueError("changed packed ABI")
    levels = [cap,cap//2]
    by_limit = {n:list(native(inp,nm,n,init)) for n in levels}
    for groups in [*dense,*packed.values(),*by_limit.values()]:
        annotate(groups)
    bootstrap = [g for g in by_limit[cap] if g["bootstrap"]]
    opts = []
    for n in levels:
        calls = [g for g in by_limit[n] if not g["bootstrap"]]
        for early in (True,False):
            for d,known in enumerate(dense):
                opts.append((f"{n}/{int(early)}/{1-d}",calls+known+packed[early]))
    kwargs = dict(model=model, grant=grant, control=control, windows=layout, repeats=3,
                  prefix_ticks=sum(p["ticks"] for p in result["phases"][:2]),
                  scale=sum(range(1,doc["top_k"]+1)),seconds=0.25)
    # Production board comparison locks prefill ownership. Exploration uses
    # the same policy and alternative prices, with retention unfrozen.
    trials = {}
    for name,choices,overrides in [
            ("",opts,dict(lock=True)),("_tight",opts[4:],dict(lock=True)),
            ("_serial",opts[::2],dict(lock=True,contention=65536)),
            ("_free",opts,dict(lock=False)),("_timeout",opts,dict(lock=True,seconds=0))]:
        policy = wp.seal(steps,choices,**(kwargs|overrides))
        audit = policy["selection"]
        label = audit["rows"][audit["index"]]["label"]
        n,early,dense_early = map(int,label.split("/"))
        totals,end = checked_live(policy,result,doc,model,grant)
        if name!="_free" and any(x["sd"]!=p["sd_bytes"] for x,p in zip(totals,result["phases"][2:])):
            raise ValueError("SD mismatch")
        trials[name or "reference"] = dict(selected=label,index=audit["index"],status=audit["status"],
            scores=[r["wall"] for r in audit["rows"]],slots=len(policy["placement"]["slots"]),
            observed_demand_replay=totals,modeled_ticks=end)
        print(name or "reference",label,audit["status"],len(policy["placement"]["slots"]),totals)
        if name in ("","_tight","_serial"):
            records = by_limit[n]+packed[bool(early)]
            guest = dict(schema="tick-whole-v1",image=doc["image"],groups=records,
                         layout=layout,native_capacity=n)
            save(out/("whole_v6"+name+".json"),guest)
            save(out/("whole_compact"+name+".json"),dict(guest,groups=compact(records)))
        if name in ("","_free"):
            save(out/("policy"+name+".json"),dict(policy,bootstrap=compact(bootstrap)))
    save(out/"trials.json",trials)


if __name__=="__main__":
    target = Symbols(sys.argv[5]) if len(sys.argv)>5 else None
    produce(*map(Path,sys.argv[1:5]),link=target)


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
