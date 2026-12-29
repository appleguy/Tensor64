"""Check emitted records against Flow, its independent Tick adaptation and guarded lifetimes."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import flow
import n1_tick_workload
import shape
import timing
from codesign.tick_e2e import placement, shape_placement as sp
from codesign.tick_e2e.event_ir import Graph, Event
import pass_n1


def require(ok, message):
    if not ok:
        raise ValueError(message)


def oracle(s, routes):
    f = flow.Flow(s,[routes],set(),68)
    work = n1_tick_workload.adapt(f, identity="n1.token.0")
    volumes, calls = Counter(), Counter()
    fragments = defaultdict(list)
    for ev in work.graph.events:
        if ev.id not in work.bindings:
            continue
        binding = work.bindings[ev.id]
        idx = binding["load"]
        kind = s.obj[binding["object"]].kind
        source = binding["backing_fragments"][len(fragments[idx])]
        size = ev.size.value
        fragments[idx].append((source,size))
        volumes[kind] += size
        calls[kind] += 1
    for j, load in enumerate(f.loads):
        require(fragments[j] == list(zip(load.cards,load.lengths,strict=True)), "Tick/Flow cuts")
    uses = {u.load:u for u in f.uses if s.obj[u.obj].kind=="expert"}
    require(len(uses)==sum(map(len,routes)), "unexpected Flow carry")
    return f, fragments, uses, volumes, calls


def verify(s, ref, plan, slots):
    f, cuts, uses, volumes, calls = ref
    model, grant, values, transient = pass_n1.inputs(s,slots)
    require((plan["model"],plan["grant"],plan["transient"],plan["arena"]) ==
            (model,grant,transient,[0,slots*timing.SLOT]), "grant/model")
    layout = plan["placement"]
    sp.check(model,grant,values,layout)
    retained, buffers, events = {}, [], []
    hits = saved = saved_calls = pi = transfers = 0

    def event(name):
        pred = (events[-1].id,) if events else ()
        events.append(Event(name,"boundary",pred,(),"n1"))
        return name

    for v,(visit,members) in enumerate(zip(plan["visits"], f.members, strict=True)):
        i = v % len(shape.LAYERS)
        require((visit["visit"],visit["layer"])==(v,i),"layer")
        ids = layout["layers"][i]["slots"]
        requests = 0
        actions = iter(visit["actions"])
        pair = []
        for rank,(obj,(name,index)) in enumerate(zip(visit["objects"],members,strict=True)):
            use = uses[index]
            require(obj["object"] == name == use.obj and name.startswith(shape.LAYERS[i]+".x")
                    and obj["rank"]==rank and obj["consumer"]==use.end,"identity or consumer")
            slot = retained.get(name)
            hit = slot is not None
            if v < len(shape.LAYERS) and rank < len(ids):
                slot = ids[rank]
                retained[name] = slot
            base,end = transient[rank%2] if slot is None else layout["slots"][slot]["payload"]
            require((obj["base"],obj["slot"],obj["hit"],obj["retain"]) ==
                    (base,slot,hit,slot is not None),"unacknowledged owner")
            if rank%2==0:
                start = event(f"acquire.{use.end}")
            if hit:
                hits += 1
                saved += end-base
                saved_calls += len(cuts[index])
            else:
                guard = (timing.SLOT-(end-base))//2
                last = f"handback.{i}" if slot is not None else f"end.{use.end}"
                buffers.append(placement.Buffer(f"{v}.{name}",timing.SLOT,16,start,last,
                                                 fixed_address=base-guard))
            cursor = 0
            for frag,(source,n) in zip(obj["fragments"],cuts[index],strict=True):
                j = requests
                require(frag==dict(request=j,source=source,bytes=n,offset=cursor),"fragment identity")
                if not hit:
                    for op in ("PI_ISSUE","PI_JOIN_RESTORE"):
                        require(next(actions,None)==[j,op,j,j],"PI order")
                    pi += n
                    transfers += 1
                cursor += n
                requests += 1
                pair.append(j)
            require(cursor==end-base==s.obj[name].bytes,"incomplete assembly")
            if rank%2:
                for op in ("USE","RELEASE"):
                    for j in pair:
                        require(next(actions,None)==[j,op,j,j],"pair use/release")
                event(f"end.{use.end}")
                pair = []
        require(not pair and next(actions,None) is None,"trailing actions")
        done = v+len(shape.LAYERS)>=len(f.members)
        require(visit["handback"]==(ids if done else []),"premature release")
        if done:
            event(f"handback.{i}")
            retained = {o:k for o,k in retained.items() if k not in ids}
    require(not retained and pi+saved==volumes["expert"] and
            transfers+saved_calls==calls["expert"],"traffic reconciliation")
    graph = Graph(tuple(events),complete=True)
    placement.verify(graph,[e.id for e in events],buffers,slots*timing.SLOT,
                     {b.name:b.fixed_address for b in buffers})
    return dict(hits=hits,expert_pi=pi,calls=transfers,saved=saved,
                total_if_other_unchanged=sum(volumes.values())-saved)


def run(root):
    s = shape.Shape()
    routes = shape.routes()[0][0]["visits"]
    ref = oracle(s,routes)
    print("Flow",ref[-2],ref[-1])
    for slots, filename in [(68,"pass_n1.json"),(34,"pass_n1_tight.json")]:
        p = json.loads((root/filename).read_text())
        require(p==pass_n1.compile_token(s,routes,slots),"producer output")
        print(filename, verify(s,ref,p,slots))
        changed = [*routes[:-1],list(reversed(routes[-1]))]
        alt = pass_n1.compile_token(s,changed,slots)
        require(p["visits"][:-1]==alt["visits"][:-1] and
                p["visits"][-1]!=alt["visits"][-1],"future affected prefix")
        first, other = p["visits"][:2]
        a,b = first["objects"][0],other["objects"][0]
        try:
            pass_n1.admit(s,p,len(shape.LAYERS),routes[len(shape.LAYERS)],{a["object"]:b["slot"]})
        except ValueError:
            pass
        else:
            raise AssertionError("cross-layer carry")
        for row,key,bad in [(a,"object",b["object"]),
                            (a["fragments"][0],"source",b["fragments"][0]["source"]),
                            (first,"handback",[0]),(a,"hit",True)]:
            old,row[key] = row[key],bad
            try:
                verify(s,ref,p,slots)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted corruption "+key)
            finally:
                row[key] = old
    print("PASS")


if __name__=="__main__":
    run(Path(sys.argv[1]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
