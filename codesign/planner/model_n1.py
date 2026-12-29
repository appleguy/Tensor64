"""Compile a single admitted N1 visit using Sim's real PI, CPU and RSP events."""
from dataclasses import replace
from pathlib import Path
import json,sys
import build,flow,shape,tick,timing,n1_tick_workload
from codesign.tick_e2e import joint_residency as jr, joint_guest as j
from codesign.tick_e2e.joint_assembly import Assembly
from codesign.tick_e2e.event_ir import Event,Graph
from codesign.tick_e2e.workload import ModelWorkload

def layer(route, *, suffix=None):
    """Flow requires a token. Supply no subsequent router observations."""
    s=shape.Shape()
    if suffix is None:
        suffix=[route]*(shape.SITES-1)
    f=flow.Flow(s,[[route,*suffix]],set(),68)
    identity="n1.first_visit"
    source=n1_tick_workload.adapt(f,identity=identity)
    machine,_=tick.tasks(f)
    spans=build.bookings(f,machine)
    ev={e.id:e for e in source.graph.events}
    order=f.members[0]
    assert [name for name,_ in order]==[f"{shape.LAYERS[0]}.x{k}" for k in route]
    pairs=[i for i,x in enumerate(machine.rsp) if x[2]==timing.speed.PAIR][:len(f.needs[0])]
    users=[f"r{i}.end" for i in pairs]
    lo=machine.launches[pairs[0]][1]
    hi=next(c for n,c in machine.tick_at if n==len(pairs))
    work={f"c{i}" for i in range(lo,hi+1)}
    work.update(k for k in ev if k.startswith("r") and pairs[0]<=int(k[1:].split(".")[0])<=pairs[-1])
    uses={}
    for obj,index in order:
        load=f.loads[index]
        records=[u for u in f.uses if u.first<=index<=u.load]
        assert records and all(u.step==load.step and u.obj==obj for u in records)
        use=tuple(users[u.end-build.key_pair(0,0)-1] for u in records)
        last=pairs[users.index(use[-1])]
        assert spans[index][3]==machine.rsp[last][1]
        uses[index]=use
    batches=[]
    descriptors=[]
    consumed={}
    for move,(_,_,idx,n) in enumerate(machine.bus):
        if idx not in uses:
            continue
        key=f"b{move}"
        gap=f"g{move}"
        meta=source.bindings[key]
        load=f.loads[idx]
        part=consumed.get(idx,0)
        if not part:
            batches.append([])
        batches[-1].append(key)
        consumed[idx]=part+1
        addr=load.cards[part]
        offset=sum(load.lengths[:part])
        assert (meta["load"],meta["object"],meta["step"],meta["token"])==(idx,load.obj,load.step,load.token)
        assert tuple(meta["backing_fragments"])==load.cards
        assert n==load.lengths[part]==ev[key].size.value
        assert ev[gap].prerequisites==(key,)
        assert (addr,n)==shape.transfers(s.obj[load.obj])[part]
        yield_row=dict(load=idx,object=load.obj,step=load.step,token=load.token,
                       offset=offset,source=addr,bytes=n,users=uses[idx],id=key,
                       part=part,gap=gap,inputs=ev[key].prerequisites)
        descriptors.append(yield_row)
    assert list(consumed)==[idx for _,idx in order]
    assert all(consumed[i]==len(f.loads[i].cards) for i in consumed)
    bus={d["id"] for d in descriptors}
    gap_keys={d["gap"] for d in descriptors}
    assert all(set(d["inputs"])&gap_keys==({descriptors[i-1]["gap"]} if i else set())
               for i,d in enumerate(descriptors))
    external={k for d in descriptors for k in d["inputs"] if k not in gap_keys}
    assert not external.intersection(work)
    waits=[]
    base=[]
    prices={}
    for e in source.graph.events:
        if e.id not in work:
            continue
        waits.extend((e.id,k) for k in e.prerequisites if k in bus)
        external.update(set(e.prerequisites)-work-bus)
        deps=tuple(k for k in e.prerequisites if k not in bus)
        base.append(replace(e,prerequisites=deps or ("route",)))
        prices[e.id]=source.event_prices[e.id]
    assert all(k.startswith(("c","r","g")) for k in external)
    # The first visit starts at a cut after the dense prefix and router.
    events=[Event("entry","entry",(),(),identity)]
    events.extend(Event(k,"external_complete",("entry",),(),identity) for k in sorted(external))
    events.append(Event("route","admitted",("entry",*sorted(external)),(),identity))
    events.extend(base)
    events.append(Event("done","handback",(users[-1],f"c{hi}"),(),identity))
    bindings={d["id"]:d for d in descriptors}
    model=ModelWorkload(Graph(tuple(events),complete=True),prices,identity,bindings)
    reqs,carry,eligible=[],[],set()
    for i,d in enumerate(descriptors):
        k=d["id"]
        identity_key=f'{d["object"]}@{d["offset"]}+{d["bytes"]}'
        band=jr.CatalogSpan(identity_key,s.manifest["export_sha256"],d["object"],d["bytes"],d["source"])
        reqs.append(jr.Request(k,band,"route",d["users"],None,source.event_prices[k],source.event_prices[d["gap"]]))
        carry.append(jr.Resident("cart",band,d["source"],"catalog."+identity_key,"admitted.catalog"))
        if i and d["users"]!=descriptors[i-1]["users"]:
            eligible.add(k)
    assert len(order)==2*len(pairs)
    for i,u in enumerate(users):
        assert max(idx for idx in uses if u in uses[idx])+1==f.needs[0][i]
    assembly=Assembly(tuple(tuple(x) for x in batches),tuple(waits))
    width=len(order)//len(pairs)
    sizes={s.obj[o].bytes for o,_ in order}
    size,=sizes
    assert size<timing.SLOT
    grant=lambda windows:jr.Grant(tuple(windows),align=8,guard_before=0,guard_after=0)
    # Grant exactly the acknowledged spans, no permission to issue SD.
    cart=grant([(d["source"],d["source"]+d["bytes"]) for d in descriptors])
    def wave(banks):
        if not 0<banks*width<=f.slots:
            raise ValueError("outside Flow pool")
        ram=grant([(i*timing.SLOT,i*timing.SLOT+size) for i in range(width*banks)])
        return j.Wave(model,tuple(reqs),{"cart":cart,"rdram":ram},tuple(carry),
            jr.Policy(mode="fixed",keep=tuple(("cart",r.band.id) for r in reqs)),
            frozenset(eligible),{},assembly=assembly)
    return wave

def compile_arm(w,p):
    rows=j.emit(w,p)
    model=replace(w.model,graph=p.graph,event_prices=p.event_prices,bindings=p.bindings)
    replay=model.replay(witness=p.witness,resource_attribution=True)
    assert replay["makespan_ticks"]==p.result.makespan
    placements={a.id:a for a in p.reservations}
    fragments=[]
    ram=[]
    selected={i:(cart,slot) for i,op,cart,slot in rows if op=="PI_ISSUE"}
    for i,t in enumerate(p.transfers):
        d=w.model.bindings[t.id]
        dest=placements[t.ram]
        assert placements[t.cart].address==d["source"]
        ram.append(dest.range)
        cart,slot=selected[i]
        assert slot==i and w.grants["cart"].windows[cart]==placements[t.cart].range
        fragments.append(dict(d,request=i,address=dest.address,cart=cart,ram=slot))
    assert p.traffic.pi_bytes==sum(d["bytes"] for d in fragments) and not p.traffic.sd_bytes
    assert len(p.next_carry)==len(w.carry)
    return dict(actions=rows,fragments=fragments,consumers=list(dict.fromkeys(
                 u for d in fragments for u in d["users"])),
                pool=w.grants["rdram"].windows,grants=dict(cart=w.grants["cart"].windows,rdram=ram),
                ticks=p.result.makespan,traffic=vars(p.traffic),waits=w.assembly.waits)

def timeline(p):
    return dict(ticks=p.result.makespan,intervals={e.id:[p.witness[e.id].start,p.witness[e.id].end]
                for e in p.graph.events},dependencies={e.id:e.prerequisites for e in p.graph.events},
                resources={e.id:e.resources for e in p.graph.events if e.resources},
                prices={k:q.value for k,q in p.event_prices.items()},
                handback=[dict(id=r.band.id,source=r.address,ready=r.ready_event,
                               lease=r.lease) for r in p.next_carry])

def generate(out):
    visit=layer(shape.routes()[0][0]["visits"][0])
    wide,tight=visit(2),visit(1)
    active,serial,audit=j.plan(wide,refine=False)
    limited,_,_=j.plan(tight,refine=False)
    print(audit)
    doc={}
    header=[]
    for label,w,p in (("serial",wide,serial),("early",wide,active),("tight",tight,limited)):
        name="jg_n1_"+label
        d=doc[name]=compile_arm(w,p)
        header.append(j.array(name,d["actions"]))
        print(name,d["ticks"],d["traffic"],len(d["consumers"]))
    with (out/"model_tick.json").open("x") as f:
        json.dump(dict(image=wide.requests[0].band.image,serial=timeline(serial),
                       early=timeline(active),tight=timeline(limited)),f)
    assert active.result.makespan<serial.result.makespan
    assert doc["jg_n1_tight"]["actions"]==doc["jg_n1_serial"]["actions"]
    for name,data in (("model_n1.json",json.dumps(doc,indent=2)+"\n"),("model_actions.inc","".join(header))):
        with (out/name).open("x") as f:
            f.write(data)
if __name__=="__main__":
    generate(Path(sys.argv[1]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
