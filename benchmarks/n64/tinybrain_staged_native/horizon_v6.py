"""Mixed V6 adapter for the shared ordered guest. Conditional link and carry inputs."""
import json
from dataclasses import replace
from pathlib import Path
import sys
import precision_v6 as pv
import joint_v8 as v
import joint_placement_v8 as placement
from codesign.tick_e2e import joint_guest as j, joint_residency as jr


from codesign.tick_e2e.joint_horizon import Stage,Hold,select_horizon
from codesign.tick_e2e import joint_precision as jp, joint_homes as h


def matched(stages):
    arms={}
    for name in ("serial","early"):
        inputs=[replace(s,allow_early=name=="early") for s in stages]
        arms[name]=select_horizon(inputs)
    for (_,_,a),(_,_,b) in zip(arms["serial"].waves,arms["early"].waves,strict=True):
        assert sorted(a["actions"])==sorted(b["actions"])
    return arms


def attention_stages(timed,lane,nm,*,offsets=(0,704,1792),dirty=0):
    cfg=json.loads((lane/"precision_config.json").read_text())
    cfg["offsets"]=list(offsets)
    if dirty:
        cfg["prices"]["dirty_end"]=dirty
    q,homes,prog,spec,sample,_=pv.inputs(timed,nm,cfg)
    ordered=pv.av.catalog()
    score=json.loads((timed/"fixed-slots/JOINT-ATTENTION-SCORE.json").read_text())
    phase=score["serial"]["captures"]["joint-attention-serial"]["result"]["phases"][3]
    prices=pv.resident_attention_prices(phase,ordered,pv.av.project_ticks(timed),sample[-1])
    matrix=ordered[1]
    k=pv.av.wave(matrix,prices[len(q.requests):len(q.requests)+len(matrix)],spec.layouts[0][1])
    assert all(r.band.role=="k" for r in k.requests)
    qbase=nm["tile"][0]+2*768*4
    kbase=qbase+768*4
    # Q and K reuse the input, but project_matrix ends with tb_pk_drain.
    # First-band pricing already includes the load. Replay its memory
    # accesses inside that interval without adding another service charge.
    ktrace=pv.activity(nm,sample,cfg["maintenance"],output=kbase,upload=True)
    stages=(Stage(q,tuple(homes),(prog,),spec,
                  (Hold("q",qbase,kbase,("attention",)),)),
            Stage(k,tuple(homes),(replace(prog,uses=((),)*len(k.requests)),),replace(spec,trace=ktrace),
                  (Hold("k",kbase,kbase+64*len(k.requests)*4,("attention",)),)))
    return stages


def expert_trace(w,p,d):
    # Only the PI span and destination cache maintenance have scoped addresses.
    placed={r.id:r for r in p.reservations}
    for t in p.transfers:
        addr=placed[t.ram].address
        post=p.witness[t.id+".post"]
        pi=p.witness[t.events["pi_issue"]]
        yield jp.Access(post.start,post.end,"flush",addr,t.band.pi_bytes)
        yield jp.Access(pi.start,pi.end,"PI",addr,t.band.pi_bytes)


def observed(timed):
    cap,=json.loads((timed/"fixed-slots/DOWN-ACTIVE-SCORE.json").read_text())["captures"].values()
    return cap["result"]["phases"][2]


def expert_waves(layers,doc,slot,ram,layer,expert,*,ack):
    base,size=slot
    cart=v.grant([(base,base+size)])
    halves=[]
    for down in (False,True):
        cold=v.retained(layers[layer],expert,down,f"L{layer}.E{expert}."+("down" if down else "gu"),
                  description=doc,slot=slot,cart=cart,ram=ram)
        positions={k:x for _,k,x in cold.policy.fixed_addresses}
        carry=tuple(jr.Resident("cart",r.band,positions[r.band.id],"prefill."+r.id,
                      "resident.ack") for r in cold.requests)
        halves.append(replace(cold,grants={**cold.grants,"cart":cart},carry=carry,
                              eligible=frozenset(r.id for r in cold.requests[1:])))
    expected=tuple((c.band,c.address) for w in halves for c in w.carry)
    if ack!=expected:
        raise ValueError("incomplete or stale resident receipt")
    return halves


def receipt(doc,source,slot):
    # Conditional prior publication. The reader must supply actual receipts.
    return tuple((p.band,slot[0]+p.offset) for p in v.desc.expert_packets(doc,source))


def samples(timed,lane,ram):
    doc=v.desc.default()
    slots,starts=placement.load(lane/"placement.json",description=doc)
    pins=observed(timed)["resident_expert"]["pin"]
    layers=v.descriptors(timed)
    from collections import Counter
    routes=json.loads((timed/"staged-route/SIM-ROUTES.json").read_text())["positions"]
    for i in (4,10):
        batch=next((e,b) for e,b in v.batches(layers[i][2]) if pins[i]>>e&1)
        expert,source=batch
        fan=Counter(e for row in routes if row["phase"]==1 and row["layer"]==i for e in row["ids"])
        prefill=sorted(fan,key=lambda e:(-fan[e],e))[:starts[i+1]-starts[i]]
        assert sum(1<<e for e in prefill)==pins[i]
        slot=slots[starts[i]+prefill.index(expert)]
        ack=receipt(doc,source,slot)
        gu,down=expert_waves(layers,doc,slot,ram,i,expert,ack=ack)
        yield i,expert,gu,down


def put(path,value):
    if path.exists():
        if path.read_text()!=value:
            raise ValueError(f"output changed {path}")
    else:
        with path.open("x") as f:
            f.write(value)


def guest_plan(nm, head_rows, result):
    """Lower the chosen layout and every modeled attention role as one decision."""
    from joint_precision_v8 import ATTENTION_ROLES
    layout = result.state.layout
    if len(layout) not in (1, 2):
        raise ValueError("invalid linked landing count")
    primary = layout[0]
    # The linked ABI still describes the arena in primary-only mode. There is
    # no lease on this symbol unless the solver also supplied a second window.
    secondary = layout[1] if len(layout) == 2 else nm["hp_second"]
    arena = nm["jp_landing_arena"]
    size = nm["hp_second"][1] - nm["hp_second"][0]
    if (primary != (nm["buffer"][0], nm["buffer"][0]+size) or primary[1] > nm["buffer"][1] or
            not arena[0] <= secondary[0] < secondary[1] <= arena[1] or
            secondary[1]-secondary[0] != size):
        raise ValueError("attention schedule requires the original linked landings")
    chosen = result.audit["rows"][result.audit["index"]]
    doc = dict(schema="tick-precision-v1", model="V6", revision=pv.REVISION,
               image=v.PACKED_HASH, q4=pv.Q4, q8=pv.BLOB, status="link_candidate",
               candidate=chosen["label"], homes=dict(jp_landing_arena=arena,hp_second=secondary),
               actions=head_rows)
    for wave,plan,detail in result.waves:
        role, = {r.band.role for r in wave.requests}
        key = role+"_actions"
        if role not in ATTENTION_ROLES or key in doc:
            raise ValueError("guest supports one shared warm schedule per attention role")
        if tuple(wave.grants["rdram"].windows) != result.state.layout or j.emit(wave,plan) != detail["actions"]:
            raise ValueError("attention order or landing changed after planning")
        doc[key] = detail["actions"]
    for key, rows in doc.items():
        if key == "actions" or key.endswith("_actions"):
            if any(not 0 <= slot < len(layout) for _, _, _, slot in rows):
                raise ValueError("guest action uses an ungranted landing")
    return doc


def select_attention(timed,link,lane,out,*,dirty=0,conflict=None):
    """Search the linked arena at the alignment of this guest. Emit a build input."""
    nm = pv.link(link)
    lo,hi = nm["jp_landing_arena"]
    start,stop = nm["hp_second"]
    if start != lo:
        raise ValueError("supply a zero-offset scout link")
    offsets = range(0, hi-lo-(stop-start)+1, 64)
    stages = attention_stages(timed,lane,nm,offsets=offsets,dirty=dirty)
    if conflict is not None:
        stages = tuple(replace(s,precision=replace(s.precision,
                      prices={**s.precision.prices,"PI_SP_conflict":conflict})) for s in stages)
    result = select_horizon(stages,limit=len(offsets)*(1<<len(stages)))
    head = v.head(observed(timed),2)
    head = replace(head,grants={**head.grants,"rdram":result.waves[0][0].grants["rdram"]})
    doc = guest_plan(nm,j.emit(head,j.plan(head,refine=False)[0]),result)
    put(out,json.dumps(doc))
    decision = result.audit["rows"][result.audit["index"]]
    print("attention", len(result.audit["rows"]), result.audit["status"],
          "truncated",result.audit["truncated"],decision)
    return result


def emit(timed,link,lane,out):
    cfg=json.loads((lane/"precision_config.json").read_text())
    nm=pv.link(link)
    offset=nm["hp_second"][0]-nm["jp_landing_arena"][0]
    # The matched build fixes geometry. Joint address selection is exercised
    # separately on the supplied candidate layouts by horizon_examples.
    stages=attention_stages(timed,lane,nm,offsets=(offset,))
    w,spec=stages[0].wave,stages[0].precision
    phase=observed(timed)
    head=v.head(phase,2)
    head=replace(head, grants={**head.grants,"rdram":w.grants["rdram"]})
    hp=j.plan(head,refine=False)[0]
    for name,pair in matched(stages).items():
        _,plan,detail=pair.waves[0]
        actions=detail["actions"]
        data=dict(schema="tick-precision-v1",model="V6",revision=pv.REVISION,image=v.PACKED_HASH,
                  q4=pv.Q4,q8=pv.BLOB,status="link_candidate",candidate=spec.layouts[0][0],
                  homes=dict(jp_landing_arena=nm["jp_landing_arena"],hp_second=nm["hp_second"]),
                  actions=j.emit(head,hp),q_actions=actions)
        print("Q",name,plan.result.makespan,actions[:6])
        put(out/f"horizon_{name}.json",json.dumps(data))
    arrays={}
    for i,e,gu,down in samples(timed,lane,w.grants["rdram"]):
        ram=w.grants["rdram"]
        ep=jp.Precision(jp.Geometry(**cfg["geometry"]),ram.windows,(("linked",ram.windows),),
                         expert_trace,cfg["prices"],cfg["seconds"],((0,0),(0,0)))
        arms=matched(tuple(Stage(sub,stages[0].homes,(h.Program("linked",(),(),((),)*len(sub.requests)),),ep)
                           for sub in (gu,down)))
        for index,kind in enumerate(("gate","down_"+("q4" if i==4 else "half"))):
            for arm,result in arms.items():
                _,plan,detail=result.waves[index]
                actions=detail["actions"]
                key=f"jg_{kind}_resident_{arm}"
                print(i,e,key,plan.traffic.pi_bytes,plan.result.makespan,actions[:6])
                code=j.array(key,actions)
                assert arrays.setdefault(key,code)==code
    put(out/"horizon_expert.inc","\n".join(arrays.values()))


if __name__=="__main__":
    if sys.argv[1:2]==["--select-attention"]:
        import argparse
        p=argparse.ArgumentParser(description=select_attention.__doc__)
        for name in ("timed","link","lane","out"):
            p.add_argument(name,type=Path)
        p.add_argument("--dirty",type=int,default=0)
        p.add_argument("--conflict",type=int)
        select_attention(**vars(p.parse_args(sys.argv[2:])))
    else:
        emit(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
