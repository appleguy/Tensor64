"""Two closed cohorts of the same already admitted Flow visit. No extra tokens."""
from dataclasses import replace,asdict
import sys,json
from pathlib import Path
import model_n1 as m
from precision_n1 import trace
from codesign.tick_e2e import joint_assembly as assembly, joint_homes as h
from codesign.tick_e2e.joint_horizon import Stage,select_horizon
from codesign.tick_e2e.joint_precision import Precision,Geometry


def cohorts(w):
    groups=assembly.groups(w)
    cut=len(groups)//2
    last=groups[cut-1][1][-1]
    events={e.id:e for e in w.model.graph.events}
    # Close the first eight pairs and their entire CPU dependency cone.
    before=set()
    queue=[last,w.entry,*w.known]
    while queue:
        key=queue.pop()
        if key not in before:
            before.add(key)
            queue.extend(events[key].prerequisites)
    assigned=set()
    for i,chunk in enumerate((groups[:cut],groups[cut:])):
        ids=tuple(name for keys,users,positions in chunk for name in keys)
        reqs=tuple(r for r in w.requests if r.id in ids)
        part=before if not i else (set(events)-before)|{w.entry,*w.known}
        keep=part-{w.boundary}
        assert all(u in keep for r in reqs for u in r.consumers)
        sub=[]
        for e in events.values():
            if e.id in keep:
                # Removed prerequisites have completed at the explicit close.
                deps=tuple(dict.fromkeys(p if p in keep else w.entry if e.id in w.known
                                        else w.known[0] for p in e.prerequisites))
                sub.append(replace(e,prerequisites=deps))
        tails=tuple(sorted(keep-{k for e in sub for k in e.prerequisites}))
        sub.append(replace(events[w.boundary],prerequisites=tails))
        prices={k:v for k,v in w.model.event_prices.items() if k in keep}
        assert not assigned.intersection(prices)
        assigned.update(prices)
        model=replace(w.model,identity=w.model.identity+f".part{i}",graph=m.Graph(tuple(sub),complete=True),
                      event_prices=prices,bindings={k:v for k,v in w.model.bindings.items() if k in keep})
        mask=tuple(("cart",r.band.id) for r in reqs)
        carry=tuple(c for c in w.carry if (c.space,c.band.id) in mask)
        loads=tuple(load for load in w.assembly.loads if load[0] in ids)
        waits=tuple((key,k) for key,k in w.assembly.waits if k in ids)
        assert all((key in keep)==(k in ids) for key,k in w.assembly.waits)
        assert tuple(r.id for r in reqs)==ids
        yield replace(w,model=model,requests=reqs,carry=carry,eligible=w.eligible.intersection(ids[1:]),
                    policy=replace(w.policy,keep=mask),assembly=assembly.Assembly(loads,waits))
    assert assigned==set(w.model.event_prices)


def run(config):
    visit=m.layer(m.shape.routes()[0][0]["visits"][0])(2)
    stride=m.timing.SLOT
    size,={b-a for a,b in visit.grants["rdram"].windows}
    width=len(visit.grants["rdram"].windows)
    assert config["slots"]==68 and width==4
    pool=stride*config["slots"]
    options=tuple((name,tuple((i*stride,i*stride+size) for i in slots))
                  for name,slots in config["layouts"].items())
    spec=Precision(Geometry(**config["geometry"]),((0,pool),)*width,options,trace,
                   config["prices"],config["seconds"],((0,stride-size),)*width)
    steps=[Stage(w,(),(h.Program("flow",(),(),((),)*len(w.requests)),),spec) for w in cohorts(visit)]
    result=select_horizon(steps)
    print("N1",result.audit["status"],result.audit["rows"][result.audit["index"]])
    issued=[]
    for w,p,d in result.waves:
        record=m.compile_arm(w,p)
        assert record["actions"]==d["actions"]
        issued.append(record)
    assert sum(r["traffic"]["pi_bytes"] for r in issued)==1320960
    assert sum(r["traffic"]["pi_calls"] for r in issued)==43
    assert all(r["traffic"]["sd_calls"]==0 for r in issued)
    assert [f["id"] for r in issued for f in r["fragments"]]==[r.id for r in visit.requests]
    print("N1 cohort sizes",[(len(r["fragments"]),len(r["consumers"]),r["ticks"]) for r in issued])
    return dict(audit=result.audit,waves=issued,rows=dict(result.state.rows))


if __name__=="__main__":
    config,out=map(Path,sys.argv[1:])
    s=json.dumps(run(json.loads(config.read_text())),indent=2)
    if out.exists():
        assert out.read_text()==s
    else:
        with out.open("x") as f:
            f.write(s)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
