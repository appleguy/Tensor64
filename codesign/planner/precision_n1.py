"""One observed Flow visit. Slot numbers are relative to its model pool only."""
import json,sys
from pathlib import Path
from dataclasses import asdict
import model_n1 as m
from codesign.tick_e2e import joint_homes as h
from codesign.tick_e2e.joint_precision import Access, Geometry, Precision


def trace(w,p,detail):
    # No CPU address tape in the visit. Bound SP consumption by each pair's
    # RSP interval, not an assertion of continuous DMA.
    placements={r.id:r for r in p.reservations}
    for t in p.transfers:
        r=placements[t.ram]
        pi=p.witness[t.events["pi_issue"]]
        yield Access(pi.start,pi.end,"PI",r.address,r.size)
        for user in t.consumers:
            use=p.witness[user]
            assert pi.end<=use.start<use.end<=p.witness[r.release].start
            yield Access(use.start,use.end,"SP",r.address,r.size)


def run(cfg):
    visit=m.layer(m.shape.routes()[0][0]["visits"][0])
    w=visit(2)
    width=len(w.grants["rdram"].windows)
    size,={b-a for a,b in w.grants["rdram"].windows}
    stride=m.timing.SLOT
    pool=cfg["slots"]*stride
    # Restrict to modeled Flow slots. No physical RDRAM base known.
    assert cfg["slots"]==68 and width==4 and size<stride
    alternatives=[]
    for name,indices in cfg["layouts"].items():
        windows=tuple((i*stride,i*stride+size) for i in indices)
        alternatives.append((name,windows))
    spec=Precision(Geometry(**cfg["geometry"]),((0,pool),)*width,tuple(alternatives),trace,
                   cfg["prices"],cfg["seconds"],((0,stride-size),)*width)
    program=h.Program("flow",(),(),((),)*len(w.requests))
    data,p=h.select(w,(),(program,),precision=spec)
    audit=data["precision"]
    result=audit["rows"][audit["index"]]
    assert p.traffic.pi_bytes==1320960 and p.traffic.sd_calls==0
    assert len(p.transfers)==43 and len({k for t in p.transfers for k in t.consumers})==16
    print("N1",audit["status"],result)
    return dict(precision=audit,config=cfg,traffic=asdict(p.traffic),actions=data["actions"],
                fragments=[(r.band.id,r.range) for r in p.reservations if r.space=="rdram"])

if __name__=="__main__":
    result=run(json.loads(Path(sys.argv[1]).read_text()))
    with Path(sys.argv[2]).open("x") as f:
        json.dump(result,f,indent=2)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
