"""Compile conditional ordinary LIST windows from deployed V6 packet descriptors."""
from dataclasses import replace
from pathlib import Path
import sys
import joint_v8 as v
from codesign.tick_e2e import joint_guest as j, joint_residency as jr, joint_ring as rr
from codesign.tick_e2e.inventory import Quantity


def wave(layer, reqs, *, first=0, close=True, depth=4, penalty=0, ram=(0,65536)):
    def estimate(n):
        return Quantity(n,"cp0_tick","model","conditional LIST control")
    selected=tuple(replace(r,join=estimate(r.join.value+1000)) for r in reqs)
    keys=[u for r in selected for u in r.consumers]
    model=v.workload("rolling"+reqs[0].id,selected,{k:layer[1][k] for k in keys},
                     {k:layer[5][k] for k in keys})
    pages=[0x12000800+i*0x8000 for i in range(4)]
    ring=rr.Ring((0x12000000,0x12020000),(0x1fff0800,0x1fff0c00),16,4,depth,
                 2000,300,234938,penalty,True,first,close,prepare=1000)
    grants={"cart":v.grant([(a,a+0x7000) for a in pages]),"rdram":v.grant([ram])}
    return j.Wave(model,selected,grants,(),jr.Policy(mode="fixed"),
                  frozenset(r.id for r in selected[1:]),{r.id:estimate(500) for r in selected},ring=ring)


def tables(layers,counts):
    result=[]
    for tag,index,sectors in (("q4",1,37),("half",3,53)):
        layer=layers[index]
        requests=[r for _,batch in v.batches(layer[2]) for r in batch]
        for n in counts:
            w=wave(layer,requests[:n])
            assert len(w.requests)==n
            assert [r.band.sd_sectors for r in w.requests]==(([56]*16+[sectors]*12)*4)[:n]
            selected,base,_=j.plan(w,refine=False)
            for arm,p in (("serial",base),("rolling",selected)):
                rows=j.emit(w,p)
                assert rr.verify(w,p,rows)==(1 if arm=="serial" else min(4,n))
                name="jg_roll_"+tag+"_"+arm+("" if n==28 else "_n"+str(n))
                print(name,len(rows),p.result.makespan)
                result.append(j.array(name,rows))
    return "\n".join(result)


def put(path,content):
    if path.is_symlink() or path.exists():
        if path.read_text()!=content:
            raise ValueError("artifact mismatch "+str(path))
    else:
        with path.open("x") as f:
            f.write(content)


if __name__=="__main__":
    layers=v.descriptors(Path(sys.argv[1]))
    out=Path(sys.argv[2])
    put(out/"ring_actions.inc",tables(layers,[28]))
    put(out/"ring_tails.inc",tables(layers,[1,3,17,65,73]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
