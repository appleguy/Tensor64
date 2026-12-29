"""Independent handoff checks on host logs, real link maps and observed TBJT time cuts."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json,sys
from codesign.tick_e2e.joint_precision import Geometry,Access,metrics,split,choose,bind
from codesign.tick_e2e.precision_check import check
from codesign.tick_e2e.joint_residency import Grant
from precision_v6 import link,observed


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid candidate accepted")


def negatives():
    g=Geometry(0,2,128,32,16,2,8,4)
    work=[Access(0,1,"W",7,2),Access(1,2,"R",8,1),Access(2,3,"R",32,8),
          Access(3,4,"I",15,2),Access(4,5,"I",16,1),Access(5,6,"I",32,1),
          Access(6,7,"index",0,8),Access(7,15,"PI",124,8),
          Access(7,15,"SP",64,4),Access(15,16,"SP",124,4)]
    costs=metrics(g,work)
    check(g,work,costs)
    assert (costs["D_miss"],costs["D_hit"],costs["I_miss"],costs["I_hit"])==(3,1,3,1)
    assert costs["writeback"]==2 and costs["dirty_end"]==0
    assert costs["PI_SP_conflict"]==4 and costs["PI_SP_overlap"]==8
    assert [(x[3],x[4]) for x in split(g,work[7])]==[(0,3),(1,0)]
    short=[Access(0,1,"SP",0,4),Access(0,1,"PI",127,2)]
    tiny=metrics(g,short)
    check(g,short,tiny)
    assert tiny["PI_rows"]==2 and tiny["PI_SP_overlap"]==1 and "PI_SP_conflict" not in tiny
    reject(lambda:metrics(g,[work[0],Access(1,2,"invalidate",7,1)]))
    reject(lambda:metrics(g,[Access(0,1,"R",255,2)]))
    reject(lambda:check(g,work,{**costs,"D_hit":17}))
    w=SimpleNamespace(grants={"rdram":Grant(((8,24),(40,56)),align=8,guard_before=0,guard_after=0)})
    spec=SimpleNamespace(geometry=g,envelopes=((0,128),)*2,guards=((4,4),)*2)
    reject(lambda:bind(w,spec,((8,24),(24,40)),()))
    reject(lambda:bind(w,spec,((8,24),(40,56)),(("rdram",55,64),)))
    reject(lambda:bind(w,spec,((8,24),(112,128)),()))
    print("Cross-line cache, dirty eviction, index flush, bank crossing, half-open timing, alias and exclusion cases passed")


def read(p):
    return json.loads(p.read_text())


def original(s,l,h):
    doc=read(l/"precision_q8.json")
    source=(s/"joint_precision_q8.log").read_text()
    parts=source.split("ARM,")
    for row in parts[0].splitlines():
        if row.startswith("HOSTELF,"):
            addr,size,_,name=row.split(",")[1].split()
            if name in ("buffer","q8_ram"):
                assert [int(addr,16),int(size,16)]==doc["host_config"][name]
    routes=[]
    for name,log in zip(("one","two"),parts[1:],strict=True):
        arm=doc["arms"][name]
        rows=log.splitlines()
        assert rows[0]==name and "DONE,13,168,15c59f39,1,7145,7145" in rows
        routes.append(sorted(tuple(map(int,r.split(",")[1:])) for r in rows if r.startswith("ROUTE,")))
        calls=[r.split(",")[1:] for r in rows if r.startswith("PI,")]
        for (i,sector,count,offset,slot,addr),pkt,act in zip(calls,doc["packets"],
                [x for x in arm["actions"] if x[1]=="PI_ISSUE"],strict=True):
            assert (int(i),int(slot))==(act[0],act[3])
            assert (int(sector),int(count),int(offset))==(pkt["sector"],pkt["sectors"],pkt["pi_offset"])
            assert int(addr,16)-int(calls[0][-1],16)==arm["ram"][int(slot)][0]
            assert pkt["pi_bytes"]==pkt["padded_bytes"]==512*int(count)
    assert routes[0]==routes[1] and len(routes[0])==168 and "FAULT,retained" in source
    # A different executable is a diagnostic only, never an input to plan().
    pc=h.parent/"specialists/v6-weight-c128-20261227/routes/routes.tsv"
    with pc.open() as file:
        row=next(r for r in file if r.startswith("STEP\tsky\t8\tfree\t0\t"))
    data=list(map(int,row.split("\t")[7].split(",")))
    assert len(data)==4*len(routes[0])
    other=[(r[2:],tuple(data[4*i:4*i+4])) for i,r in enumerate(routes[0])]
    print("Q8 native ordered rows",len(routes[0]),"PC differences order incl membership",
          sum(a!=b for a,b in other),"membership",sum(set(a)!=set(b) for a,b in other))


def check_hosts(t,l,s):
    audit=read(l/"precision_witness.json")
    rows=audit["rows"]
    assert len(rows)==68 and not audit["truncated"]
    assert choose(rows,{"wall":1},0)==(0,"UNKNOWN")
    reference=None
    for tag,offset in (("control",0),("selected",1792),("dirty",704)):
        doc=read(l/f"precision_{tag}.json")
        if tag!="dirty":
            nm=link(next((s/f"precision-v8-{tag}/build").glob("*.nm")))
            for k,v in audit["linked"].items():
                assert list(nm[k])==(doc["homes"][k] if k=="hp_second" else v)
        log=(s/f"precision-v8-host-{tag}/attention-host.log").read_text()
        assert "b18 native STOP and cap passed" in log
        rows_c=log.partition("COMPLETE")[0].splitlines()
        homes=[int(x.split(",")[-1]) for x in rows_c if x.startswith("HOME,")]
        assert homes==[offset]*576
        order=[x for x in rows_c if not x.startswith("HOME,")]
        if reference is None:
            reference=order
        assert reference==order
        assert doc["homes"]["hp_second"][0]-doc["homes"]["jp_landing_arena"][0]==offset
    for spec in [audit,*audit["sensitivity"].values()]:
        def independent(r):
            return sum(weight*(r["wall"] if k=="wall" else r["metrics"].get(k,0))
                       for k,weight in spec["prices"].items())
        assert spec["index"]==min(range(len(rows)),key=lambda i:independent(rows[i]))
    assert not rows[audit["sensitivity"]["stress"]["index"]]["early"]
    print("All three host layouts agree except offsets; price choices verified")
    rom,project,pi,dma,fold=observed(t)
    assert [rom,project,pi]==audit["trace"]
    upper=pi[1]
    overlap=lambda r:max(0,min(upper["end"],r["end"])-max(upper["start"],r["start"]))
    assert all(project["start"]<=r["start"]<r["end"]<=project["end"] for r in dma+fold)
    print("TBJT successor PI envelope intersects project / DMA / folds",
          overlap(project),sum(map(overlap,dma)),sum(map(overlap,fold)),"ticks; busy lower bound 0")
    routes=read(t/"staged-route/SIM-ROUTES.json")["positions"]
    print("Separate TBJR position 23 layer zero",
          next(r["ids"] for r in routes if (r["phase"],r["position"],r["layer"])==(2,23,0)))


if __name__=="__main__":
    timed,lane,sol,historic=map(Path,sys.argv[1:])
    negatives()
    original(sol,lane,historic)
    check_hosts(timed,lane,sol)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
