"""Bounded F2 checks using original route, consumer DAG and optional C callback logs."""
import json,sys
from dataclasses import replace
from pathlib import Path
import unittest
import model_n1 as m
from codesign.tick_e2e import test_joint_residency, test_horizon_residency

def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("unsafe wave accepted")

def exercise(root):
    route=m.shape.routes()[0][0]["visits"]
    visit=m.layer(route[0])
    w=visit(2)
    active,base,audit=m.j.plan(w,refine=False)
    narrow=visit(1)
    tight=m.j.plan(narrow,refine=False)[0]
    # Only the test sees the saved later visits. Full token replay cannot
    # contribute to the chosen timing or policy.
    original=m.layer(route[0],suffix=route[1:])(2)
    changed=m.layer(route[0],suffix=[list(reversed(row)) for row in route[1:]])(2)
    assert w==original==changed
    assert len(w.assembly.loads)==32 and len(w.requests)==43
    assert len(w.assembly.waits)==8
    assert len(w.model.event_prices)==75
    assert sum(len(load)>1 for load in w.assembly.loads)==11
    print("unchanged real slice after replacing future visits",audit)
    doc=json.loads((root/"model_n1.json").read_text())
    times=json.loads((root/"model_tick.json").read_text())
    header=(root/"model_actions.inc").read_text()
    for name,arm,p in (("serial",w,base),("early",w,active),("tight",narrow,tight)):
        key="jg_n1_"+name
        record=m.compile_arm(arm,p)
        assert json.loads(json.dumps(record))==doc[key]
        assert json.loads(json.dumps(m.timeline(p)))==times[name]
        assert m.j.array(key,record["actions"]) in header
        assert p.traffic.pi_bytes==1320960 and not p.traffic.sd_calls
        assert p.witness[p.decision+".commit"].end==p.result.makespan
        assert all(r.space=="cart" for r in p.next_carry)
        by_id={t.id:t for t in p.transfers}
        for load in arm.assembly.loads:
            ids=[by_id[k] for k in load]
            end=max(p.witness[t.events["ram_ready"]].end for t in ids)
            assert end<=p.witness[ids[0].consumers[0]].start
            assert sum(t.band.pi_bytes for t in ids)==m.timing.SLOT-32
            for t in ids:
                assert p.witness[t.events["ram_release"]].start>=p.witness[t.consumers[-1]].end
                assert p.witness[t.events["ram_release"]].end<=p.witness[p.decision+".commit"].start
    assert active.result.makespan<base.result.makespan==tight.result.makespan
    # Dropping one backing fragment, pretending an SD service, stale source
    # mapping, short grant and releasing under a real reader all fail.
    reject(lambda:m.j.plan(replace(w,carry=w.carry[:-1])))
    req=replace(w.requests[0],sd=w.requests[0].pi)
    reject(lambda:m.j.plan(replace(w,requests=(req,*w.requests[1:]))))
    moved=replace(w.carry[0],address=w.carry[1].address)
    reject(lambda:m.j.plan(replace(w,carry=(moved,*w.carry[1:]))))
    reject(lambda:m.j.plan(replace(w,assembly=replace(w.assembly,loads=w.assembly.loads[1:]))))
    small=replace(narrow.grants["rdram"],windows=narrow.grants["rdram"].windows[:1])
    reject(lambda:m.j.plan(replace(narrow,grants={**narrow.grants,"rdram":small})))
    reject(lambda:m.j.emit(replace(w,eligible=frozenset()),active))
    def stripped(child,dep):
        graph=replace(active.graph,events=tuple(
            replace(e,prerequisites=tuple(k for k in e.prerequisites if k!=dep))
            if e.id==child else e for e in active.graph.events))
        m.j.emit(w,replace(active,graph=graph))
    first=active.transfers[0]
    reject(lambda:stripped(first.events["ram_release"],first.consumers[-1]))
    reject(lambda:stripped(first.consumers[0],first.events["ram_ready"]))
    user,key=w.assembly.waits[0]
    reject(lambda:stripped(user,key+".ram_ready"))
    reject(lambda:stripped("r41.end","r40.end"))
    reject(lambda:stripped("b103.pi_join",first.events["ram_release"]))
    print("source, grant, SD, fragment, wait, consumer, overlap and release negatives passed")
    return doc

def check_host(doc,logs):
    lines=[line.split(",") for line in (logs/"joint_model_n1_host.log").read_text().splitlines()]
    for name,d in doc.items():
        expected=[]
        pending=False
        for i,op,cart,ram in d["actions"]:
            r=d["fragments"][i]
            assert [cart,ram]==[r["cart"],r["ram"]]
            if op=="PI_ISSUE":
                pending=True
                expected.append(["PI",name,str(i),r["id"],str(r["load"]),str(r["offset"]),
                                 "%08x"%r["source"],"%08x"%r["address"],str(r["bytes"])])
            if op=="PI_JOIN_RESTORE":
                pending=False
                expected.append(["JOIN_RESTORE",name,str(i)])
            if op=="USE":
                for u in r["users"]:
                    if not any(u in other["users"] for other in d["fragments"][i+1:]):
                        expected.append(["USER",name,u,"pending="+str(int(pending))])
            if op=="RELEASE":
                expected.append(["RELEASE",name,str(i)])
        assert expected==[r for r in lines if r[1]==name and r[0] in ("PI","JOIN_RESTORE","USER","RELEASE")]
        print(name,len(expected),"C callbacks matched")
    assert len([r for r in lines if r[0]=="RETAIN"])==2

if __name__=="__main__":
    doc=exercise(Path(sys.argv[1]))
    if len(sys.argv)>2:
        check_host(doc,Path(sys.argv[2]))
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(module)
                             for module in (test_joint_residency,test_horizon_residency))
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
