"""Matched schedule, break-even and malformed-plan tests at the shared entry."""
import json,sys
from pathlib import Path
from dataclasses import replace
from pages_v8 import (A,B,phases,bind,price,bypass,descriptors,solve,j,pg,HZ,ticks)

def reject(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("unsafe plan accepted")

def check(w,stream,plan,advance):
    spans=plan.witness
    assert len(stream)==6*len(w.requests)
    replay=replace(w.model,graph=plan.graph,event_prices=plan.event_prices,bindings=plan.bindings)
    assert replay.replay(witness=spans,resource_attribution=True)["makespan_ticks"]==plan.result.makespan
    assert plan.traffic.pi_bytes==plan.traffic.sd_bytes==sum(r.band.sd_bytes for r in w.requests)
    bills=[]
    for i,t in enumerate(plan.transfers):
        where={}
        for k,(ordinal,op,cart,ram) in enumerate(stream):
            if ordinal==i:
                assert cart==i%2 and ram==0 and op not in where
                where[op]=k
        assert where["PI_ISSUE"]+1==where["PI_JOIN_RESTORE"]<where["USE"]<where["RELEASE"]
        assert where["SD_ISSUE"]<where["SD_READY"]<where["PI_ISSUE"]
        if i:
            assert last["RELEASE"]<where["SD_READY"]
            assert last["SD_READY"]<where["SD_ISSUE"]<last["USE"]
            assert (where["SD_ISSUE"]<last["PI_ISSUE"])==advance
            pred=plan.transfers[i-1]
            pi=spans[pred.events["pi_issue"]]
            prefix=spans[t.id+".startup"]
            payload=spans[t.events["sd_issue"]]
            assert payload.start>=spans[pred.events["ram_ready"]].end
            assert spans[pred.consumers[0]].end<=spans[t.events["sd_ready"]].start
            if advance:
                assert pi.start<=prefix.start<=prefix.end<=pi.end
            else:
                assert pi.end<=prefix.start
            bills.append(spans[t.events["sd_ready"]].start-spans[pred.events["ram_release"]].end)
        last=where
    return bills

def defects(w,active):
    def change(**kw):
        return replace(w,pages=replace(w.pages,**kw))
    reject(lambda:j.emit(change(detached=False),active))
    reject(lambda:j.emit(replace(w,pages=None),active))
    reject(lambda:j.emit(change(startup=0),active))
    reject(lambda:solve(change(aperture=(A[0],B[1]))))
    def grant(**kw):
        return replace(w,grants={**w.grants,"cart":replace(w.grants["cart"],**kw)})
    reject(lambda:solve(grant(windows=(A,(A[1],A[1]+28672)))))
    reject(lambda:solve(grant(windows=(A,(B[0],B[1]-512)))))
    reject(lambda:solve(grant(exclusions=((A[1],A[1]+4),))))
    reject(lambda:solve(grant(windows=(A,))))
    reject(lambda:solve(change(extra=-1)))
    reject(lambda:solve(replace(w,setup={})))
    bad=replace(w.requests[0],pi=ticks(w.requests[0].pi.value+1))
    reject(lambda:j.emit(replace(w,requests=(bad,*w.requests[1:])),active))
    first,second,third=active.transfers[:3]
    def remove(key,dep):
        graph=replace(active.graph,events=tuple(
            replace(e,prerequisites=tuple(d for d in e.prerequisites if d!=dep)) if e.id==key else e
            for e in active.graph.events))
        j.emit(w,replace(active,graph=graph))
    reject(lambda:remove(second.events["sd_issue"],first.events["ram_ready"]))
    reject(lambda:remove(first.events["cart_release"],first.events["ram_release"]))
    reject(lambda:remove(first.events["pi_issue"],second.id+".post"))
    reject(lambda:remove(third.id+".post",first.events["cart_release"]))
    reject(lambda:remove(second.events["sd_ready"],first.events["ram_release"]))
    def busless():
        graph=replace(active.graph,events=tuple(
            replace(e,resources=("sd",)) if e.id==second.events["sd_issue"] else e
            for e in active.graph.events))
        j.emit(w,replace(active,graph=graph))
    reject(busless)
    print("capability, price, missing guard/page, alias, release, PIO and shared bus negatives passed")

def test(timed,folder):
    doc=json.loads((folder/"pages_witness.json").read_text())
    ram=tuple(doc["landings"][0])
    actions=(folder/"pages_actions.inc").read_text()
    data=phases(timed)
    layers=descriptors(timed)
    p=data[2]
    for name,layer,down in (("gate",1,False),("down_q4",1,True),("down_half",10,True)):
        base=bypass(layers[layer],down,name,p["resident_expert"]["pin"][layer])
        w=bind(base,p,ram,down,doc["startup_ticks"],doc["extra_ticks"],True)
        streams,c,e=solve(w)
        for label,stream,plan in zip(("control","early"),streams,(c,e)):
            key="jg_"+name+"_"+label
            assert j.array(key,stream) in actions
            assert doc["streams"][key]["timeline"]=={k:[v.start,v.end] for k,v in plan.witness.items()}
            check(w,stream,plan,label=="early")
        assert c.result.makespan>e.result.makespan
        off=replace(w,pages=replace(w.pages,detached=False))
        assert solve(off)[0]==[streams[0],streams[0]]
        assert solve(replace(w,pages=replace(w.pages,startup=0,extra=0)))[0][1]==streams[0]
        assert solve(replace(w,pages=replace(w.pages,extra=doc["startup_ticks"])))[0][1]==streams[0]
        if not down:
            defects(w,e)
            chosen,_,audit=j.plan(w)
            assert j.emit(w,chosen)==streams[1]
            print("refinement",audit["solver"])
    output=[]
    base=bypass(layers[1],False,"gate",p["resident_expert"]["pin"][1])
    for phase in data[1:]:
        edges=phase["resident_expert"]["bypass"]//28*15
        sd,pi=price(phase,False)
        row=dict(phase=phase["i"],edges=edges,sd=sd,pi=pi,wall=phase["ticks"],cases=[])
        for us,cost in ((0,35),(35,35),(100,35),(250,35),(500,35),(1000,0)):
            startup,fee=[round(t*HZ/1e6) for t in (us,cost)]
            w=bind(base,phase,ram,False,startup,fee,True)
            (s0,s1),c,e=solve(w)
            saved=c.result.makespan-e.result.makespan
            gross=min(round(sd),round(pi),startup)
            # The final request has no successor post to absorb Tick's
            # one-tick closed endpoint when SD is completely hidden.
            endpoint=int(gross==round(sd) and gross>fee)
            assert saved==max(0,gross-fee)*15-endpoint,(phase["i"],us,saved,gross,fee)
            assert (s0!=s1)==(gross>fee)
            row["cases"].append(dict(startup_us=us,extra_us=cost,choice=e.result.status,
                gross_ticks_per_edge=gross,forced_net_ticks=(gross-fee)*edges,
                selected_net_ticks=saved*edges//15))
        print(row["phase"],edges,sd,pi,[(v["startup_us"],round(v["selected_net_ticks"]*1e3/HZ,3)) for v in row["cases"]])
        output.append(row)
    return output

if __name__=="__main__":
    rows=test(Path(sys.argv[1]),Path(sys.argv[2]))
    if len(sys.argv)>3:
        with Path(sys.argv[3]).open("x") as f:
            json.dump(rows,f,indent=2)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
