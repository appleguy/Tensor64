"""Replay admitted b18 demand counts. Host observations never select a future route."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
from ring_pi_v6 import inputs,j,v,rr,put
from joint_precision_v8 import actions_from


def demand(log):
    doc=v.desc.default()
    phases={}
    batches={}
    fan={}
    sessions={}
    for line in log.read_text().splitlines():
        cells=line.split(",")
        if cells[0]=="RPI":
            key=int(cells[1])
            phase,layer,expert,i=key>>24,key>>16&255,key>>8&255,key&255
            group=doc["expert_layers"][layer]
            item=group["packets"][i]
            role=item["role"]
            band=v.desc.matrix_band(doc,group["roles"][role],layer,role,expert,item["index"],str(key))
            assert (band.lba,band.pi_bytes)==(int(cells[2]),int(cells[4]))
            seen=batches.setdefault((phase,layer,expert),[])
            assert i==len(seen)
            seen.append(i)
        elif cells[1:2] in (["WAVE"],["RING"]):
            fields=dict(x.split("=") for x in cells[2:])
            phase=int(fields["i"])
            if cells[1]=="WAVE":
                fan[phase,int(fields["l"])]=fields["fan"]
            else:
                sessions[phase]=int(fields["sessions"])
    for (phase,layer,e),indices in batches.items():
        group=doc["expert_layers"][layer]
        assert len(indices)==len(group["packets"])
        count=int(fan[phase,layer][e],36)
        assert count
        phases.setdefault(phase,Counter())[group["group"].lower(),count]+=1
    return phases,sessions


def metrics(w,p):
    rows=j.emit(w,p)
    peak=rr.verify(w,p,rows)
    clock=wait=join=edges=overlap=0
    for i,op,c,d in rows:
        t=p.transfers[i]
        e=t.events
        time=p.witness
        if op=="SD_ISSUE":
            clock=time[t.id+".post"].end
        elif op=="SD_READY":
            assert time[e["sd_ready"]].start>=max(time[e["sd_issue"]].end,clock)
            wait+=time[e["sd_ready"]].start-clock
            clock=time[t.id+".arm"].end
        elif op=="PI_ISSUE":
            clock=time[e["pi_issue"]].start
            if i:
                prior=p.transfers[i-1]
                start=time[prior.consumers[0]].start
                end=time[prior.events["ram_release"]].start
                if clock<end:
                    assert clock<=start and time[e["pi_join"]].start>=end
                    edges+=1
                    overlap+=max(0,min(end,time[e["pi_issue"]].end)-start)
        elif op=="PI_JOIN_RESTORE":
            join+=time[e["pi_join"]].start-clock
            clock=time[e["pi_join"]].end
        elif op=="RELEASE":
            clock=time[e["ram_release"]].end
    return dict(wall=p.result.makespan,wait=wait,join=join,edges=edges,overlap=overlap,
                slots=1+max(x[3] for x in rows),depth=peak)


def main(timed,link,log,lane):
    phases,sessions=demand(log)
    source=(lane/"ring_pi_cut.inc").read_text()
    waves=dict(inputs(timed,link))
    totals={}
    rows=[]
    for tag,count in sorted(set().union(*phases.values())):
        base=waves[tag]
        # Sensitivity only. A single event represents all live uses of that packet.
        prices={k:replace(q,value=count*q.value) for k,q in base.model.event_prices.items()}
        w=replace(base,model=replace(base.model,event_prices=prices))
        flexible=replace(w,ring=replace(w.ring,allow_single=True))
        single=replace(w,grants={**w.grants,"rdram":v.grant(w.grants["rdram"].windows[:1])})
        chosen,control,_=j.plan(flexible,refine=False)
        tests=dict(single=j.plan(single,refine=False)[0],control=control,
                   early=j.candidate(w,frozenset(),{},{},True),selected=chosen)
        for arm,p in tests.items():
            view=single if arm=="single" else flexible
            values=metrics(view,p)
            totals[tag,count,arm]=values
            assert p.traffic==control.traffic
            if arm!="selected":
                expected=actions_from(source,"jg_roll_"+tag+"_"+arm)
                assert j.emit(view,p)==expected
            elif count==1:
                rows.append(j.array("jg_roll_"+tag+"_selected",j.emit(view,p)))
        if count==1:
            for arm in tests:
                print(tag,arm,totals[tag,count,arm])
            for divisor,penalty in ((2,0),(2,60000)):
                trial=replace(flexible,requests=tuple(replace(x,sd=replace(x.sd,value=x.sd.value//divisor))
                    for x in flexible.requests),ring=replace(flexible.ring,overlap_cost=penalty))
                p,b,_=j.plan(trial,refine=False)
                print(tag,"half SD",penalty,metrics(trial,p),"serial",b.result.makespan)
    from test_ring_pi import fixture,solve
    small=fixture()
    costly=replace(small,ring=replace(small.ring,overlap_cost=1500))
    put(lane/"ring_pi_shape.inc",j.array("shape_fast",solve(small)[2])+j.array("shape_costly",solve(costly)[2]))
    put(lane/"ring_pi_selected.inc","\n".join(rows))
    for phase,counts in sorted(phases.items()):
        print("phase",phase,"groups",sum(counts.values()),"sessions",sessions[phase])
        for arm in tests:
            summary=Counter()
            for key,n in counts.items():
                for k,value in totals[*key,arm].items():
                    if k not in ("depth","slots"):
                        summary[k]+=n*value
            summary["wall"]-=(sum(counts.values())-sessions[phase])*(base.ring.setup+base.ring.shutdown)
            print(arm,dict(summary))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
