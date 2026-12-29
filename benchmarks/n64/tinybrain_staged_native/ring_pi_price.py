"""Conditional repricing using the measured single-landing LIST pair."""
import json,sys
from pathlib import Path
from dataclasses import replace
from ring_pi_compare import inputs,metrics,demand,j,v


def run(timed,link,sol,lane):
    wires=[]
    for arm in ("control","early","fallback"):
        root=sol/("ring-pi-checked-"+arm)
        trace=(root/"ring-host.log").read_text().splitlines()
        wires.append([[s for s in trace if s.startswith(k)] for k in ("SD,","PI,","RPI,","OUT,","SD_SUCCESS")])
        faults={l.split(",")[1] for l in (root/"fault.log").read_text().splitlines()}
        assert {"fold","head","pi"}<=faults
        if arm=="early":
            assert "lookpi" in faults
    assert wires[0]==wires[1]==wires[2] and all(wires[0])
    print("matched host",list(map(len,wires[0])))
    groups,sessions=demand(sol/"ring-pi-checked-control/ring-host.log")
    score=json.loads((timed/"fixed-slots/JOINT-RING-SCORE.json").read_text())
    assert score["matched"]
    def get(arm):
        return next(iter(score[arm]["captures"].values()))["result"]["phases"]
    measured=get("rolling")
    # Freeze scalar price estimates from the old single-credit prompt only.
    price=get("baseline")[1]["ring"]
    cfg=json.loads((lane/"ring_pi_homes.json").read_text())
    ram=v.grant([tuple(cfg[k]) for k in ("primary","secondary")])
    print("linked",ram.windows)
    values={}
    models=dict(inputs(timed,link))
    for tag,count in sorted(set().union(*groups.values())):
        w=models[tag]
        poll=w.ring.poll
        sd_per_byte=(price["wait"]-price["posted"]*poll)/price["bytes"]
        publish=round(price["publish"]/price["posted"])
        ring=replace(w.ring,allow_single=True,setup=round(price["setup"]/price["sessions"]),
                   shutdown=round(price["close"]/price["sessions"]))
        requests=tuple(replace(t,sd=replace(t.sd,value=round(t.band.sd_bytes*sd_per_byte))) for t in w.requests)
        prices={k:replace(q,value=q.value*count) for k,q in w.model.event_prices.items()}
        w=replace(w,ring=ring,requests=requests,model=replace(w.model,event_prices=prices),
                  setup={k:replace(q,value=publish) for k,q in w.setup.items()},grants={**w.grants,"rdram":ram})
        best,b,_=j.plan(w,refine=False)
        early=j.candidate(w,frozenset(),{},{},True)
        values[tag,count]=[metrics(w,p) for p in (b,early,best)]
        if count==1:
            print(tag,"SD",requests[0].sd.value,requests[-1].sd.value,values[tag,count])
    print("base",sd_per_byte,ring.setup,publish,ring.shutdown)
    for phase,counts in sorted(groups.items()):
        def total(i,k):
            return sum(values[key][i][k]*n for key,n in counts.items())
        correction=(sum(counts.values())-sessions[phase])*(ring.setup+ring.shutdown)
        print(phase,"control early selected",[total(i,"wall")-correction for i in range(3)],
              "SD wait control / TBRW measured",total(0,"wait"),measured[phase]["ring"]["wait"],
              "selected edges",total(2,"edges"))

if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
