"""Score the actual emitted guest wave observations under common service prices."""
from pathlib import Path
import json
import os
import sys
import tempfile
from types import SimpleNamespace
from statistics import mean

from codesign.tick_e2e.event_ir import Graph, Event
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.workload import ModelWorkload
import joint_guest_build as guest
import joint_guest_test as host
import joint_carry_v8 as carry
from joint_placement_test import b10, lines, numbers
from placement_v8 import capture
import ahead_resident_test as ahead

RATE=46875000


def score(log,receipt,prices,order,slots,starts):
    phases=receipt["phases"]
    ids=receipt["ids"]
    assert ids["stop"] and ids[f"t{ids['steps']}"]==7 and receipt["physical"]
    io=numbers(log,"IO,")
    waves=iter(lines(log,"TBJC,WAVE,"))
    costs,bindings,events={}, {}, []
    def add(key,value,meta):
        deps=(events[-1].id,) if events else ()
        events.append(Event(key,"paid_phase",deps,("cpu",),"guest",key))
        costs[key]=Quantity(value,"cp0_tick","model","phase receipt + scheduled delta")
        bindings[key]=meta
    add("setup",ids["setup"]+phases[0]["ticks"],{})
    rows=[]
    prev={}
    for phase,(p,counters) in enumerate(zip(phases[1:],io,strict=True),1):
        delta=loss=saved=sd=pi=hits=changes=misses=0
        details=[]
        for l,table in enumerate(prices):
            v=dict(item.split("=") for item in next(waves).split(",")[2:])
            assert (int(v["i"]),int(v["l"]))==(phase,l)
            q=starts[l+1]-starts[l]
            fan=[int(c,36) for c in v["fan"]]
            prior,after=([int(c,36) for c in v[k][:q]] for k in ("prior","next"))
            assert prev.get(l,[24]*q)==prior
            demand=sorted((e for e in range(len(fan)) if fan[e]),key=lambda e:(-fan[e],e))
            used=sum(1<<e for e in demand)
            assert used==p["resident_expert"]["used"][l]
            expected=prior.copy()
            new=[e for e in demand if e not in prior]
            if phase==1:
                expected=demand[:q]
            else:
                assert len(demand)==4
                legal=[i for i in order[l] if prior[i] not in demand]
                if legal and new:
                    expected[legal[0]]=new[0]
            assert after==expected
            prev[l]=after
            change=sum(a!=b for a,b in zip(prior,after)) if phase>1 else 0
            changes+=change
            h=len(demand)-len(new)
            hits+=h
            misses+=len(new)
            size=slots[starts[l]][1]
            sd+=len(new)*size
            pi+=len(demand)*size
            if phase>1:
                # Compare all arms at nominal service. Preserve the reference
                # phase residual (including non-experts) and charge each
                # changed owner its lost bypass overlap plus bookkeeping.
                anchor=(used & p["resident_expert"]["pin"][l]).bit_count()
                trial=table["trials"][0]
                assert all((r["fill"],r["hit"])==(trial["fill"],trial["hit"]) for r in table["trials"])
                saved+=(h-anchor)*(table["base"]-trial["hit"])
                loss+=change*(trial["fill"]-table["base"])
            details.append(dict(layer=l,demand=demand,prior=prior,next=after,hits=h))
        assert counters[:5]==(phase,28*misses,sd,28*(hits+misses),pi)
        assert counters[5]==28*(len(slots) if phase==1 else changes)
        assert counters[7]==28*hits
        delta=loss-saved
        row=dict(phase=phase,ticks=p["ticks"]+delta,hits=hits,replacements=changes,
                 lost_overlap_and_fee=loss,saved=saved,sd=sd,pi=pi,waves=details)
        rows.append(row)
        add(f"phase{phase}",row["ticks"],row)
    assert next(waves,None) is None
    add("finish",ids["finish"],{})
    end=ModelWorkload(Graph(tuple(events),complete=True),costs,"guest",bindings).replay()["makespan_ticks"]
    assert end==ids["total"]+sum(r["lost_overlap_and_fee"]-r["saved"] for r in rows)
    decode=[r["ticks"] for r in rows[1:]]
    summary=dict(prefill=rows[0]["ticks"]/RATE,first=decode[0]/RATE,
                 slowest=max(decode)/RATE,decision=1+decode.index(max(decode)),
                 mean=mean(decode)/RATE,through_stop=end/RATE)
    summary.update({k:sum(r[k] for r in rows) for k in ("sd","pi","hits","replacements","lost_overlap_and_fee","saved")})
    return dict(summary=summary,phases=rows)


def main(lane,timed,archive,out):
    os.environ["TMPDIR"]=str(out.resolve())
    host.tempfile=SimpleNamespace(TemporaryDirectory=lambda prefix,dir:
                                tempfile.TemporaryDirectory(prefix=prefix,dir=out))
    core=guest.build.CORE
    cfg=guest.configuration(SimpleNamespace(
        policy=lane/"multi_policy.inc",template=lane/"ahead_policy.inc",
        down_policy=lane/"down_policy.inc",head_policy=lane/"head_pi_policy.inc",
        producer_evidence=lane/"multi_actions.json",transport=core/"v8_image_c_ahead.h",
        controller=core/"v8_image_c_head_pi.h",abi=lane/"joint_guest.h",
        actions=lane/"joint_actions.inc",head_grants=2,placement=lane/"placement.json",
        placement_policy=lane/"placement_policy.inc"))
    unit=guest.build.HERE/"native.c"
    report={}
    prices=json.loads((out/"carry_prices.json").read_text())
    short=timed/"staged-resident-b10/b10-frequency/SIM-SCORE.json"
    for name,receipt,feed,n in (
        ("b18",capture(timed/"fixed-slots/JOINT-GUEST-SCORE.json"),
         ahead.feed(timed/"staged-route/SIM-ROUTES.json",timed/"staged-resident-frequency/score.json")[1],4),
        ("b10",capture(short),*b10(archive,short))):
        native=guest.variant(unit,guest.build.source(unit),**dict(cfg,replay_phases=n))
        reference=None
        report[name]={}
        for label in ("fixed","policy","alt"):
            policy=carry.load(out/f"carry_{label}.inc",out/"carry_actions.inc")
            log=host.emitted_sd(carry.apply(native,policy),feed,n,fault=False).split("SD_SUCCESS",1)[0]
            requests=[(r.split(",")[1],r.split(",")[3]) for r in lines(log,"PI,")]
            if reference is None:
                reference=requests
            assert requests and reference==requests
            order=prices[label]["order"] if label!="fixed" else [[] for _ in range(12)]
            result=score(log,receipt,prices["policy"]["layers"],order,*cfg["placement"])
            print(name,label,result["summary"],flush=True)
            report[name][label]=result
    target=out/"carry_scores.json"
    assert not target.is_symlink()
    target.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
