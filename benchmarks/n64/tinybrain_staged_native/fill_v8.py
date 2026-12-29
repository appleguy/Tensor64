"""Lower retained owner schedules from the same priced exchange as TBJC."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import carry_v8 as cv
from codesign.tick_e2e import joint_guest as jg


def partition(w,p,base,size):
    rows=jg.emit(w,p)
    n=len(w.requests)
    assert n==28 and len(rows)==8*n
    placed={r.id:r for r in p.reservations}
    offset=base
    for i,t in enumerate(p.transfers):
        c=placed[t.cart]
        assert c.address==offset and c.retained and not c.incoming
        assert t.mode=="fill" and t.band.sd_sectors in ((56,) if i<16 else (37,53))
        k=jg.slot(w.grants["cart"],offset,c.size)
        assert rows[i]==(i,"EVICT",k,0) and rows[-n+i]==(i,"KEEP",k,0)
        offset+=t.band.sd_bytes
    assert offset==base+size
    parts={}
    stream=rows[n:-n]
    down="jf_down_half" if w.requests[-1].band.sd_sectors==53 else "jf_down_q4"
    for lo,hi,name in ((0,16,"jf_gate"),(16,n,down)):
        part=[]
        for i,op,k,ram in stream[6*lo:6*hi]:
            assert lo<=i<hi and k==rows[i][2] and ram==0
            part.append((i-lo,op,i-lo,ram))
        assert part[0][1]=="SD_ISSUE" and part[-1][1]=="RELEASE"
        parts[name]=part
    return parts


def verify(w,p,early):
    times=p.witness
    first=w.requests[0].id+".post"
    deps={e.id:e.prerequisites for e in p.graph.events}
    assert {r.release for r in p.reservations if r.id in p.evictions}<=set(deps[first])
    assert len(p.evictions)==len(p.transfers)
    replay=replace(w.model,graph=p.graph,event_prices=p.event_prices,bindings=p.bindings)
    assert replay.replay(witness=times)["makespan_ticks"]==p.result.makespan
    records=[]
    for i,t in enumerate(p.transfers):
        e=t.events
        starts=times[t.id+".post"].start
        sd=times[e["sd_issue"]]
        ready=times[e["sd_ready"]].end
        pi=times[e["pi_issue"]]
        restored=times[e["ram_ready"]].end
        use=times[t.consumers[0]]
        release=times[e["ram_release"]].end
        assert starts<=sd.start<=sd.end<=ready<=pi.start<=pi.end<=restored<=use.start
        assert times[t.consumers[-1]].end<=release<=times[p.decision+".commit"].start
        if i:
            prev=records[-1]
            assert prev["restore"]<=starts and prev["release"]<=ready
            if t.id in early:
                assert sd.start<=prev["use"] and starts<prev["release"]
            else:
                assert prev["release"]<=starts
        records.append(dict(post=starts,sd=sd.start,idle=sd.end,ready=ready,
                            pi=pi.start,restore=restored,use=use.start,release=release))
    return records


def ranked(audit):
    assert not audit["bounded"]
    return [t["slot"] for t in sorted(audit["trials"],key=lambda t:t["delta"]) if t["delta"]<0]


def solve(timed,out):
    bands,sizes=cv.catalog()
    slots,starts=cv.load(cv.HERE/"placement.json")
    service=dict(cv.services(timed))
    # Use the packet prefix of the matched linked pair, not TBJC's address.
    homes=json.loads((out/"fill_homes_witness.json").read_text())
    packet=tuple(homes["landings"][0])
    assert packet==(0x803012c0,0x803112c0) and homes["stream"]=="jg_head_two"
    arms={k:{} for k in ("serial","early","limited")}
    report=[]
    order=[]
    primary=[]
    evidence={}
    for layer,size in sizes.items():
        group=slots[starts[layer]:starts[layer+1]]
        w,x=cv.template(layer,bands,group,service[size])
        w=replace(w,grants={**w.grants,"rdram":cv.grant([packet])})
        # Freeze the published control independently from the new optimum.
        _,_,old=jg.plan(w,exchange=x,refine=False)
        primary.append(ranked(old))
        active=replace(x,fill_eligible=w.eligible)
        p,_,audit=jg.plan(w,exchange=active,refine=False)
        bound=audit.pop("selected_wave")
        rank=audit["chosen"]
        assert rank>=0
        order.append(ranked(audit))
        # Lock the original eligible owner. Q4 has no matched exchange,
        # so compile its streams for the independently repriced option.
        target=primary[-1][0] if primary[-1] else rank
        locked=replace(active,locked_slot=target)
        early,serial,locked_a=jg.plan(w,exchange=locked,refine=False)
        frozen=locked_a["selected_wave"]
        assert frozen.policy==bound.policy and early.witness==p.witness
        assert locked_a["chosen"]==target and early.next_carry==serial.next_carry
        assert serial.result.makespan==old["trials"][target]["fill"]
        schedules=[("serial",serial,frozenset()),("early",early,w.eligible)]
        if size not in evidence:
            # Restrict only the right to POST into the final subspan early.
            # Ordinary demand-time staging is still granted there.
            subset=w.eligible-{w.requests[-1].id}
            limited,_,a=jg.plan(w,exchange=replace(locked,fill_eligible=subset),refine=False)
            assert a["chosen"]==target and limited.next_carry==early.next_carry
            schedules.append(("limited",limited,subset))
            evidence[size]={}
        for key,plan,allowed in schedules:
            actual=replace(frozen,eligible=allowed)
            assert all(r.address==packet[0] and r.address+r.size<=packet[1]
                       for r in plan.reservations if r.space=="rdram")
            parts=partition(actual,plan,*group[target])
            for name,part in parts.items():
                assert arms[key].setdefault(name,part)==part
            times=verify(actual,plan,allowed)
            evidence[size].setdefault(key,dict(layer=layer,rank=target,base=group[target][0],
                    posts=len(allowed),ticks=plan.result.makespan,timeline=times))
        audit.update(serial_fill=serial.result.makespan,early_fill=p.result.makespan)
        report.append(audit)
    assert cv.policy(primary)==(cv.HERE/"carry_policy.inc").read_text()
    for arm,parts in arms.items():
        cv.save(out/("fill_"+arm+".inc"),"".join(jg.array(k,v) for k,v in parts.items()))
    cv.save(out/"fill_repriced.inc",cv.policy(order))
    cv.save(out/"fill_prices.json",json.dumps(dict(primary=primary,order=order,layers=report,
            packet=packet,evidence=evidence),indent=2)+"\n")
    print("matched",primary,"repriced",order)
    print({s:{k:v["ticks"] for k,v in a.items()} for s,a in evidence.items()})


if __name__=="__main__":
    solve(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
