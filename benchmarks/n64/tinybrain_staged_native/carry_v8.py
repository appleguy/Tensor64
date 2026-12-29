"""Compile the V8 slot admission map using shared ordered schedule costs."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from codesign.tick_e2e import joint_guest as jg, joint_residency as jr
from codesign.tick_e2e.joint_exchange import Exchange
from joint_v8 import bypass,descriptors,ticks,grant,workload
from placement_v8 import catalog
from joint_placement_v8 import load

HERE=Path(__file__).resolve().parent
RAM=(0x802ff4c0,0x8030f4c0)  # TBJC scout, conditional on link and grant
SCRATCH=(0x12000200,0x12010200)
FEE=6000
SD_EXTRA=8192


def packet_order(bands):
    return sorted((b.band for b in bands),key=lambda b:(b.role=="down",b.row,b.role=="up"))


def template(layer,bands,slots,service):
    # Identities below are placeholders from the manifest. Each layer has
    # identical geometry across experts. Runtime supplies the true identities.
    def packets(e):
        return packet_order(bands[layer,e])
    group=packets(len(slots))
    shape=lambda row:[(b.role,b.row,b.sd_bytes,b.valid_bytes,b.pi_bytes) for b in row]
    assert all(shape(packets(e))==shape(group) for e in range(24))
    requests=[]
    prices={}
    eligible=set()
    for b,r,cost in zip(group,*service,strict=True):
        assert b.sd_bytes==r.band.sd_bytes and b.role==r.band.role
        use=b.id+".use"
        requests.append(replace(r,id=b.id,band=b,consumers=(use,)))
        prices[use]=cost
        if b.row or b.role=="up":
            eligible.add(b.id)
    windows=[SCRATCH]
    owners=[]
    carry=[]
    for i,(base,size) in enumerate(slots):
        addr=base
        owners.append(tuple(b.id for b in packets(i)))
        for b in packets(i):
            windows.append((addr,addr+b.sd_bytes))
            carry.append(jr.Resident("cart",b,addr,b.id+".ack",f"prior.{i}.complete"))
            addr+=b.sd_bytes
        assert addr==base+size
    grants={"cart":grant(windows),"rdram":grant([RAM])}
    policy=jr.Policy(mode="fixed",keep=tuple(("cart",b.band.id) for b in carry))
    wave=jg.Wave(workload(f"exchange{layer}",requests,prices,{}),tuple(requests),grants,
                 tuple(carry),policy,frozenset(eligible),{r.id:ticks(6000) for r in requests})
    # One equivalent next-use opportunity. These are priors, not decode counts.
    return wave,Exchange(tuple(owners),(40,30,20,10)[:len(slots)],75,100,FEE)


def services(timed):
    layers=descriptors(timed)
    for layer in (1,10):
        batches=[bypass(layers[layer],down,"price",0) for down in (False,True)]
        rows=[r for w in batches for r in w.requests]
        yield sum(r.band.sd_bytes for r in rows),(rows,[w.model.event_prices[r.consumers[0]]
                                                       for w in batches for r in w.requests])


def compile_layer(w,x):
    p,serial,a=jg.plan(w,exchange=x,refine=False)
    bound=a.pop("selected_wave")
    rows=jg.emit(bound,p)
    # The comparison must use the same bypass actions as the production
    # reader, including its drain at the gate/up to down boundary.
    stream=(HERE/"joint_actions.inc").read_text()
    if a["chosen"]<0:
        bypass_rows=rows
    else:
        fixed,_,_=jg.plan(w,refine=False)
        assert fixed.result.makespan==a["base"]
        bypass_rows=jg.emit(w,fixed)
        assert [op for _,op,_,_ in rows[28:-28]]==[
            "SD_ISSUE","SD_READY","PI_ISSUE","PI_JOIN_RESTORE","USE","RELEASE"]*28
    down="jg_down_half" if w.requests[-1].band.sd_sectors==53 else "jg_down_q4"
    for lo,hi,name in ((0,16,"jg_gate"),(16,28,down)):
        part=[(i-lo,op,c,d) for i,op,c,d in bypass_rows if lo<=i<hi]
        assert jg.array(name,part) in stream
    replay=replace(w.model,graph=p.graph,event_prices=p.event_prices,bindings=p.bindings)
    assert replay.replay(witness=p.witness)["makespan_ticks"]==p.result.makespan
    assert not a["bounded"]
    a.update(serial=serial.result.makespan,service=p.result.makespan,
             sd=sum(r.sd.value for r in w.requests),pi=sum(r.pi.value for r in w.requests),
             join=sum(r.join.value for r in w.requests),use=sum(q.value for q in w.model.event_prices.values()),
             posts=sum(q.value for q in w.setup.values()))
    return rows,a


def policy(order):
    # Specialize the exact single-victim argmin for all subsets of idle slots.
    table=",".join(str(sum((rank+1)<<(4*i) for i,rank in enumerate(row))) for row in order)
    return (HERE/"placement_policy.inc").read_text()+"""
static inline void jc_choose(unsigned layer,const unsigned fan[24],const uint8_t *prior,
                             uint8_t *next,unsigned count)
{
    static const uint16_t order[]={"""+table+"""};
    uint32_t taken=0;
    for (unsigned i=0;i<count;i++) {
        next[i]=prior[i];
        if (prior[i]<24) taken|=1u<<prior[i];
    }
    if (layer>=sizeof order/sizeof *order) return;
    for (unsigned seq=order[layer];seq;seq>>=4) {
        unsigned i=(seq&15u)-1u;
        if (i>=count || prior[i]>=24 || fan[prior[i]]) continue;
        unsigned highest=0;
        for (unsigned e=0;e<24;e++)
            if (!(taken&(1u<<e)) && fan[e]>highest) {
                next[i]=(uint8_t)e;
                highest=fan[e];
            }
        return;
    }
}
"""


def save(path,s):
    if path.is_symlink():
        raise ValueError("choose a fresh output")
    path.write_text(s)


def main(timed,out):
    bands,sizes=catalog()
    slots,starts=load(HERE/"placement.json")
    price=dict(services(timed))
    report={}
    events={}
    traces=[]
    for name,delay in (("policy",0),("alt",SD_EXTRA)):
        order=[]
        layers=[]
        for l,size in sizes.items():
            w,x=template(l,bands,slots[starts[l]:starts[l+1]],price[size])
            w=replace(w,requests=tuple(replace(r,sd=ticks(r.sd.value+delay)) for r in w.requests))
            rows,a=compile_layer(w,x)
            ranks=[t["slot"] for t in sorted(a["trials"],key=lambda t:t["delta"]) if t["delta"]<0]
            assert a["chosen"]==(ranks[0] if ranks else -1)
            order.append(ranks)
            layers.append(a)
            if l==1:
                traces.append(jg.array("case_"+name,rows))
            if ranks:
                n=len(w.requests)
                for op,block in (("EVICT",rows[:n]),("KEEP",rows[-n:])):
                    assert all(r[1]==op and r[0]==i and r[2]==1+ranks[0]*n+i
                               for i,r in enumerate(block))
                    events[op]=jg.array("jc_"+op.lower(),[(0,block[0][1],0,0)])
            elif not all(r[2]==0 for r in rows):
                raise ValueError("bypass escaped scratch")
        print(name,order,flush=True)
        report[name]=dict(order=order,layers=layers,sd_extra=delay)
        save(out/("carry_"+name+".inc"),policy(order))
    save(out/"carry_fixed.inc",policy([[] for _ in sizes]))
    save(out/"carry_actions.inc",events["EVICT"]+events["KEEP"])
    save(out/"carry_cases.inc","".join(traces))
    save(out/"carry_prices.json",json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
