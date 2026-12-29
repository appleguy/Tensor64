"""Check guest stream order, live band keys and bounded pricing on existing receipts."""
from dataclasses import replace
import json,sys
from pathlib import Path
from horizon_examples import expert_trace,Stage,select_horizon,hv,jp,h,array,pv


def attention(sol,lane):
    control={}
    for arm in ("serial","early"):
        prefix=sol/("horizon-host-checked-"+arm)
        data=(prefix/"attention-host.log").read_text()
        assert "PI fault retained" in data and "fold fault retained" in data and "incomplete prefill refused" in data
        rows=data.split("COMPLETE")[0].splitlines()
        control[arm]=[[r for r in rows if r.startswith(k+",")] for k in ("PI","SD","USE","DST")]
        a=json.loads((lane/f"horizon_{arm}.json").read_text())
        nm=pv.link(next((sol/("horizon-v8-"+arm)/"build").glob("*.nm")))
        assert all(nm[key]==tuple(value) for key,value in a["homes"].items())
        order=[(i,"DST" if k=="PI_ISSUE" else "USE") for i,k,c,d in a["q_actions"] if k in ("PI_ISSUE","USE")]
        calls=[row.split(",") for row in rows if row.startswith(("DST,","USE,"))]
        actual=[(int(r[1] if r[0]=="DST" else r[3]),r[0]) for r in calls[768:768+len(order)]]
        assert order==actual
        print("Q",arm,len(a["q_actions"]),"guest order",actual[:4])
    assert control["serial"]==control["early"]


def prior_slots(lines,starts):
    # Only prior publication can supply slot identities. Decode masks never set placement.
    assigned={}
    for line in lines:
        if not line.startswith(("TBXR,WAVE,i=1,","TBXE,WAVE,i=1,")):
            continue
        row=dict(kv.split("=") for kv in line.split(",")[2:])
        i=int(row["l"])
        for rank,token in enumerate(row["next"][:int(row["q"])]):
            assigned[i,int(token,36)]=starts[i]+rank
    assert len(assigned)==32
    return assigned


def check(timed,sol,lane,linked,link):
    doc=hv.v.desc.default()
    cfg=json.loads((lane/"precision_config.json").read_text())
    cat,starts=hv.placement.load(lane/"placement.json",description=doc)
    nm=pv.link(link)
    homes=json.loads((linked/"horizon_early.json").read_text())["homes"]
    assert all(nm[k]==tuple(r) for k,r in homes.items())
    ram=hv.v.grant(((nm["buffer"][0],nm["buffer"][0]+65536),nm["hp_second"]))
    assert ram.windows[0][1]<=nm["buffer"][1]
    spec=jp.Precision(jp.Geometry(**cfg["geometry"]),ram.windows,(("bound",ram.windows),),
                      expert_trace,cfg["prices"],cfg["seconds"],((0,0),(0,0)))
    streams=(linked/"horizon_expert.inc").read_text()
    layers=hv.v.descriptors(timed)
    comparison={}
    for arm in ("serial","early"):
        folder=sol/("horizon-expert-host-final-"+arm)
        lines=(folder/"expert-host.log").read_text().splitlines()
        assert "SD_SUCCESS" in lines and "fault retained" in (folder/"fault.log").read_text()
        comparison[arm]=[[r for r in lines if r.startswith(k+",")] for k in ("IO","XP","PI","SD","OUT")]
        waves=[r.split(",",1)[1] for r in lines if r.startswith(("TBXR,WAVE,","TBXE,WAVE,"))]
        assert len(waves)==48
        comparison[arm].append(waves)
        slots=prior_slots(lines,starts)
        # Compare actual order at the read and use callbacks of the first admitted decision.
        expected=[]
        eligible=0
        estimate=0
        for layer,raw in enumerate(layers):
            assert len(list(hv.v.batches(raw[2])))==4
            for expert,source in hv.v.batches(raw[2]):
                if (layer,expert) not in slots:
                    continue
                slot=cat[slots[layer,expert]]
                receipt=hv.receipt(doc,source,slot)
                for stale in (receipt[:-1],((receipt[0][0],receipt[0][1]+64),*receipt[1:])):
                    try:
                        hv.expert_waves(layers,doc,slot,ram,layer,expert,ack=stale)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("stale acknowledgement")
                pair=hv.expert_waves(layers,doc,slot,ram,layer,expert,ack=receipt)
                stages=tuple(Stage(w,(),(h.Program("linked",(),(),((),)*len(w.requests)),),spec,
                                   allow_early=arm=="early") for w in pair)
                result=select_horizon(stages)
                for n,(w,p,d) in enumerate(result.waves):
                    role="gate" if n==0 else ("down_q4" if w.requests[0].band.sd_sectors==37 else "down_half")
                    assert array(f"jg_{role}_resident_{arm}",d["actions"]) in streams
                    owner=5 if not n else 7
                    offsets={x.band.id:x.address for x in w.carry}
                    for i,op,c,r in d["actions"]:
                        req=w.requests[i]
                        b=req.band
                        if op=="PI_ISSUE":
                            expected.extend([f"XP,2,{owner},{b.lba},{r}",
                                      f"PI,{b.lba},{offsets[b.id]:08x},{b.pi_bytes}"])
                            if i and p.witness[req.id+".post"].start<p.witness[w.requests[i-1].consumers[0]].start:
                                eligible+=1
                                estimate+=min(req.pi.value,w.model.event_prices[w.requests[i-1].consumers[0]].value)
                        elif op=="USE":
                            expected.append(f"OUT,{owner},{b.lba}")
        observed=[]
        hot=set()
        for i,row in enumerate(lines):
            if row.startswith("XP,2,"):
                hot.add(row.split(",")[3])
                observed.extend([row,lines[i+1]])
            if row.startswith("OUT,") and row.split(",")[2] in hot:
                observed.append(row.rsplit(",",1)[0])
            if row.startswith("IO,2,"):
                break
        assert expected==observed,(len(expected),len(observed),next(((x,y) for x,y in zip(expected,observed) if x!=y),None))
        print("Expert",arm,len(observed)//3,"packets",eligible,"early, conditional ceiling",estimate)
        assert eligible==(156 if arm=="early" else 0)
        for row in lines:
            if row.startswith("HOST,XPI"):
                print(arm,row)
    assert comparison["serial"]==comparison["early"]
    print("Both expert receipts agree by rail, slot, output sample and every routed wave")


if __name__=="__main__":
    timed,sol,lane,linked,link=map(Path,sys.argv[1:])
    attention(sol,lane)
    check(timed,sol,lane,linked,link)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
