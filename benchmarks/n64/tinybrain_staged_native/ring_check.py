"""Check the emitted guest against mixed b18 replay and linked Tick variants."""
from pathlib import Path
from dataclasses import replace
from collections import Counter
import json,sys
import precision_v6 as pv
from joint_precision_v8 import actions_from
from codesign.tick_e2e import joint_horizon as hz, joint_homes as h, joint_precision as jp
from ring_v6 import v,wave,j,rr


def receipt(file):
    lines=file.read_text().splitlines()
    assert "SD_SUCCESS" in lines
    def records(tag):
        return [dict(x.split("=") for x in row.split(",")[2:])
                for row in lines if row.split(",")[1:2]==[tag]]
    windows=[]
    for fields in records("PLACE"):
        low,high=(int(fields[k],16) for k in ("lo","hi"))
        assert fields["ok"]=="1" and (high<=0x12000000 or low>=0x12020000)
        assert all(a>=high or b<=low for a,b in windows)
        windows.append((low,high))
    assert len(windows)==32
    waves=records("WAVE")
    assert len(waves)==48
    issued={}
    groups=Counter()
    wraps=Counter()
    for row in waves:
        phase,layer=int(row["i"]),int(row["l"])
        selected={int(k,36) for k in row["next"][:int(row["q"])]}
        length=0
        for e,count in enumerate(row["fan"]):
            if int(count,36):
                if e in selected:
                    length=0
                else:
                    if not length:
                        groups[phase]+=1
                    for k in range(28):
                        if length and length%64==0:
                            wraps[phase]+=1
                        issued[(phase<<24)|(layer<<16)|(e<<8)|k]=length%4
                        length+=1
    actual={}
    for row in lines:
        if row.startswith("RPI,"):
            _,key,lba,addr,n=row.split(",")
            key=int(key)
            assert key not in actual and int(addr,16)==0x12000800+issued[key]*0x8000
            actual[key]=(int(lba),int(n))
    assert list(actual)==list(issued)
    assert len(records("RING"))==4
    for r in records("RING"):
        phase=int(r["i"])
        pkts=[n for k,(_,n) in actual.items() if k>>24==phase]
        assert all(int(r[k])==len(pkts) for k in ("posted","ready","pi","use","release"))
        assert (groups[phase],wraps[phase],sum(pkts))==tuple(int(r[k]) for k in ("sessions","wraps","bytes"))
        assert int(r["ahead"])==(len(pkts)*27//28 if "rolling" in str(file) else 0)
        print(file.parent.name,phase,groups[phase],wraps[phase],len(pkts),sum(pkts),r["ahead"])
    return actual,[[row for row in lines if row.startswith(k)] for k in ("SD,","PI,","OUT,","ADDR,")],waves


def activity(packets):
    def trace(w,p,d):
        table={r.id:r for r in p.reservations}
        for t in p.transfers:
            address=table[t.ram].address
            arm=p.witness[t.id+".arm"]
            yield jp.Access(arm.start,arm.end,"flush",address,t.band.pi_bytes)
            pi=p.witness[t.events["pi_issue"]]
            yield jp.Access(pi.start,pi.end,"PI",address,t.band.pi_bytes)
            use=p.witness[t.consumers[0]]
            packet,=[packets[key] for key in ("q4","d4","d6")
                      if packets[key]["backing"]==t.band.pi_bytes]
            assert packet["valid"]==t.band.valid_bytes
            # Interval addresses from the scale decoder. Timing inside USE is conditional.
            for i,(a,b) in enumerate(packet["cpu_reads"]):
                tick=use.start+(use.end-use.start)*i//len(packet["cpu_reads"])
                yield jp.Access(tick,tick+1,"R",address+a,b-a)
    return trace


def evidence(timed,lane,sol,link):
    roots=[sol/("ring-checked-"+arm) for arm in ("serial","rolling")]
    pair=[receipt(root/"ring-host.log") for root in roots]
    tails=[(root/"tails.log").read_text().splitlines() for root in roots]
    for prefix in ("TAILOUT,","SD,","PI,","RPI,","TAIL,"):
        first,second=([line for line in rows if line.startswith(prefix)] for rows in tails)
        assert len(first)==(10 if prefix=="TAIL," else 318) and first==second
    for root in roots:
        assert {line.split(",")[1] for line in (root/"fault.log").read_text().splitlines()}=={"head","fold","pi"}
    assert pair[0]==pair[1]
    actual=pair[0][0]
    layers=v.descriptors(timed)
    cfg=json.loads((lane/"precision_config.json").read_text())
    spans=json.loads((timed/"fixed-slots/SCALE-INTERVALS.json").read_text())
    nm=pv.link(link)
    ram=(nm["buffer"][0],nm["buffer"][0]+65536)
    assert ram[1]<=nm["buffer"][1]
    spec=jp.Precision(jp.Geometry(**cfg["geometry"]),(ram,),(("linked",(ram,)),),
                      activity(spans["packets"]),{"wall":1},0.5,((0,0),))
    homes=tuple(h.Home(k,nm[k][0],nm[k][1]-nm[k][0],(nm[k][0],))
                for k in ("scratch","jp_landing_arena","tile","projection_input"))
    code=(lane/"ring_actions.inc").read_text()
    for tag,index in (("q4",1),("half",3)):
        stages=[]
        layer=layers[index]
        for e,reqs in v.batches(layer[2]):
            w=wave(layer,reqs,ram=ram)
            for i,r in enumerate(w.requests):
                key=(2<<24)|(index<<16)|(e<<8)|i
                assert actual[key]==(r.band.lba,r.band.pi_bytes)
            program=h.Program("linked",(),(),((),)*len(reqs))
            stages.append(hz.Stage(w,homes,(program,),spec,continue_after=True))
        assert len(stages)==4
        # Two contiguous admissions suffice to check controller carry under both arms.
        # The complete four-expert window is checked by the linked host and the 73-tail.
        for label,penalty,allowed in (("serial",0,False),("rolling",0,True),("stress",150000,True)):
            inputs=[replace(s,wave=replace(s.wave,ring=replace(s.wave.ring,shared_penalty=penalty)),
                            allow_early=allowed) for s in stages[:2]]
            x=hz.select_horizon(inputs)
            expected="rolling" if label=="rolling" else "serial"
            for w,p,d in x.waves:
                assert j.emit(w,p)==d["actions"]==actions_from(code,f"jg_roll_{tag}_{expected}")
                assert rr.verify(w,p,d["actions"])==(4 if expected=="rolling" else 1)
            row=x.audit["rows"][x.audit["index"]]
            assert not x.audit["truncated"] and row["sessions"]==((0,False),(28,True))
            a=x.waves[0][1]
            waits=0
            for w,p,d in x.waves:
                last=0
                for i,op,_,_ in d["actions"]:
                    t=p.transfers[i]
                    if op=="SD_ISSUE":
                        last=p.witness[t.id+".post"].end
                    if op=="SD_READY":
                        waits+=p.witness[t.events["sd_ready"]].start-last
                    if op=="RELEASE":
                        last=p.witness[t.events["ram_release"]].end
            print(tag,label,x.audit["status"],"elapsed",x.state.elapsed,"delta",row["delta"],
                  "wait",waits,"SD",2*a.traffic.sd_bytes,"PI",2*a.traffic.pi_bytes,row["metrics"])


if __name__=="__main__":
    evidence(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
