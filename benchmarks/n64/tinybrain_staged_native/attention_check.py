"""Rebind the deployed descriptors and compiled actions to each linked pair."""
from dataclasses import replace
from pathlib import Path
import sys,json
import attention_v8 as a
from description_v8 import PACKED_HASH
from head_pi_tick import validate_ranges

def link(nm):
    from joint_attention_v8 import verify_link
    spans=verify_link(nm,None)
    syms={r[-1]:[int(r[0],16),int(r[0],16)+int(r[1],16)] for line in nm.splitlines()
          if len(r:=line.split())==4 and r[-1] in
          ("scratch","projection_input","head_scores","v8c_hp","v8c_ahead","rq","jv","strip_raw","mr_wave","tile")}
    if not {"scratch","v8c_hp","v8c_ahead","projection_input","head_scores"}<=syms.keys():
        raise ValueError("missing linked exclusions")
    validate_ranges(spans,list(syms.values()),65536)
    if any(not 0x80000000<=lo<hi<=0x80800000 for lo,hi in spans):
        raise ValueError("noncached landing")
    return tuple(map(tuple,spans)),syms

def verify(w,p,mode):
    trace=p.witness
    assert not p.traffic.sd_bytes
    assert replace(w.model,graph=p.graph,event_prices=p.event_prices,
                   bindings=p.bindings).replay(witness=trace)["makespan_ticks"]==p.result.makespan
    placed={r.id:r for r in p.reservations}
    rows=[]
    for i,t in enumerate(p.transfers):
        event=t.events
        post=trace[t.id+".post"].start
        pi=trace[event["pi_issue"]]
        join=trace[event["pi_join"]].start
        restore=trace[event["ram_ready"]].end
        use=trace[t.consumers[0]]
        release=trace[event["ram_release"]].end
        addr=placed[t.ram].address
        assert addr==w.grants["rdram"].windows[i%len(w.grants["rdram"].windows)][0]
        assert placed[t.cart].address==w.carry[i].address
        assert post<=pi.start<pi.end<=join<=restore<=use.start<use.end<=release
        if i:
            prev=rows[-1]
            assert prev["restored"]<=post and prev["release"]<=join
            if mode=="early":
                assert pi.start<=prev["use"]<prev["release"] and addr!=prev["ram"]
            else:
                assert prev["release"]<=post
        if i>=2:
            assert rows[-2]["release"]<=post
        rows.append(dict(ram=addr,post=post,pi=pi.start,idle=pi.end,join=join,
                         restored=restore,use=use.start,release=release))
    return rows

def replay(timed,lane,ram):
    ms=a.catalog()
    phases=a.phases(timed)
    proxy=a.project_ticks(timed)
    header=(lane/"attention_actions.inc").read_text()
    assert a.source(ms,phases[2],ram,proxy)==header
    out=dict(landings=ram,cart=[ms[0][0][1],0x12d94800],image=PACKED_HASH,
             prefill=phases[1]["operators"]["attention"],project_ticks={str(k):v for k,v in proxy.items()},
             matrices=[],decisions=[])
    for phase in phases[2:]:
        op=phase["operators"]["attention"]
        costs=a.prices(phase,ms,proxy)
        i=cap=covered=serial=early=0
        for matrix in ms:
            n=len(matrix)
            c=costs[i:i+n]
            cap+=sum(v[1] for v in c[1:])
            saving=sum(min(u[3],v[1]) for u,v in zip(c,c[1:]))
            covered+=saving
            w=a.wave(matrix,c,ram)
            streams,s,e,audit=a.pair(w)
            assert audit["landing_solver"]=="OPTIMAL"
            assert s.result.makespan-e.result.makespan==saving
            info=dict(first=i,role=matrix[0][0].role,layer=matrix[0][0].layer,
                      bindings=w.model.bindings,prices=c)
            for arm,rows,plan in zip(("serial","early"),streams,(s,e)):
                assert a.j.array("jg_"+info["role"]+"_"+arm,rows) in header
                info[arm]=verify(w,plan,arm)
            if phase["i"]==2:
                out["matrices"].append(info)
            serial+=s.result.makespan
            early+=e.result.makespan
            i+=n
        residual=op["wall"]-sum(map(sum,costs))
        assert residual>=0
        assert serial+residual==op["wall"] and serial-early==covered
        rec=dict(phase=phase["i"],measured=op,interior_pi_cap=cap,proxy_overlap=covered,
                 unassigned_external=residual,modeled_attention=op["wall"]-covered)
        out["decisions"].append(rec)
        print(rec)
    return out

if __name__=="__main__":
    timed,lane,out=map(Path,sys.argv[1:])
    left,right=sys.stdin.read().split("###\n")
    ram,symbols=link(left)
    other,exclusions=link(right)
    assert ram==other
    doc=replay(timed,lane,ram)
    doc["exclusions"]=[symbols,exclusions]
    with (out/"attention_witness.json").open("x") as f:
        json.dump(doc,f,indent=2)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
