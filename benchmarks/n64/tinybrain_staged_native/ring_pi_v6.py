"""LIST RAM alternatives from the live adapter's admitted packet description."""
from dataclasses import replace
from pathlib import Path
import sys
from ring_v6 import wave,v,put,j,rr
import precision_v6 as pv


def inputs(timed,link):
    nm=pv.link(link)
    cap=nm["hp_second"][1]-nm["hp_second"][0]
    base,end=nm["buffer"]
    assert base+cap<=end
    windows=((base,base+cap),nm["hp_second"])
    seen={}
    desc=v.desc.default()
    for layer in v.descriptors(timed):
        for expert,requests in v.batches(layer[2]):
            packets=v.desc.expert_packets(desc,requests)
            shape=tuple((x.band.role,x.band.pi_bytes,x.band.valid_bytes) for x in packets)
            if shape in seen:
                continue
            seen[shape]=True
            w=wave(layer,requests,ram=windows[0])
            eligible=frozenset(b.id for a,b in zip(requests,requests[1:])
                               if (a.band.role=="down")== (b.band.role=="down"))
            yield desc["expert_layers"][requests[0].band.layer]["group"].lower(),replace(w,eligible=eligible,ring=replace(w.ring,split_pi=True),
                 grants={**w.grants,"rdram":v.grant(windows)})


def compile_tables(timed,link,out):
    tables=[]
    for tag,w in sorted(inputs(timed,link)):
        single=replace(w,grants={**w.grants,"rdram":v.grant(w.grants["rdram"].windows[:1])})
        rows=j.emit(single,j.plan(single,refine=False)[0])
        tables.append(j.array("jg_roll_"+tag+"_single",rows))
        fast,base,audit=j.plan(w,refine=False)
        for label,p in (("control",base),("early",j.candidate(w,frozenset(),{}, {},True))):
            rows=j.emit(w,p)
            print(tag,label,p.result.makespan,fast.result.makespan,rows[6:14])
            tables.append(j.array("jg_roll_"+tag+"_"+label,rows))
    put(out/"ring_pi_cut.inc","\n".join(tables))

if __name__=="__main__":
    compile_tables(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
