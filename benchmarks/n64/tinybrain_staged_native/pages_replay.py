"""Compare real jg_run host callback order to the compiled bypass rows."""
import re,sys,json
from pathlib import Path
from collections import Counter

def check(arm,doc,header,log):
    body=header.split("jg_gate_"+arm+"[] = {")[1].split("};")[0]
    actions=re.findall(r"{(\d+), JG_(SD|PI)_ISSUE, (\d+), 0, 0}",body)
    spec=doc["streams"]["jg_gate_"+arm]
    n=len(spec["sectors"])
    assert len(actions)==2*n
    before,sep,_=log.partition("SD_SUCCESS")
    assert sep
    media=[]
    pages=[]
    edges=[]
    for line in before.splitlines():
        if line.startswith(("PI,","SD,")):
            op,lba,addr,size=line.split(",")
            event=(op,int(lba),int(addr,16),int(size)*(512 if op=="SD" else 1))
            media.append(event)
            if event[2] in [p[0] for p in doc["pages"]] and event[3]==512*spec["sectors"][0]:
                pages.append(event)
        if line.startswith("EDGE,"):
            _,phase,lba,addr,pending=line.split(",")
            edges.append((int(phase),int(lba),int(addr,16),int(pending)))
    assert edges and len(edges)%n==0 and len(pages)==2*len(edges)
    counts=Counter()
    for start in range(0,len(edges),n):
        group=edges[start:start+n]
        assert len({e[0] for e in group})==1
        counts[group[0][0]]+=1
        expected=[]
        pending=set()
        for index,op,slot in actions:
            i=int(index)
            _,lba,addr,busy=group[i]
            assert addr==doc["pages"][int(slot)][0]
            if op=="SD":
                pending.add(i)
            else:
                pending.remove(i)
                assert busy==len(pending)
            expected.append((op,lba,addr,512*spec["sectors"][i]))
        assert pages[2*start:2*(start+n)]==expected
    print(arm,counts,"pending at PI",sum(r[-1] for r in edges),"of",len(edges))
    return {op:[r for r in media if r[0]==op] for op in ("SD","PI")}

if __name__=="__main__":
    root,logs=map(Path,sys.argv[1:])
    doc=json.loads((root/"pages_witness.json").read_text())
    header=(root/"pages_actions.inc").read_text()
    a,b=[check(arm,doc,header,(logs/("joint_pages_"+arm+"_host.log")).read_text())
         for arm in ("control","early")]
    assert a==b
    print("identical per-rail LBA, address and bytes",{op:len(seq) for op,seq in a.items()})
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
