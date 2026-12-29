"""Resident Q/K/V/O matrix interiors on the ordinary shared PI planner."""
from pathlib import Path
import json,sys
from codesign.tick_e2e import joint_guest as j
from joint_v8 import jr,grant,ticks,workload,PACKED_HASH,PACKED_LBA,RAM
from head_pi_v8 import distribute
import resident_attention_build as rq
from mixed_build import deployed_lookup

def catalog():
    saved=rq.build.EXTRA
    try:
        rq.build.EXTRA={**saved,"v8_lookup_generated.h":deployed_lookup()}
        lbas=iter(rq.attention_map())
    finally:
        rq.build.EXTRA=saved
    cart=0x12200800
    matrices=[]
    for layer in range(12):
        for role,n in zip("qkvo",(12,4,4,12)):
            matrix=[]
            valid,size=(52224,52224) if role=="v" else (28416,28672)
            for i in range(n):
                lba=next(lbas)
                key=f"l{layer}.{role}.{64*i}"
                band=jr.Band(key,PACKED_HASH,layer,0,role,64*i,
                    (lba-PACKED_LBA)*512,lba,size//512,size,valid)
                matrix.append((band,cart))
                cart+=size
            matrices.append(matrix)
    assert next(lbas,None) is None and cart==0x12d94800
    return matrices

def project_ticks(timed):
    """Use projection brackets only. Never transfer ROM read prices."""
    values={}
    for source,role in (("sync","q4"),("sync-value","v")):
        doc=json.loads((timed/source/"score.json").read_text())
        cap,=doc["captures"].values()
        bands=[b for r in cap["result"]["runs"] if not r["compact"] for b in r["bands"]]
        for first in (True,False):
            duration=[b["leave"]-b["enter"] for b in bands if (b["i"]==0)==first]
            values[role,first]=round(sum(duration)/len(duration))
    return values

def prices(p,matrices,proxy):
    op=p["operators"]["attention"]
    sizes=[b.pi_bytes for m in matrices for b,_ in m]
    n=len(sizes)
    r=p["resident_attention"]
    if (r["ready"],r["hits"],r["hit_bytes"],r["fills"],op["sd"],op["reads"])!=(
            n,n,sum(sizes),0,0,n):
        raise ValueError("requires warm resident attention")
    setup,tail=distribute(op["rail"]-op["pi"],[p["rail"]["cache"]+p["rail"]["arm"],
                                                 p["rail"]["join"]+p["rail"]["restore"]])
    return list(zip(distribute(setup,[1]*n),distribute(op["pi"],sizes),
        distribute(tail+op["reader"]-op["rail"],[1]*n),
        (proxy["v" if b.role=="v" else "q4",b.row==0] for m in matrices for b,_ in m)))

def wave(matrix,costs,ram):
    requests,carry,setup,uses,bindings=[],[],{},{},{}
    for (band,source),(post,pi,join,use) in zip(matrix,costs,strict=True):
        k=band.id
        carry.append(jr.Resident("cart",band,source,"prefill."+k,"rq.full"))
        requests.append(jr.Request(k,band,"route",(k+".use",),ticks(1),ticks(pi),ticks(join)))
        setup[k]=ticks(post)
        uses[k+".use"]=ticks(use)
        bindings[k+".use"]=dict(row=band.row,rows=64,source=source,lba=band.lba,
                                valid=band.valid_bytes,padded=band.pi_bytes)
    model=workload("attention."+requests[0].id,requests,uses,bindings)
    return j.Wave(model,tuple(requests),{"cart":grant([(matrix[0][1],
        matrix[-1][1]+matrix[-1][0].pi_bytes)]),"rdram":grant(ram)},tuple(carry),
        jr.Policy(mode="fixed",keep=tuple(("cart",x.band.id) for x in requests)),
        frozenset(x.id for x in requests[1:]),setup)

def pair(w):
    early,_,audit=j.plan(w,refine=False)
    serial=j.matched_serial(w,early)
    rows=[j.emit(w,p) for p in (serial,early)]
    assert sorted(rows[0])==sorted(rows[1])
    return rows,serial,early,audit

def phases(timed):
    data=json.loads((timed/"fixed-slots/JOINT-GUEST-SCORE.json").read_text())
    cap,=data["captures"].values()
    return cap["result"]["phases"]

def source(matrices,phase,ram,proxy):
    costs=prices(phase,matrices,proxy)
    parts=[]
    i=0
    for m in matrices[:4]:
        rows,*_=pair(wave(m,costs[i:i+len(m)],ram))
        for arm,stream in zip(("serial","early"),rows):
            parts.append(j.array("jg_"+m[0][0].role+"_"+arm,stream))
        i+=len(m)
    return "".join(parts)

if __name__=="__main__":
    timed,out=map(Path,sys.argv[1:])
    blob=source(catalog(),phases(timed)[2],RAM,project_ticks(timed))
    with (out/"attention_actions.inc").open("x") as f:
        f.write(blob)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
