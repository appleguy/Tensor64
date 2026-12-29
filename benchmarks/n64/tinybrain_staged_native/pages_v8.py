"""Compile detached bypass actions for the measured Image C reader."""
from dataclasses import replace
from pathlib import Path
import sys,json
from codesign.tick_e2e import joint_guest as j, joint_pages as pg
from joint_v8 import bypass,descriptors,ticks,grant
from joint_placement_v8 import load,PACKED_HASH
import joint_v8

ROOT=Path(joint_v8.__file__).parent
A=(0x12000200,0x12010200)
B=(0x12010800,0x12017800)
APERTURE=(0x12000000,0x12020000)
HZ=46875000

def phases(timed):
    score=json.loads((timed/"fixed-slots/JOINT-ATTENTION-SCORE.json").read_text())
    cap=score["active"]["captures"]["joint-attention-active"]
    return cap["result"]["phases"]

def geometry():
    slots,_=load(ROOT/"placement.json")
    # Only the transient scratch aperture is shared, never concurrently with
    # native scratch, other gate/down groups, or unrelated reader accesses.
    return ((0x10800000,0x11b40000),(0x12200000,0x12e00000),
            *((base-4,base+n+4) for base,n in slots))

def price(p,down):
    op=p["operators"]["down" if down else "gate"]
    exp=p["resident_expert"]
    count=(exp["fills"]+exp["bypass"])//28*(12 if down else 16)
    return op["sd"]/count,op["pi"]/op["reads"]

def bind(base,p,ram,down,startup=0,extra=0,detached=False):
    sd,pi=price(p,down)
    req=[]
    for i,r in enumerate(base.requests):
        # Reconstruct full service by adding back the current project proxy
        # on interior edges. Never count that already hidden time as a gain.
        use=base.model.event_prices[base.requests[i-1].consumers[0]].value if i else 0
        # Down is a mixed-shape sensitivity, outside the guest intervention.
        scale=r.band.sd_sectors/45 if down else 1
        req.append(replace(r,sd=ticks(sd*scale+use),pi=ticks(pi*scale)))
    cart=replace(grant((A,B)),exclusions=geometry())
    return replace(base,requests=tuple(req),grants={"rdram":grant((ram,)),"cart":cart},
                   pages=pg.Pages(APERTURE,4,detached,startup,extra))

def solve(w):
    early,control,audit=j.plan(w,refine=False)
    streams=[j.emit(w,x) for x in (control,early)]
    assert sorted(streams[0])==sorted(streams[1])
    return streams,control,early

def compile_plans(timed,out,ram):
    p=phases(timed)[2]
    layers=descriptors(timed)
    pins=p["resident_expert"]["pin"]
    doc=dict(pages=[A,B],guards=[[lo-4,hi] for lo,hi in (A,B)],aperture=APERTURE,
             landings=[ram],image=PACKED_HASH,exclusions=geometry(),conditional=True,
             startup_ticks=round(250*HZ/1e6),extra_ticks=round(35*HZ/1e6),streams={})
    code=[]
    for name,layer,down in (("gate",1,False),("down_q4",1,True),("down_half",10,True)):
        base=bypass(layers[layer],down,name,pins[layer])
        w=bind(base,p,ram,down,doc["startup_ticks"],doc["extra_ticks"],True)
        streams,control,early=solve(w)
        assert early.result.makespan<control.result.makespan
        for arm,rows,plan in zip(("control","early"),streams,(control,early)):
            key="jg_"+name+"_"+arm
            code.append(j.array(key,rows))
            doc["streams"][key]=dict(ticks=plan.result.makespan,
                sectors=[r.band.sd_sectors for r in w.requests],
                valid=[r.band.valid_bytes for r in w.requests],
                timeline={k:[v.start,v.end] for k,v in plan.witness.items()})
            print(key,plan.result.makespan,rows[:8])
    for file,data in (("pages_actions.inc","".join(code)),("pages_witness.json",json.dumps(doc,indent=2)+"\n")):
        with (out/file).open("x") as f:
            f.write(data)

if __name__=="__main__":
    timed,out=map(Path,sys.argv[1:3])
    start=int(sys.argv[3],0)
    compile_plans(timed,out,(start,start+65536))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
