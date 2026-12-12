"""GQAX v1 witness. Require the captured paired fixture, ordered grid and every output."""
import hashlib
import json
from pathlib import Path

CAPTURE="ec4edc11b78aab90228f5677d42d4f86728e515818fe5ac87dd7c0f392f7dc09"
FIXTURE="4682157ec925ab391ec5eede4752c4f777418ecce2c0cdd8d6b98fe5f5eb9951"
MAGIC=bytes.fromhex("00b7f55bfdc1fad41395f5d319daf7110b2cfc9f17d609da")
ROW=19728
COUNTS=("issue","qk","bridge","av","finish","drain","total")


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fnv(b):
    h=2166136261
    for x in b:
        h=((h^x)*16777619)&0xffffffff
    return f"{h:08x}"


def check(log,rom,*,console_session=None,with_rows=False):
    raw=Path(log).read_bytes()
    lines=raw.decode(errors="replace").splitlines()
    image=Path(rom).read_bytes()
    need(image.count(MAGIC)==1 and b"GQAX,START,1,E3fix-ceea59df," in image,"ROM protocol")
    off=image.index(MAGIC)
    data=image[off:off+ROW*16]
    need(sha(data)==FIXTURE and CAPTURE.encode() in image and FIXTURE.encode() in image,"fixture")
    need([x for x in lines if x.startswith("ROM_SHA256=")]==["ROM_SHA256="+sha(image)],"ROM identity")
    need(not any(x.startswith(("ERROR,","T64BENCH,CRASH","WFOUR,","CEIL,","PANEL,")) for x in lines),"unexpected records")
    ares=[x[12:] for x in lines if x.startswith("ARES_SHA256=")]
    sessions=[x for x in lines if x.startswith("T64RUNNER,SESSION")]
    if console_session:
        need(not ares and sessions==["T64RUNNER,SESSION,id="+console_session] and lines[0]==sessions[0],"session")
    else:
        need(not sessions and lines[0]=="EMU Ares, Vulkan ICDs disabled" and len(ares)==1 and
             len(bytes.fromhex(ares[0]))==32,"emulator")
    items=[x.split(",") for x in lines if x.startswith("GQAX,")]
    need(len(items)==387 and items[0][:2]==["GQAX","BOOT"],"grid")
    old,idle,loaded=(int(v,16) for v in items[0][2:])
    need((old&3)==0 and (idle&7)==0 and (loaded&7)==0,"PI boot")
    need(items[1]==["GQAX","START","1","E3fix-ceea59df",CAPTURE,FIXTURE,fnv(data),str(len(data)),
                    "3","16","8","1"],"start")
    order=[(t,(j+3*t)%16,(z+3*j+5*t)%8) for t in range(3) for j in range(16) for z in range(8)]
    signatures=[fnv(data[ROW*(i+1)-512:ROW*(i+1)]) for i in range(16)]
    rows=[]
    for k,(trial,case,mode) in enumerate(order):
        x=items[k+2]
        need(len(x)==23 and x[:2]==["GQAX","R"] and tuple(map(int,x[2:5]))==(trial,case,mode),"missing or stale record")
        ticks=list(map(int,x[5:12]))
        need(all(0<=v<46875000 for v in ticks) and min(ticks[1:5])>0 and
             sum(ticks[:-1])==ticks[-1],"timing")
        prior,phase,restored,status=(int(z,16) for z in x[12:16])
        need(prior==restored and phase==0x000f0305 and not status&7,"PI timing or error")
        need(x[16:22]==["0"]*6 and x[22]==signatures[case],"QK, coefficients, scales, AV, output or PI bytes")
        rows.append(dict(trial=trial,id=case,mode=mode,pi_status=status,pi_prior=prior,**dict(zip(COUNTS,ticks))))
    stop=items[-1]
    need(len(stop)==7 and stop[:6]==["GQAX","DONE","1","1","384","18257"] and
         int(stop[6],16)&15==3,"termination")
    result=dict(evidence="PHYS" if console_session else "EMU",protocol="GQAX1",rom_sha=sha(image),log_sha=sha(raw),
                fixture=FIXTURE,source=CAPTURE,offset=off,phase="000f0305",boot=[old,idle,loaded],
                signatures=signatures,checks=len(rows),qk=len(rows)*256,coeff=len(rows)*256,
                av=len(rows)*128,output=len(rows)*128,pi_bytes=len(rows)//4*16512)
    if ares:
        result["ares_sha"]=ares[0]
    if with_rows:
        result["rows"]=rows
    return result


if __name__=="__main__":
    import sys
    print(json.dumps(check(*sys.argv[1:])))
