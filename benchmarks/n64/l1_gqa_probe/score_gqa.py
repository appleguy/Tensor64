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


def append_signature(data,trial,linear):
    """Independent whole-image reconstruction including poisoned adjacent slots."""
    image=bytearray([0xa5])*(4*16928)
    for h in range(4):
        record=data[(4*trial+h)*ROW:(4*trial+h+1)*ROW]
        start=16928*h+16
        for t in range(trial,128,2) if trial<2 else range(128):
            for d in range(64):
                image[start+512*(t//8)+8*d+(t%8)]=record[776+64*t+d]
                v=64*t+d if linear else 1024*(d//8)+8*t+(d%8)
                image[start+8192+v]=record[8968+64*t+d]
            k=start+16384+4*t
            image[k:k+2]=record[264+2*t:266+2*t]
            image[k+2:k+4]=record[520+2*t:522+2*t]
    return fnv(image)


def check_writes(items,data):
    writes=[]
    signatures={(r,linear):append_signature(data,r,linear) for r in range(4) for linear in (False,True)}
    for i,x in enumerate(items):
        r,j=divmod(i,5)
        mode=(j+2*r)%5
        n=64 if r<2 else 128
        need(len(x)==13 and x[:5]==["GQAX","WRITE",str(r),str(mode),str(n)],"write grid")
        times=list(map(int,x[5:8]))
        need(all(0<v<46875000 for v in times),"write timing")
        prior,phase,restored,status=(int(z,16) for z in x[8:12])
        need(prior==restored and phase==0x000f0305 and not status&7,"write PI")
        need(x[12]==signatures[r,mode in (1,2)],"append witness %d/%d"%(r,mode))
        writes.append(dict(trial=r,mode=mode,positions=n,keys=times[0],values=times[1],scales=times[2],
                           signature=x[12],pi_prior=prior,pi_status=status))
    return writes


def check_chain(items,signatures,bridge=False):
    rows=[]
    order=[(t,(j+t)%4,(i+t+3*j)%6) for t in range(6) for j in range(4) for i in range(6)]
    if bridge:
        order=[(t,g,(i+t+3*g)%8) for t in range(8) for j in range(4)
               for g in [(j+t)%4] for i in range(8)]
    need(len(items)==len(order),"chain length")
    for row,(t,g,m) in zip(items,order):
        calls=6 if bridge or m%3==2 else 8
        need(len(row)==20 and row[:2]==["GQAX","BRIDGE" if bridge else "CHAIN"] and
             tuple(map(int,row[2:6]))==(t,g,m,calls),"chain order or command count")
        tick=list(map(int,row[6:13]))
        need(all(0<=v<46875000 for v in tick) and min(tick[1:5])>0 and
             sum(tick[:-1])==tick[-1],"chain times")
        prior,phase,restored,status=(int(z,16) for z in row[13:17])
        need(prior==restored and phase==0x000f0305 and not status&7,"chain PI")
        need(row[17:19]==["0","0"] and row[19]==signatures[4*g+3],"chain output or PI")
        rows.append(dict(trial=t,group=g,mode=m,launches=calls,pi_prior=prior,pi_status=status,
                         **dict(zip(("issue","send","wait","bridge","finish","drain","total"),tick))))
    return rows


LIVE_PIN="31dcf9663f78f4706f96f7b8a8de1b00a28fd74adbf5edd0865d08bb3b619542"


def check_live(items):
    need(len(items)==512,"prefix rows")
    rows=[]
    fingerprints=[{} for _ in range(4)]
    for pos,x in enumerate(items):
        step,j=divmod(pos,4)
        length=(step*53)%128+1
        group=(length-1)%4
        arm=(j+step//4)%4
        need(len(x)==20 and x[:2]==["GQAX","LIVE"] and
             tuple(map(int,x[2:6]))==(length,group,arm,6),"prefix order or length")
        tick=list(map(int,x[6:13]))
        need(all(0<=v<46875000 for v in tick) and min(tick[1:5])>0 and
             sum(tick[:-1])==tick[-1],"prefix ticks")
        prior,phase,restored,status=(int(v,16) for v in x[13:17])
        need(prior==restored and phase==0x000f0305 and not status&7,"prefix PI")
        need(x[17:19]==["0","0"] and len(x[19])==8,"prefix bytes")
        fingerprints[arm][length]=x[19]
        rows.append(dict(length=length,group=group,arm=arm,launches=6,pi_prior=prior,
                         pi_status=status,output=x[19],
                         **dict(zip(("issue","send","wait","bridge","finish","drain","total"),tick))))
    for signatures in fingerprints:
        need(sha("".join(signatures[i] for i in range(1,129)).encode())==LIVE_PIN,"prefix oracle")
    return rows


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
    has_writes=b"GQAX,WRITE," in image
    has_chain=b"GQAX,CHAIN," in image
    has_live=b"GQAX,LIVE," in image
    has_bridge=b"GQAX,BRIDGE," in image
    need(not has_bridge or has_live,"bridge requires live panel")
    need(not has_live or has_chain,"prefix requires chain")
    need(not has_chain or has_writes,"chain requires append test")
    need(len(items)==(1319 if has_bridge else 1063 if has_live else 551 if has_chain else 407 if has_writes else 387) and items[0][:2]==["GQAX","BOOT"],"grid")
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
    if has_writes:
        result["writes"]=check_writes(items[386:406],data)
    if has_chain:
        result["chain"]=check_chain(items[406:550],signatures)
        result["chain_pi_bytes"]=72*66048
    if has_live:
        result["live"]=check_live(items[550:1062])
        result["live_pin"]=LIVE_PIN
        result["live_pi_bytes"]=256*66048
    if has_bridge:
        result["bridge"]=check_chain(items[1062:-1],signatures,bridge=True)
        result["bridge_pi_bytes"]=128*66048
    if ares:
        result["ares_sha"]=ares[0]
    if with_rows:
        result["rows"]=rows
    return result


if __name__=="__main__":
    import sys
    print(json.dumps(check(*sys.argv[1:])))
