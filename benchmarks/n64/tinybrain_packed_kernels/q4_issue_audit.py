"""Read linked Q4S bodies and Ares DMA trace in place. Mac build host."""
from collections import Counter
import json
from pathlib import Path
import struct
import subprocess


def digest(name):
    return subprocess.check_output(["zhash",name],text=True).split()[0]


def trace():
    # Associate by exact program uploads and launch order. IPL Count
    # origin differs from the CSV. Do not splice their absolute stamps.
    runs=[]
    pending=entry=None
    for row in Path("events.csv").read_text().splitlines()[1:]:
        op,t,pc,a,b,n,d,_=row.split(",")
        t=int(t)
        pc,a,b,n,d=[int(z,16) for z in (pc,a,b,n,d)]
        # IPL3 also touches IMEM. Start at the first Q4S image load.
        if not runs and (op,a,n,d)!=("dma_start",4096,832,0):
            continue
        if op=="dma_start":
            assert pending is None
            pending=t,a,b,n,d
            if a==4096:
                assert n==832
                runs.append(dict(code=b,commands=[],launch=[],active=[]))
        if op=="dma_complete":
            start,addr,ram,count,wr=pending
            assert t>start and (a,b,n,d)==((addr+n)&4095,ram+n,count,wr)
            runs[-1]["commands"].append((addr,ram,count,wr,start,t))
            pending=None
        if op=="launch":
            runs[-1]["launch"].append(t)
        if op=="rsp_enter":
            assert pc==0 and entry is None
            entry=t
        if op=="rsp_exit":
            assert pc==0x108 and entry<t and pending is None
            runs[-1]["active"].append((entry,t))
            entry=None
    assert not pending and not entry
    assert len(runs)==60 and all(len(z["launch"])==1 for z in runs[:52])
    return runs[52:]


def audit(info,control_elf,pin):
    emu="../ares-imagec-20261229/imagec"
    rom="tinybrain_packed_kernels.z64"
    assert digest(emu)=="8d6ba179354e8eedcf498e8d896568f47c801cb448503bfca571be9286eef321"
    assert digest(control_elf)=="73fa94f855db9b3ec007080ea8d09b6d915cad36bcd6a69ed7827072269efd75"
    a,b=[Path("obj/"+key+".bin").read_bytes() for key in ("q4_strip","q4i")]
    assert len(a)==len(b)==832 and digest("obj/q4_strip.bin")==pin
    assert Path(control_elf).read_bytes().count(a)==1
    loop=[a[i:i+4] for i in range(0x180,0x320,4)]
    assert b==a[:0x180]+b"".join(loop[i] for i in info["order"])+a[0x320:]
    assert sum(x!=y for x,y in zip(a,b))>0
    assert loop[-2].hex()=="1d60ff99" and loop[-1].hex()=="4a1abdd0"
    syms={}
    for line in Path("cpu.nm").read_text().splitlines():
        parts=line.split()
        if len(parts)>=3:
            syms.setdefault(parts[-1],[]).append(int(parts[0],16)&0x1fffffff)
    images=[syms["tb_pk_"+name+"_start"][0] for name in ("q4s","q4i")]
    for addr,body in zip(images,[a,b]):
        assert addr%16==0 and Path(rom).read_bytes().count(body)==1
    # Validate MFC0 gaps in the hot CPU functions, including drain.
    elf=Path("obj/tinybrain_packed_kernels.elf").read_bytes()
    start=struct.unpack_from(">I",elf,28)[0]
    step,count=struct.unpack_from(">HH",elf,42)
    code={}
    for i in range(count):
        typ,off,va,_,size,*_=struct.unpack_from(">8I",elf,start+i*step)
        if typ==1:
            code.update((va+j,struct.unpack_from(">I",elf,off+j)[0]) for j in range(0,size-3,4))
    for addr,body in zip(images,[a,b]):
        assert all(code[0x80000000+addr+4*i]==w[0] for i,w in enumerate(struct.iter_unpack(">I",body)))
    sites=Counter()
    for line in Path("cpu.nm").read_text().splitlines():
        v=line.split()
        if len(v)!=4 or v[-1] not in ("main","lean_project_q4_strip","lean_drain","transfer.constprop.0"):
            continue
        addr=int(v[0],16)
        for pc in range(addr,addr+int(v[1],16),4):
            if code.get(pc,0)&0xffe0ffff==0x40004800:
                assert all(code[pc+i]==0 for i in (4,8,12,16))
                sites[v[-1]]+=1
    assert len(sites)==4
    log=Path("ares.log").read_text().splitlines()
    assert "QI,A,checks=52,integer=18688,output=3328,bad=0" in log
    assert log[-2]=="QI,END,cases=52,bad=0" and "done=1,failed=0" in log[-1]
    assert "commands=0,reads=0,sectors=0,faults=0" in log[-1]
    rows=[]
    for line in log:
        if line.startswith("QI,W,"):
            rows.append({k:int(v) for k,v in (z.split("=") for z in line.split(",")[2:])})
    assert [r["arm"] for r in rows]==[0,1,1,0,1,0,0,1]
    for i,(r,z) in enumerate(zip(rows,trace())):
        assert r["i"]==i and not r["bad"] and r["lo"]<r["go"]<r["last"]<r["hi"]
        assert z["code"]==images[r["arm"]] and len(z["launch"])==len(z["active"])==16
        c=z["commands"]
        assert len(c)==578 and c[1][:4]==(0xfa0,syms["q4_constants"][-1],16,0)
        for j,(enter,end) in enumerate(z["active"]):
            dm=c[2+j*36:2+(j+1)*36]
            assert enter<dm[0][4]<dm[-1][5]<end
            src=syms["qi_land"][0]+j*40960+(0x700 if j%2 else 0x13c0)
            raw=syms["q4s_raw"][-1]+16
            assert [v[:4] for v in dm if v[2]==1152]==[
                (0x780 if k%2 else 0x300,src+k*1184,1152,0) for k in range(24)]
            assert [v[:4] for v in dm if v[2]==528]==[
                (0,syms["prepared"][0]+k*528,528,0) for k in range(3)]
            assert [v[:4] for v in dm if v[3]]==[
                (0xc00,raw+64*k,64*n,1) for k,n in zip([0,2,5,8,11,14,17,20,23],[2]+[3]*7+[1])]
        r.update(prep=r["go"]-r["lo"],project=r["last"]-r["go"],drain=r["hi"]-r["last"],
                 wall=r["hi"]-r["lo"],dma_bytes=sum(v[2] for v in c),
                 launch_master=sum(y-t for (_,y),t in zip(z["active"],z["launch"])),
                 enter_master=sum(y-x for x,y in z["active"]),
                 nested_dma_master=sum(v[5]-v[4] for v in c[2:]),
                 upload_master=sum(v[5]-v[4] for v in c[:2]))
    stats={k:[sum(r[k] for r in rows if r["arm"]==arm)/4 for arm in (0,1)]
           for k in ("prep","project","drain","wall","launch_master","enter_master",
                     "nested_dma_master","upload_master")}
    delta=[(y["wall"]-x["wall"])*(1 if y["arm"] else -1) for x,y in zip(rows[::2],rows[1::2])]
    return dict(zhash={p:digest(p) for p in (emu,rom,control_elf,"obj/q4_strip.bin","obj/q4i.bin",
                "obj/tinybrain_packed_kernels.elf","events.csv","ares.log")},
                clock="Ares Count 46875000 Hz, _master 187500000 Hz",cost_model=info,
                images=images,count_sites=sites,cases=rows,mean=stats,paired_wall_delta=delta)
