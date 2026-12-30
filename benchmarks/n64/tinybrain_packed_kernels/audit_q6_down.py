"""Read the two linked images and one synthetic Ares trace in place on Mac Pro."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean
import struct
import subprocess

DEPLOY = Path("../tinybrain-q4w-final-20261230")
ORDER = (0,1,2,3,3,2,1,0,2,0,3,1,1,3,0,2)
ARM = ("page2", "plain", "late", "sig1")


def digest(path):
    return subprocess.check_output(["zhash",path],text=True).split()[0]


def symbols(path):
    out=defaultdict(list)
    for line in path.read_text().splitlines():
        p=line.split()
        if len(p) in (3,4):
            out[p[-1]].append((int(p[0],16)&0x1fffffff,int(p[1],16) if len(p)==4 else 0))
    return out


def segment(elf, address, size):
    hdr=struct.unpack_from(">I",elf,28)[0]
    step,num=struct.unpack_from(">HH",elf,42)
    for i in range(num):
        typ,off,va,_,n,*_=struct.unpack_from(">8I",elf,hdr+i*step)
        pos=(address|0x80000000)-va
        if typ==1 and 0<=pos and pos+size<=n:
            return elf[off+pos:off+pos+size]
    raise ValueError(hex(address))


def linked():
    s=symbols(Path("cpu.nm"))
    ref=symbols(next((DEPLOY/"build").glob("*.nm")))
    elf=Path("obj/tinybrain_packed_kernels.elf").read_bytes()
    original=next((DEPLOY/"build").glob("*.elf.stripped")).read_bytes()
    rom=Path("tinybrain_packed_kernels.z64")
    published=next(DEPLOY.glob("*.z64"))
    hashes={p.name:digest(p) for p in (rom,published,Path("../ares-imagec-20261229/imagec"))}
    assert hashes[published.name]=="d49d087047f34f49a2c9433adbf46979e14648ae0ec43406518d90d95876ce87"
    for name,path,n in (("q6",Path("../v6-consumer-v1-20261227/obj/q6.bin"),672),
                        ("strip",DEPLOY/"build/q6_strip.bin",1720)):
        image=path.read_bytes()
        assert len(image)==n
        hashes[name]=digest(path)
        for sym,body,r in ((s,elf,rom),(ref,original,published)):
            addr=sym["tb_pk_"+name+"_start"][0][0]
            assert addr%8==0 and segment(body,addr,n)==image and r.read_bytes().count(image)==1
    assert hashes["strip"]=="cfa27de165f9d8853d069ed8ae3be020dafe2532e20e55b5023ae37711b402b1"
    a=segment(elf,*s["reduce"][-1])
    b=segment(original,*ref["reduce"][0])
    assert len(a)==len(b)==900
    delta=[(i,a[i:i+4].hex(),b[i:i+4].hex()) for i in range(0,len(a),4) if a[i:i+4]!=b[i:i+4]]
    # The sealed control differs only at one GP-relative constant.
    assert all(x[:4]==y[:4]=="c784" for _,x,y in delta) and len(delta)<=1
    sites=Counter()
    for f in ("main","wait_sp","upload_code","transfer","transfer.constprop.0","lean_drain",
              "lean_project","lean_plain","lean_late","lean_project_q6_down"):
        for addr,size in s[f]:
            code=segment(elf,addr,size)
            for j in range(0,size,4):
                if int.from_bytes(code[j:j+4],"big")&0xffe0ffff==0x40004800:
                    assert code[j+4:j+20]==bytes(16)
                    sites[f]+=1
    assert sites["main"]>=5
    return s,dict(zhash=hashes,reduce_word_diffs=delta,count_gap_sites=sites,
                  deployed_project=ref["tb_pk_project"][0][1],
                  linked_text={f:s[f][-1][1] for f in ("lean_project","lean_plain","lean_late","lean_project_q6_down")})


def events():
    active=dma=run=None
    for line in Path("events.csv").read_text().splitlines()[1:]:
        op,t,pc,a,b,n,d,_=line.split(",")
        t=int(t)
        pc,a,b,n,d=(int(i,16) for i in (pc,a,b,n,d))
        if op=="dma_start" and a==4096 and n in (672,1720):
            if run is not None:
                assert not dma and not active
                yield run
            run=dict(strip=n==1720,cmd=[],launch=[],sp=[],signals=[],config=[])
        if run is None:
            continue
        strip=run["strip"]
        if op=="dma_start":
            assert not dma
            dma=(a,b,n,d,t)
        elif op=="dma_complete":
            base,ram,length,wr,start=dma
            assert (a,b,n,d)==((base+n)&4095,ram+n,length,wr) and t>start
            run["cmd"].append((*dma,t))
            dma=None
        elif op=="launch":
            assert b==(0 if strip else 32) and a==(0xa8d if strip else 0x8d)
            run["launch"].append(t)
        elif op=="config":
            run["config"].append((a,b))
        elif op=="rsp_enter":
            assert active is None and pc==(0 if strip else 32)
            active=t
        elif op=="status" and active and a&256:
            run["signals"].append((len(run["launch"])-1,len(run["cmd"]),t))
        elif op=="rsp_exit":
            assert not dma and active and t>active and pc==(0x1a8 if strip else 0x294)
            run["sp"].append((active,t))
            active=None
    assert not dma and not active
    yield run


def validate(run,s,arm,first,count):
    lean=count==12
    def adr(key):
        return s[key][-1 if lean else 0][0]
    strip=arm!=0
    assert run["strip"]==strip
    raw=adr("strip_raw" if strip else "raw")
    expected=[(4096,adr("tb_pk_strip_start" if strip else "tb_pk_q6_start"),1720 if strip else 672,0),
              (0xfa0,adr("q6_constants"),32,0)]
    config=[]
    for i in range(first,first+count):
        src=adr("qd_land")+40960*i+(0x1700 if i%2 else 0x440)
        for slab in range(2):
            p=src+slab*8*1680
            r=raw+slab*13*96
            expected.append((0,adr("prepared")+slab*288,288,0))
            values=[p,r,8,0] if strip else [0,0x240,0xf60,16]*8
            config.extend((0xfc0+4*(j%4),v) for j,v in enumerate(values))
            for tile in range(8):
                expected.append((0x8c0 if strip and tile%2 else 0x240,p+tile*1680,1664,0))
                if not strip:
                    expected.append((0xf60,raw,32,1))
                elif tile>=2:
                    expected.append((0xf40+32*(tile%2),r+(tile-2)*96,32,1))
            if strip:
                expected.extend([(0xf40,r+6*96,32,1),(0xf60,r+7*96,32,1)])
    assert run["config"]==config
    cmds=run["cmd"]
    actual=[x[:4] for x in cmds]
    assert expected==actual,(arm,first,count,[(a,b) for a,b in zip(expected,actual) if a!=b][:3])
    assert len(run["launch"])==len(run["sp"])==count*(2 if strip else 16)
    signals={}
    for j,completed,t in run["signals"]:
        if strip:
            ret=cmds[2+17*j:completed]
            assert sum(op[3] for op in ret)>=4
            signals.setdefault(j,t)
    if arm==3:
        assert all(i in signals for i in range(1,2*count,2))
    nested=0
    for j,(lo,hi) in enumerate(run["sp"]):
        if strip:
            chunk=cmds[2+17*j:2+17*(j+1)]
            assert chunk[1][5]<=lo and lo<=chunk[2][4] and chunk[-1][5]<=hi
            nested+=sum(end-start for *_,start,end in chunk[2:])
        else:
            pos=2+17*(j//8)+1+2*(j%8)
            assert cmds[pos][5]<=lo and hi<=cmds[pos+1][4]
    return dict(launches=len(run["launch"]),commands=len(cmds),bytes=sum(x[2] for x in cmds),
                rsp_master=sum(end-start for start,end in run["sp"]),
                nested_dma_master=nested,
                other_dma_master=sum(end-start for *_,start,end in cmds)-nested)


def average(rows):
    return {key:mean(r[key] for r in rows) for key in rows[0]}


def audit():
    s,link=linked()
    log=Path("ares.log").read_text().splitlines()
    assert log[-2]=="Q6D,END,cases=104,bad=0" and "done=1,failed=0" in log[-1]
    assert "commands=0,reads=0,sectors=0,faults=0" in log[-1]
    cached=Counter(int(m[1],16) for line in log if (m:=re.search(r"RDRAM address 0x([0-9a-f]+) which is cached",line)))
    assert all(any(addr<=a<addr+32 for addr,_ in s["raw"]) for a in cached)
    data={k:[list(map(int,line.split(",")[2:])) for line in log if line.startswith("QD,"+k+",")] for k in "WD"}
    assert len(data["W"])==32 and len(data["D"])==8
    epochs=iter(events())
    totals=Counter()
    def verify(arm,i,count):
        r=validate(next(epochs),s,arm,i,count)
        totals.update(r)
        return r
    groups={}
    for kind in range(4):
        for i in range(12 if kind<2 else 1):
            for arm in range(4):
                verify(arm,i,1)
        if kind>=2:
            continue
        rows={a:[] for a in ARM}
        for index,arm in enumerate(ORDER):
            k,j,a,lo,go,warm,last,hi,page,upload,bad=data["W"].pop(0)
            assert (k,j,a,bad,page)==(kind,index,arm,0,3 if arm else 2)
            assert lo<go<warm<last<hi and 0<upload<warm-go
            rows[ARM[arm]].append(dict(index=index,prep=go-lo,cold=warm-go,upload=upload,
                warm11=last-warm,project=last-go,drain=hi-last,wall=hi-lo,
                **verify(arm,0,12)))
        diag={}
        for arm in range(4):
            k,a,*v=data["D"].pop(0)
            assert (k,a)==(kind,arm)
            keys="wall launches issue span poll dma dspan dpoll fold in_span folds last sig_wait"
            line=diag[ARM[arm]]=dict(zip(keys.split(),v))
            assert line["fold"]-line["in_span"]==line["last"]
            assert line["launches"]==(2 if arm else 16) and line["dma"]==(6 if arm else 36)
            assert bool(line["sig_wait"])==(arm==3)
            verify(arm,0,1)
        savings={n:[x["wall"]-y["wall"] for x,y in zip(rows[n],rows["sig1"])] for n in ARM[:3]}
        groups[("normal","mixed")[kind]]=dict(runs=rows,mean={a:average(r) for a,r in rows.items()},
            savings=savings,diagnostic=diag)
    assert next(epochs,None) is None
    return dict(link=link,baseline_cache_advisories={hex(k):v for k,v in cached.items()},
                epochs=144,trace_total=totals,terminal=log[-1],groups=groups)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
