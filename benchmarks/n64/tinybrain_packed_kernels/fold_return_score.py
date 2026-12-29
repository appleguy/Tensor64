"""Reprice the existing linked standalone controls in place. No builds or device I/O."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys


def observe():
    """Mac side. Return only the small decoded evidence and in-memory IMEM slices."""
    def digest(name):
        return subprocess.check_output(["zhash",name],text=True).split()[0]

    elf=Path("obj/tinybrain_packed_kernels.elf")
    rom=Path("tinybrain_packed_kernels.z64")
    old=Path("../joint-decision-domain-700-20261229/build/"
             "tinybrain_joint_mixed_issue_cache_strip_imem_session_decision.elf")
    assert digest(old)=="73fa94f855db9b3ec007080ea8d09b6d915cad36bcd6a69ed7827072269efd75"
    files={"v":"../v6-value-a12-20261228/obj/value_ucode.bin",
           "h":"../v6-head-signed-stream-20261228/obj/strip.bin",
           "r":"obj/rollv.bin","vf":"obj/retv.bin","hf":"obj/reth.bin",
           "q":"../tinybrain-q4-issue-20261229/obj/q4_strip.bin",
           "qi":"../tinybrain-q4-issue-20261229/obj/q4i.bin"}
    code={k:Path(name).read_bytes() for k,name in files.items()}
    syms=defaultdict(list)
    for line in Path("cpu.nm").read_text().splitlines():
        parts=line.split()
        if len(parts)>=3:
            syms[parts[-1]].append(int(parts[0],16)&0x1fffffff)
    programs={}
    for k,s in zip(("v","h","r","vf","hf"),
                   ("tb_pk_q8","tb_pk_strip","rollv","retv","reth"),strict=True):
        addr,=syms[s+"_start"]
        programs[addr]=k
        assert addr%16==0
        assert elf.read_bytes().count(code[k])==rom.read_bytes().count(code[k])==1
        assert syms[s+"_end"]==[addr+len(code[k])]
    assert all(old.read_bytes().count(code[k])==1 for k in ("v","h","q"))
    log=Path("ares.log").read_text()
    assert log.count("FR,END,")==1 and "FR,END,cases=6,bad=0" in log
    assert "FR,AUDIT,pairs=4128,output=2656,bad=0" in log
    assert "commands=0,reads=0,sectors=0,faults=0" in log and "failed=0" in log
    # Distinguish the clean read-only aliases from a dirty store. No
    # coherence assumption is made on behalf of other runtime users.
    warnings=re.findall(r'writing to RDRAM address (0x\w+) which is cached.*?'
                        r'loaded at CPU PC: (0x\w+)\s+SP DMA started at (CPU|RSP) PC: (0x\w+)',log,re.S)
    assert len(warnings)==log.count("which is cached")
    listing={int(m[1],16):m[2] for m in re.finditer(
        r"^([a-f0-9]{8}):\s+[a-f0-9]{8}\s+(\w+)",Path("cpu.lst").read_text(),re.M)}
    accesses=Counter()
    shared=syms.get("fr_joint",[])
    for ptr,pc,_,_ in warnings:
        op=listing[int(pc,16)&0xffffffff]
        assert op in ("lh","lhu","lw","lwc1","lb","lbu")
        name,=[k for k,n in (("fr",2496),("fr_joint",2496),("raw",256),("strip_raw",2496))
               for b in syms[k] if 0<=int(ptr,16)-b-(16 if k.startswith("fr") else 0)<n]
        accesses[name+"."+op]+=1

    # Cold code DMA distinguishes every test and timing group. Only
    # enter/exit deltas in master ticks are used, never an absolute merge.
    series=[]
    dma=active=None
    for row in Path("events.csv").read_text().splitlines()[1:]:
        kind,t,pc,a,b,n,d,_=row.split(",")
        t=int(t)
        pc,a,b,n,d=[int(v,16) for v in (pc,a,b,n,d)]
        if not series and not (kind=="dma_start" and a==4096 and b in programs):
            continue
        if kind=="dma_start":
            assert dma is None and b%8==0 and n%8==0
            if a==4096:
                assert active is None and n==len(code[programs[b]]) and d==0
                series.append(dict(k=programs[b],ops=[],sp=[]))
            dma=t,a,b,n,d
        elif kind=="dma_complete":
            lo,addr,ram,count,wr=dma
            assert t>lo and (a,b,n,d)==((addr+n)&4095,ram+n,count,wr)
            series[-1]["ops"].append((addr,ram,count,wr))
            dma=None
        elif kind=="rsp_enter":
            assert active is None and pc==0
            active=t
        elif kind=="rsp_exit":
            assert active is not None and active<t and dma is None and (t-active)%3==0
            series[-1]["sp"].append((t-active)//3)
            active=None
    assert dma is None and active is None and len(series)==40
    it=iter(series)
    times=iter(line for line in log.splitlines() if line.startswith("FR,TIME,"))
    receipt=[]
    for rows,plan in [(64,"crffrcfcrrcf"),(104,"cffcfccf"),(72,"cffcfccf")]:
        v=rows==64
        baseline="v" if v else "h"
        count=24 if v else 3
        for key in [baseline,baseline+"f"]*2:
            obs=next(it)
            assert obs["k"]==key and len(obs["sp"])==count
        for number,arm in enumerate(plan):
            obs=next(it)
            line=next(times)
            fields=dict(x.split("=") for x in line.split(",")[2:])
            assert fields.pop("arm")==arm
            x={k:int(val) for k,val in fields.items()}
            assert (x["rows"],x["k"],x["bad"])==(rows,number,0)
            assert x["start"]<x["cold"]<x["warm"]<x["end"]
            f=arm=="f"
            key="r" if arm=="r" else baseline+("f" if f else "")
            assert obs["k"]==key and len(obs["sp"])==count*2
            ops=obs["ops"]
            first=1+(not v)+f
            assert [(a,n,d) for a,b,n,d in ops[1:first]]==(
                ([] if v else [(0xfa0,32,0)])+([(0xfe0,16,0)] if f else []))
            per=(len(ops)-first)//2
            assert ops[first:first+per]==ops[first+per:]
            band=ops[first:first+per]
            act=syms["prepared"][0]
            if v:
                dest=shared[0]+16 if shared else (syms["fr"][-1]+16 if f else syms["raw"][1 if arm=="c" else 2])
                source=syms["value_band"][0]+16
                expected=[]
                for i in range(24):
                    if i%8==0:
                        expected.append((0x880 if f else 0x800,act+i//8*512,512,0))
                    expected.extend([(0,source+i*2176,2176 if f else 2048,0),
                                     (0xa80 if f else 0xa00,dest,512 if f else 256,1)])
                assert band==expected
            else:
                dest=shared[0]+16 if shared else (syms["fr"][-1]+16 if f else syms["strip_raw"][-1])
                tiles=rows//8
                reads=[op for op in band if not op[3]]
                writes=[op for op in band if op[3]]
                assert reads==[op for slab in range(3) for op in (
                    [(0,act+slab*288,288,0)]+
                    [(0x240 if i%2==0 else (0x8d0 if f else 0x8c0),
                      syms["packed"][0]+1680*(slab*tiles+i),1680 if f else 1664,0)
                     for i in range(tiles)])]
                assert writes==[((0x180+i%2*64) if f else (0xf40+i%2*32),
                                  dest+96*(13*(slab%2)+i),64 if f else 32,1)
                                 for slab in range(3) for i in range(tiles)]
            receipt.append(dict(x,arm=arm,key=key,warm_sp=sum(obs["sp"][count:]),
                                cold_sp=sum(obs["sp"][:count]),return_address=dest,
                                warm_n=per,warm_bytes=sum(op[2] for op in band),
                                cold_extra=sum(op[2] for op in ops[:first])))
    assert next(times,None) is None and next(it,None) is None
    return dict(receipt=receipt,cache_warnings=accesses,images={k:v.hex() for k,v in code.items()},
                shared=bool(shared),symbols={k:syms[k] for k in
                    ("prepared","result","value_band","packed","fr_joint","fr","raw","strip_raw")},
                pins={k:digest(v) for k,v in dict(files,rom=rom,elf=elf,
                      emulator="../ares-imagec-20261229/imagec").items()})


def bound(images):
    """One normal path per kernel. Strip dispatch/DMA polling is outside Q6 tile."""
    from codesign.pipeline.rsp import bind_stream
    def span(start,end):
        return list(range(start,end,4))
    for key,image in images.items():
        if key in ("q","qi"):
            pcs=span(0x180,0x320)*8
            successor=0x320
        elif key in ("v","r"):
            pcs=span(0,16)+span(16,0x144)*8+[0x144]
            successor=None
        elif key=="vf":
            pcs=span(0,0x1c)+(span(0x1c,0x1ec)+span(0x21c,0x274))*8+[0x274]
            successor=None
        elif key in ("h","hf"):
            pcs=span(0x20,0x5c)+span(0x60,0x27c)*16
            pcs+=span(0x27c,0x298) if key=="h" else span(0x27c,0x314)+span(0x344,0x39c)
            successor=0x30c if key=="h" else 0x414
        else:
            raise ValueError(key)
        yield key,bind_stream(image,pcs,next_pc=successor)


def score():
    import fold_return_run as run
    from codesign.pipeline.rsp import simulate_rsp
    program=Path(__file__).read_text().split("\ndef bound(")[0]
    result=json.loads(subprocess.check_output(
        ["fleet-ssh","-C",run.base.BUILD,"mac.local","python3","-B","-"],
        input=program+"\nprint(json.dumps(observe()))\n",text=True))
    assert run.SHARED==result["shared"]
    images={k:bytes.fromhex(v) for k,v in result.pop("images").items()}
    result["uncalibrated_pipeline"]={}
    for key,instructions in bound(images):
        prices=result["uncalibrated_pipeline"][key]={}
        for pairing in ("conservative_v1","ares_registers_v2"):
            sim=simulate_rsp(instructions,pairing=pairing)
            prices[pairing]=dict(cycles=sim.cycles,ops=sim.instructions,
                                 dual=sim.dual_issues,stalls=sim.stalls,hazards=len(sim.hazards))
    for row in result["receipt"]:
        row.update(first=row["cold"]-row["start"],second=row["warm"]-row["cold"],
                   drain=row["end"]-row["warm"],total=row["end"]-row["start"])
    fields=("first","second","drain","total","warm_sp","warm_n","warm_bytes","cold_extra")
    result["averages"]={}
    for name in sorted({(r["rows"],r["arm"]) for r in result["receipt"]}):
        rows=[r for r in result["receipt"] if (r["rows"],r["arm"])==name]
        assert len(rows)==4
        result["averages"]["%d%s"%name]={k:mean(r[k] for r in rows) for k in fields}
    return result


if __name__=="__main__":
    print(json.dumps(score(),indent=2))
