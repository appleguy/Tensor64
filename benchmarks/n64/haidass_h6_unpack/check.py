"""Verify linked octets and the measured HVS pair loop against full integer dots.

The driver streams this checker and shared host interpreters into the SDK
directory. No guest CPU instructions or DMA calls are executed.
"""
from collections import Counter
from pathlib import Path
import json
import random
import struct
import subprocess


def ensure(check,why):
    if not check:
        raise ValueError(why)


def linked():
    text=Path("obj/w8.text").read_bytes()
    data=Path("obj/w8.data").read_bytes()
    original=Path("../haidass-vocab-sum-20261228/obj/w8.text").read_bytes()
    ensure(len(original)==1904 and text[:len(original)]==original,"native text drift")
    ensure(max(len(text),len(data))<=4096,"RSP footprint")
    symbols={}
    for line in subprocess.check_output([SDK+"/bin/mips64-elf-nm","-n","obj/w8.elf"],text=True).splitlines():
        fields=line.split()
        if len(fields)==3 and fields[2].startswith(("HVS_","H6_","H8_","HX_","W8_STATE")):
            symbols[fields[2]]=int(fields[0],16)&4095
    a=symbols["H6_Constants"]
    ensure(struct.unpack_from(">8H",data,a)==(63,1024,16,16384,64,48,256,0),"constants")
    pin={f:subprocess.check_output(["zhash","obj/w8."+f],text=True).split()[0] for f in ("text","data")}
    return dict(imem=len(text),dmem=len(data),prefix=len(original),symbols=symbols,pin=pin),text,data


def bodies(layout,text):
    a=layout["symbols"]
    def words(start,end):
        lo=a[start]
        hi=a[end] if isinstance(end,str) else lo+end*4
        return [x[0] for x in struct.iter_unpack(">I",text[lo:hi])]
    for label in ("H6","H8"):
        ensure(words(label+"_Acts",4)==words("H6_Acts",4),"activation variant")
        ensure(words(label+"_Total",6)[4:]==words("H6_Total",6)[4:],"lane constants")
    return dict(first=words("HVS_First","HVS_Pairs"),pairs=words("HVS_Pairs","HVS_Tail"),
                tail=words("HVS_Tail","HVS_Done"),octet=words("H6_Octet","H6_After"),
                eight=words("H8_Octet","H8_After"),acts=words("H6_Acts",4),
                constants=words("H6_Total",6)[4:])


def price(layout,blocks):
    def cost(key,repeat):
        def asm(w):
            i=machine.decode(w)
            if i.op=="sra":
                return f"sra {isa.GPR[i.rd]}, {isa.GPR[i.rt]}, {i.imm}"
            return i.assembly()
        code=pipe.parse_listing("\n".join(map(asm,blocks[key])))
        pc=layout["symbols"][{"first":"HVS_First","pairs":"HVS_Pairs",
                                "tail":"HVS_Tail","octet":"H6_Octet","eight":"H8_Octet"}[key]]
        cost=pipe.simulate(code,repeat=repeat,branch_target_aligned=pc%8==0)
        ops=Counter(i.op for i in code*repeat)
        return {**cost.as_dict(),"vu":sum(i.unit=="VU" for i in code)*repeat,
                "su":sum(i.unit=="SU" for i in code)*repeat,"ops":dict(ops)}
    plans={}
    for arm,body in (("native",dict(first=1,pairs=15,tail=1)),("six",dict(octet=4)),("eight",dict(eight=4))):
        pieces={key:cost(key,n) for key,n in body.items()}
        row={k:sum(v[k] for v in pieces.values()) for k in ("cycles","instructions","vu","su","dual_issue")}
        row.update(blocks=pieces,count=48*row["cycles"],weight_bytes=64*(768 if arm=="six" else 1024))
        plans[arm]=row
    return plans


def transpose(weights):
    """32 rows x K32 -> four octets, each with two 96-byte K16 fragments."""
    packed=bytearray()
    for base in range(0,32,8):
        for k in (0,16):
            fields=[[] for _ in range(6)]
            for row in weights[base:base+8]:
                side=0
                for i in range(4):
                    j=k+4*i
                    a,b,c,d=((v+128)//4 for v in row[j:j+4])
                    fields[i].append(a|b<<6|(c&15)<<12)
                    side|=(d|(c>>4)<<6)<<(8*(i%2))
                    if i%2:
                        fields[4+i//2].append(side)
                        side=0
            for values in fields:
                packed+=struct.pack(">8H",*values)
    ensure(len(packed)==768,"K32 payload")
    return packed


def chunk(data,layout,blocks,arm,weights,act,prev,slot,part):
    native=arm=="native"
    state=layout["symbols"]["W8_STATE"]
    pos=state+64+slot*1024
    out=state+0x8c0+128*part
    scratch=state+0x840
    d=bytearray(data)+bytearray([0xb5])*(4096-len(data))
    d[state:state+0xac0]=bytes([0xd6])*0xac0
    d[state:state+64]=struct.pack(">32h",*act)
    if native:
        payload=bytes(v&255 for row in weights for v in row)
    elif arm=="eight":
        payload=bytes(128+weights[j+i][k] for j in range(0,32,8) for k in range(32) for i in range(8))
    else:
        payload=transpose(weights)
    d[pos:pos+len(payload)]=payload
    d[out:out+128]=prev
    li=lambda r,v:isa.alu("addiu",isa.GPR.index(r),0,v)
    # Recreate scalar ingress and only the live vector inputs. The branch
    # displacement and every arithmetic and store word come from the link.
    code=[li("a0",out),li("t8",pos),li("t6",16 if native else 4),li("t9",scratch)]
    if not native:
        code+=blocks["constants"]
    code+=[li("t0",state)]
    code+=([isa.mem("lqv",16+k,8,k*16) for k in range(4)] if native else blocks["acts"])
    start=len(code)
    code+=(blocks["first"]+blocks["pairs"]+blocks["tail"] if native else blocks["octet" if arm=="six" else "eight"])+[13]
    result=machine.execute(code,d)
    ensure(result.g[24]==pos+len(payload) and result.g[14]==0,"early exit")
    ensure(result.g[4]==out+(120 if native else 128),"sum address")
    guarded=bytearray(result.dmem)
    guarded[out:out+128]=prev
    if native: guarded[scratch:scratch+128]=d[scratch:scratch+128]
    ensure(guarded==d,"DMEM write outside output")
    return result.dmem[out:out+128],result.steps-start-1


def sums(raw):
    fields=struct.unpack(">64H",raw)
    return [isa.sx(fields[16*i+j]+(fields[16*i+j+8]<<16),32) for i in range(4) for j in range(8)]


def lanes(style,g,part):
    rng=random.Random((style<<16)+(g<<4)+part)
    if style==0: return [[127]*32 for i in range(32)],[2047]*32
    if style==1: return [[-128]*32 for i in range(32)],[2047]*32
    if style==2: return [[127,-128]*16 for i in range(32)],[-2047,2047]*16
    if style==3: return [[(j+32*i)%256-128 for j in range(32)] for i in range(32)],[0]*32
    if style==4: return [[(j+32*i+g*13)%256-128 for j in range(32)] for i in range(32)],[int(j==g)*2047 for j in range(32)]
    actrng=random.Random((style<<16)+(g<<4))
    return [[rng.randrange(-128,128) for _ in range(32)] for _ in range(32)], [actrng.randrange(-2047,2048) for _ in range(32)]

def f32(x):
    return struct.unpack(">f",struct.pack(">f",x))[0]


def verify(data,layout,blocks,plans,samples):
    totals=Counter()
    winners=[]
    for style in range(samples):
        ref=[]
        refined=[]
        upper=[]
        for part in range(4):
            raw=bytes(128)
            packed=bytes(128)
            wide=bytes(128)
            rhs=[0]*32
            lows=[0]*32
            bias=minus=plus=0
            for g in range(16):
                weights,act=lanes(style,g,part)
                raw,n=chunk(data,layout,blocks,"native",weights,act,raw,part%2,part)
                packed,m=chunk(data,layout,blocks,"six",weights,act,packed,part%2,part)
                wide,h=chunk(data,layout,blocks,"eight",weights,act,wide,part%2,part)
                ensure(n==plans["native"]["instructions"] and m==plans["six"]["instructions"]
                       and h==plans["eight"]["instructions"],"dynamic counts")
                bias+=sum(act)*128
                minus+=3*sum(min(x,0) for x in act)
                plus+=3*sum(max(x,0) for x in act)
                native=struct.unpack(">32i",raw)
                coarse=[4*v-bias for v in sums(packed)]
                whole=[v-bias for v in sums(wide)]
                for i,row in enumerate(weights):
                    rhs[i]+=sum(w*x for w,x in zip(row,act))
                    lows[i]+=sum((w&3)*x for w,x in zip(row,act))
                    ensure(native[i]==whole[i]==rhs[i]==coarse[i]+lows[i],"exact dot mismatch")
                    ensure(coarse[i]+minus<=rhs[i]<=coarse[i]+plus,"integer certificate")
                    totals["partial_rows"]+=1
                totals["chunks_per_arm"]+=1
            for i,v in enumerate(rhs):
                scale=f32(f32(0.0031)*f32((1+(i+style)%9)/128))
                score=lambda x:f32(f32(x)*scale)
                ref.append(score(v))
                refined.append(score(coarse[i]+lows[i]))
                upper.append(score(coarse[i]+plus))
                ensure(score(coarse[i]+minus)<=ref[-1]<=upper[-1],"float endpoints")
        best=0
        for i in range(1,len(ref)):
            if upper[i]>refined[best] and refined[i]>refined[best]:
                best=i
        ensure(struct.pack(">128f",*ref)==struct.pack(">128f",*refined)
               and best==max(range(128),key=ref.__getitem__),"score bits or winner mismatch")
        totals["complete_rows"]+=128
        winners.append(best)
    return dict(totals,bands=samples,winners=winners)


def run(samples):
    layout,text,data=linked()
    blocks=bodies(layout,text)
    plans=price(layout,blocks)
    tested=verify(data,layout,blocks,plans,samples)
    return dict(layout=layout,issue=plans,checks=tested)

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.295
