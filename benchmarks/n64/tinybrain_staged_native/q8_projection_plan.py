"""Emit full original Q8 projection read windows through the existing planner."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

GUEST = Path(__file__).resolve().parent
sys.path[:0] = [str(GUEST), str(GUEST.parent / "tinybrain"), str(GUEST.parents[2])]

from codesign.tick_e2e import joint_guest as j, joint_homes as h, joint_residency as jr
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.joint_precision import Access, Geometry, Precision
from joint_precision_q8_host import MODEL, MODEL_BLOB, MODEL_BYTES, REVISION, native
from joint_v8 import grant, workload


def geometry(meta, lane_bytes):
    """Project native sector callbacks from the original decoder and GGUF."""
    text=native("tinybrain.c")
    def constant(name):
        return int(re.search(rf"\b{name}\s*=\s*(\d+)\b",text)[1])
    sector,group,block=(constant(name) for name in ("SECTOR","GROUP","BLOCK"))
    band=re.search(r"\bBAND\s*=\s*(\d+)\s*\*\s*\(D / GROUP\)\s*\*\s*BLOCK",text)
    if not band or meta["kind"]!=constant("Q8_0"):
        raise ValueError("native Q8 band binding changed")
    cols,rows=meta["dims"]
    if cols <= 0 or cols % group or rows <= 0:
        raise ValueError("invalid native Q8 tensor")
    stride=cols//group*block
    buffer=int(band[1])*(constant("D")//group)*block+sector
    native_rows=(buffer-sector)//stride
    # Preserve the existing half-band split where it fits a landing.
    fragment_rows=min((native_rows+1)//2,(lane_bytes-2*(sector-1))//stride)
    if native_rows < 1 or fragment_rows < 1:
        raise ValueError("Q8 fragment cannot fit the linked landing")
    start=meta["offset"]
    ceil=lambda n: (n+sector-1)//sector*sector
    floor=lambda n: n//sector*sector
    for row in range(0,rows,native_rows):
        last=min(row+native_rows,rows)
        valid=start+row*stride
        base=floor(valid)
        retained=sector if row and valid!=base else 0
        cursor=base+retained
        packets=[]
        for r in range(row,last,fragment_rows):
            n=min(fragment_rows,last-r)
            off=start+r*stride
            end=ceil(off+n*stride)
            source=floor(off)
            if not source<=cursor<end<=meta["file_bytes"] or end-source>lane_bytes:
                raise ValueError("Q8 packet exceeds file or landing")
            packets.append(dict(row=r,rows=n,offset=off,valid_bytes=n*stride,
                                file=source,padded=end-source,
                                skip=cursor-source,bytes=end-cursor))
            cursor=end
        yield dict(row=row,rows=last-row,source=base+retained,bytes=cursor-base-retained,
                   retained=retained,packets=packets),sector,buffer


def solve(window, cfg, sector, buffer_size):
    ram_base,ram_size=cfg["q8_ram"]
    land=ram_size//2
    base,size=cfg["buffer"]
    if size!=buffer_size:
        raise ValueError("configured CPU buffer differs from native projection buffer")
    packets=window["packets"]
    requests,carry,catalog,prices,bind,setup=[],[],[],{},{},{}
    def price(value):
        return Quantity(value,"cp0_tick","model","host-only Q8 assembly sensitivity")
    end=0
    for i,p in enumerate(packets):
        key=f"q{i}"
        use=key+".consume"
        rd=p["file"]
        padded=p["padded"]
        b=jr.Band(key,MODEL_BLOB,0,0,"q",p["row"],rd,rd//sector,
                  padded//sector,padded,p["valid_bytes"],0)
        catalog.append((end,end+padded))
        carry.append(jr.Resident("cart",b,end,key+".host",key+".staged"))
        requests.append(jr.Request(key,b,"route",(use,),price(1),price(padded),price(1)))
        prices[use]=price(p["bytes"])
        bind[use]=dict(p,cpu=base+window["retained"]+sum(s["bytes"] for s in packets[:i]))
        setup[key]=price(1)
        end+=padded
    model=workload("q8.projection",requests,prices,bind)
    program=h.Program("host",(),(),((),)*len(requests))

    def trace(w,plan,detail):
        placed={r.id:r for r in plan.reservations}
        for t in plan.transfers:
            addr=placed[t.ram].address
            issue=plan.witness[t.events["pi_issue"]]
            yield Access(issue.start,issue.end,"PI",addr,t.band.pi_bytes)
            use=t.consumers[0]
            span=plan.witness[use]
            p=bind[use]
            for off in range(0,p["bytes"],64):
                n=min(64,p["bytes"]-off)
                mid=off+(n+1)//2
                yield Access(span.start+off,span.start+mid,"R",addr+p["skip"]+off,n)
                yield Access(span.start+mid-1,span.start+off+n,"W",p["cpu"]+off,n)

    arms={}
    for name,count in (("one",1),("two",2)):
        relative=tuple((i*land,(i+1)*land) for i in range(count))
        windows=tuple((ram_base+a,ram_base+b) for a,b in relative)
        wave=j.Wave(model,tuple(requests),dict(cart=grant(catalog),rdram=grant(windows)),
                    tuple(carry),jr.Policy(mode="fixed",keep=tuple(("cart",r.id) for r in requests)),
                    frozenset(r.id for r in requests[1:]),setup)
        spec=Precision(Geometry(**cfg["geometry"]),windows,((name,windows),),trace,
                       cfg["prices"],cfg["seconds"],((0,0),)*count)
        out,p=h.select(wave,(h.Home("buffer",base,size,(base,),64),),(program,),precision=spec)
        if p.traffic.pi_bytes!=end or p.traffic.sd_calls:
            raise ValueError("planned Q8 PI traffic changed")
        arms[name]=dict(actions=out["actions"],ram=relative,precision=out["precision"])
    return dict(window,cart=catalog,arms=arms)


def build(meta,cfg):
    if (meta["name"],meta["file_bytes"])!=("blk.0.attn_q.weight",MODEL_BYTES):
        raise ValueError("unexpected GGUF identity")
    land=cfg["q8_ram"][1]//2
    windows=[]
    for window,sector,buffer in geometry(meta,land):
        windows.append(solve(window,cfg,sector,buffer))
    return dict(schema="tick-precision-v1",model="V6",revision=REVISION,image=MODEL_BLOB,
                status="host_only",tensor=meta,sector=sector,landing=land,windows=windows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    cmd="python3 -B - "+shlex.quote(MODEL)+" "+shlex.quote(MODEL_BLOB)
    meta=json.loads(subprocess.check_output(["fleet-ssh","flux",cmd],
               input=(GUEST/"precision_header.py").read_bytes()))
    doc=build(meta,json.loads(args.config.read_text()))
    with args.output.open("x") as file:
        json.dump(doc,file,indent=2)
        file.write("\n")
    print("native reads",len(doc["windows"]),"fragments",sum(len(w["packets"]) for w in doc["windows"]))


if __name__=="__main__":
    main()
