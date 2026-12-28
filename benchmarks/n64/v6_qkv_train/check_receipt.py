"""Validate the V6QT schema, page cuts and reader lifetimes."""
import argparse
import json
from pathlib import Path

ARMS = "lttltlltlt"
LANDINGS = (0x28AB80, 0x64FF00, 0x27DF00, 0x477F00, 0x641F00)
LENGTHS = (28416,)*16 + (52224,)*4 + (28416,)
CONTROL = tuple(range(1,16)) + (17,18,19,20)
TRAIN = (
    (17,1),(1,0),(2,0),(3,0),(4,0),(17,0),
    (18,0),(4,1),(5,0),(6,0),(7,0),(8,0),
    (19,0),(9,1),(9,0),(10,0),(11,0),(19,1),
    (12,0),(13,0),(13,1),(14,0),(15,0),(20,0),
)


def pieces():
    """Independently cut the native contiguous body at page seams."""
    result = []
    src = 0x1C60000
    for size in LENGTHS:
        span = []
        off = 0
        while off < size:
            part = min(size-off,0x20000-src%0x20000)
            span.append((off,0x10000000+src-0x1BC0000,part))
            src,off = src+part,off+part
        result.append(span)
    return result


def expected(arm):
    bands = pieces()
    path = (TRAIN if arm == "t" else
            [(b,i) for b in CONTROL for i in (
                (1,0) if b in (9,17) else range(len(bands[b])))])
    for b,i in path:
        off,src,size = bands[b][i]
        slot = 4 if b==16 else b-16 if 17<=b<=19 else 0 if b==20 or arm=="t" else b%4
        yield b,off,src,LANDINGS[slot]+off,size,slot


def parse(lines, mode):
    rows = iter((token[1],dict(item.split("=",1) for item in token[2:]))
                for line in lines if line.startswith("V6QT,")
                for token in [line.rstrip().split(",")])

    def read(kind, **fields):
        actual, row = next(rows,("EOF",{}))
        if kind!=actual or any(row.get(k)!=str(v) for k,v in fields.items()):
            raise ValueError((kind,fields,actual,row))
        return row

    def n(row, key):
        return int(row[key],0)

    def order(*values):
        if list(values)!=sorted(values) or values[-1]>=0x80000000:
            raise ValueError(f"bad Count chronology: {values}")

    read("IMAGE",mode=mode,ok=1)
    read("BOOT",build="v6qt28",memory=8388608,schema=1,cases=10)
    read("PLAN",arms=ARMS,diag_first=8,layer=3,live=34,qk=16,v=4,groups=8,lens=24,bytes=611328)
    cases = []
    for i, arm in enumerate(ARMS):
        profile = read("PROFILE",id=i,mode=mode,ok=1)
        if profile["restored"]!=profile["boot"]:
            raise ValueError("profile restore")
        if mode=="image_c":
            if n(profile,"data")!=0xf0028 or [
                n(profile,k)>>16 for k in ("fast_on","fast_end","fast_off")
            ] != [0x5b06,0x5b06,0x5b00]:
                raise ValueError("FAST profile")
        elif profile["data"]!=profile["boot"]:
            raise ValueError("fallback profile")
        case=read("CASE",id=i,arm=arm,diag=int(i>=8),lens=24,bytes=611328,
                  qk_mask="0xffff",v_mask="0xf",o_ready=1)
        origin=n(case,"start")

        def at(row,key):
            return (n(row,key)-origin)&0xffffffff

        end=at(case,"end")
        order(0,end,n(profile,"window"))
        diagnostics = []
        if i>=8:
            joined={0:0,16:0}
            received={}
            clear=0
            for j,(b,off,src,dst,size,slot) in enumerate(expected(arm)):
                pi=read("PI",id=i,seq=j,band=b,off=off,bytes=size,wr=size-1)
                if (n(pi,"src"),n(pi,"dst"))!=(src,dst) or n(pi,"status")&4:
                    raise ValueError(f"PI geometry/status {i}:{j}")
                opened,length,join,idle,retired=(at(pi,k) for k in ("open","len","join","idle","clear"))
                order(clear,opened,length,join,idle,retired,end)
                clear=retired
                received[b]=received.get(b,0)+size
                ready=received[b]==LENGTHS[b]
                if n(pi,"ready")!=ready:
                    raise ValueError(f"partial-ready error {i}:{j}")
                if ready:
                    joined[b]=clear
                diagnostics.append(dict(band=b,slot=slot,opened=opened,clear=clear,
                                        issue=length-opened,residual=idle-join,retire=clear-idle))
            qk={}
            for b in range(16):
                q=read("QK",id=i,band=b)
                lo,hi=at(q,"lo"),at(q,"hi")
                order(joined[b],lo,hi,end)
                qk[b]=(lo,hi)
            owners={0:0,4:16}
            for d in diagnostics:
                slot,b=d["slot"],d["band"]
                prev=owners.get(slot)
                if prev!=b:
                    if prev is not None and (prev>=16 or qk[prev][1]>d["opened"]):
                        raise ValueError("slot reused before its last reader")
                    owners[slot]=b
            values=[]
            for b in range(16,20):
                row=read("V",id=i,band=b)
                lo,hi,work=at(row,"lo"),at(row,"hi"),n(row,"work")
                order(joined[b],lo,lo+work,hi,end)
                values.append(work)
        read("CHECK",id=i,raw_bad=0,qk_bad=0,v_bad=0,bytes_bad=0,guard_bad=0,dmem_bad=0,ok=1)
        item=dict(id=i,arm=arm,total=end,diag=i>=8,v1_hit=n(case,"v1_hit"),v3_hit=n(case,"v3_hit"))
        if diagnostics:
            item.update(v_work=values,qk_work=[hi-lo for lo,hi in qk.values()],pi=diagnostics)
        cases.append(item)
    read("END",mode=mode,cases=10,errors=0,restored=1)
    if next(rows,None):
        raise ValueError("extra receipt rows")
    return dict(mode=mode,rows=122,cases=cases,paired_t_minus_l=[
        (a["total"]-b["total"])*(1 if a["arm"]=="t" else -1)
        for a,b in zip(cases[:8:2],cases[1:8:2])])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("--mode",default="fallback",choices=("fallback","image_c"))
    args=parser.parse_args()
    print(json.dumps(parse(args.receipt.read_text(errors="replace").splitlines(),args.mode),indent=2))
