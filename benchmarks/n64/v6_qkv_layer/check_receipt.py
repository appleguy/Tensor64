"""Check the captured phase order, aligned byte cuts, and exclusive reuse."""
import argparse
import json
from pathlib import Path

from emit import RELOC, TRAIN, cuts, pinned

ARMS="frrfrffrfr"
LAND=(0x28ab80,0x64ff00,0x27df00,0x477f00,0x641f00)
PI_BYTES=611328
O_BYTES=312576
QKV_LENS=24
O_LENS=13


def expected():
    table=cuts()
    for b in range(1,12):
        for address,off,size in table[f"O{b}"]:
            yield 20+b,off,0x10000000+address-RELOC,LAND[b%4]+off,size,b%4


def qkv_expected():
    globals_={}
    exec(pinned(TRAIN,"v6_qkv_train","check_receipt.py"),globals_)
    return tuple(globals_["expected"]("t"))


def parse(lines, mode):
    entries=[line.rstrip().split(",") for line in lines if line.startswith("V6QL,")]
    rows=iter((parts[1],dict(item.split("=",1) for item in parts[2:])) for parts in entries)
    plan=qkv_expected()+tuple(expected())
    assert len(plan)==QKV_LENS+O_LENS
    expected_bytes=(28416,)*16+(52224,)*4+(28416,)*12

    def read(kind, **required):
        name,data=next(rows,("EOF",{}))
        if name!=kind or any(data.get(k)!=str(v) for k,v in required.items()):
            raise ValueError((kind,required,name,data))
        return data

    def n(row,k):
        return int(row[k],0)

    def delta(new,old):
        return (new-old)&0xffffffff

    def order(*values):
        if list(values)!=sorted(values) or values[-1]>=0x80000000:
            raise ValueError(f"invalid Count chronology {values}")

    read("IMAGE",mode=mode,ok=1)
    read("BOOT",build="v6ql28",memory=8388608,schema=1,cases=10)
    read("PLAN",arms=ARMS,diag_first=8,layer=3,live=34,
         qkv_lens=QKV_LENS,qkv_bytes=PI_BYTES,o_lens=O_LENS,o_bytes=O_BYTES)
    lease=read("LEASE",land_lines=14872,scratch_lines=1536)
    l0,l1,l2=(n(lease,k) for k in ("start","land_end","scratch_end"))
    order(0,delta(l1,l0),delta(l2,l0))
    read("PREFLIGHT",raw_words=384,raw_bad=0,guard_bad=0,ok=1)
    cases=[]
    for i,arm in enumerate(ARMS):
        full=arm=="f"
        profile=read("PROFILE",id=i,mode=mode,ok=1)
        if profile["boot"]!=profile["restored"]:
            raise ValueError("unrestored profile")
        if mode=="image_c":
            if n(profile,"data")!=0xf0028 or [n(profile,k)>>16 for k in
                ("fast_on","fast_end","fast_off")] != [0x5b06,0x5b06,0x5b00]:
                raise ValueError("FAST profile absent at endpoint")
        elif profile["data"]!=profile["boot"]:
            raise ValueError("unexpected fallback profile")
        pre=read("PRE",id=i,seed=1 if i>=8 else i//4,q_lines=48,v_lines=3264 if full else 512)
        setup=read("SETUP",id=i)
        case=read("CASE",id=i,arm=arm,diag=int(i>=8),qkv_lens=QKV_LENS,qkv_bytes=PI_BYTES,
                  o_lens=O_LENS,o_bytes=O_BYTES,qk_mask="0xffff",v_mask="0xf",o_mask="0xfff",
                  weight_lines=10560 if full else 0,o_lines=528 if full else 96)
        phase=read("PHASE",id=i)
        pre0=n(setup,"act_lo")
        origin=n(case,"start")

        def at(row,k):
            return delta(n(row,k),origin)

        order(0,*(delta(n(setup,k),pre0) for k in ("act_hi","phase_lo","phase_hi","const_lo","const_hi")),
              *(delta(n(pre,k),pre0) for k in ("v_lo","v_hi","q_lo","q_hi","pi_lo","pi_hi")),delta(origin,pre0))
        if (n(pre,"q_status")|n(pre,"v_status"))&4:
            raise ValueError("prelanding PI error")
        qkv,end=at(case,"qkv_end"),at(case,"end")
        stamps={k:at(phase,k) for k in ("rope","append","attention","attention_end","prep","prep_end","o")}
        order(0,qkv,*stamps.values(),end,n(profile,"window"))
        item=dict(id=i,arm=arm,total=end,qkv=qkv,phases=stamps,
                  pre_q=delta(n(pre,"q_hi"),n(pre,"q_lo")),
                  pre_v=delta(n(pre,"v_hi"),n(pre,"v_lo")),
                  pre_pi=delta(n(pre,"pi_hi"),n(pre,"pi_lo")),
                  setup={k:delta(n(setup,k+"_hi"),n(setup,k+"_lo")) for k in ("act","const","phase")})
        if i>=8:
            owners={0:0,4:16}
            retired={}
            transfers=[]
            joined={0:0,16:0}
            received={}
            previous=0
            for j,(band,off,src,dst,size,slot) in enumerate(plan):
                row=read("PI",id=i,seq=j,band=band,off=off,bytes=size,wr=size-1)
                if (n(row,"src"),n(row,"dst"))!=(src,dst) or n(row,"status")&4:
                    raise ValueError("PI geometry or status")
                lo,length,join,idle,clear=(at(row,k) for k in ("open","len","join","idle","clear"))
                order(previous,lo,length,join,idle,clear,end)
                order(0,clear,qkv) if j<QKV_LENS else order(qkv,lo,end)
                previous=clear
                received[band]=received.get(band,0)+size
                ready=received[band]==expected_bytes[band]
                if n(row,"ready")!=ready:
                    raise ValueError("part committed as complete")
                if ready:
                    joined[band]=clear
                transfers.append(dict(band=band,slot=slot,lo=lo,len=length,join=join,idle=idle,clear=clear,
                                      busy=bool(n(row,"status")&3)))
            for kind,indices,label in (("QK",range(16),0),("V",range(16,20),0),("O",range(12),20)):
                for b in indices:
                    row=read(kind,id=i,band=b)
                    lo,hi=at(row,"lo"),at(row,"hi")
                    order(joined[b+label],lo,hi,qkv if kind!="O" else end)
                    if kind=="V":
                        order(0,n(row,"work"),hi-lo)
                    retired[b+label]=hi
            for transfer in transfers:
                s,b=transfer["slot"],transfer["band"]
                previous_owner=owners.get(s)
                if previous_owner!=b:
                    if previous_owner is not None and transfer["lo"]<retired[previous_owner]:
                        raise ValueError("weight slot overwritten before last CPU/SP reader")
                    owners[s]=b
            if tuple(owners[s] for s in range(5))!=(28,29,30,31,16):
                raise ValueError("unexpected final landing owners")
            item.update(pi=transfers,retired=retired)
        read("CHECK",id=i,raw_bad=0,qkv_bad=0,kv_bad=0,attn_bad=0,o_bad=0,
             bytes_bad=0,guard_bad=0,dmem_bad=0,ok=1)
        cases.append(item)
    read("END",mode=mode,cases=10,errors=0,restored=1)
    if next(rows,None):
        raise ValueError("extra rows")
    return dict(mode=mode,rows=len(entries),cases=cases,lease=(delta(l1,l0),delta(l2,l1)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt",type=Path)
    cli.add_argument("--mode",default="fallback",choices=("fallback","image_c"))
    args=cli.parse_args()
    print(json.dumps(parse(args.receipt.read_text(errors="replace").splitlines(),args.mode),indent=2))
