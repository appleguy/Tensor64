"""Replay 111-sector fills against all 308 signed readout PI calls on stock Image C."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
import shlex
import subprocess

from .. import v6_early_slates as e, v6_tied as tied
from .active_cut import DONORS
from .ledger import check, ticks


MODES=("phase","first8","l0","all")
POLICY="ringvalue611+row32.lookup__"
FOLDER="attention/append/readout-idle/integrated"
SECTOR=512
N=111


@dataclass(frozen=True)
class Strips:
    plan: dict
    calendar: tuple
    pages: tuple
    reads: tuple
    length: int

    def render(self):
        header=(self.plan["start"]%64,len(self.pages),len(self.calendar),
                ticks(self.length),self.plan["terms"]["checks"])
        rows=(header,*self.pages,*self.reads,*self.calendar)
        return "".join(" ".join(map(str,r))+"\n" for r in rows)


def head_plan(tr):
    stats=tr["readout"]
    start=int(tr["readout_start"])
    spans=[(int(a)-start,int(b)-start,r,s) for a,b,r,s in tr["spans"] if a>=start]
    total=int(tr["ticks"])-start
    check(tr["id"]=="b01" and tr["hz"]==46875000 and stats["start"]==1<<20
          and stats["pi_bytes"]==20160000 and total==20416511 and stats["pair"] is None,
          "different signed 32K strip donor")
    _,bands=e.fill._bands(dict(stats=stats,count=total,terms={"all":total},spans=spans))
    wires=[(a,b) for a,b,r,_ in spans if r==["pi"]]
    reads=tuple((a,n*tied.WIDTH) for a,n in tied.layout(stats["start"]))
    check(len(reads)==len(wires)==stats["requests"]==308 and
          all(n==(45360 if i==307 else 65520) for i,(_,n) in enumerate(reads)) and
          wires[0][1]==bands[0][0] and reads[-1][0]+reads[-1][1]==stats["end"],
          "changed signed head geometry")
    return total,bands,wires,reads


def validate_owners(owner,turn,plan):
    valid=e.initial(owner,turn)
    vacant=set(owner[1])-set(valid)
    keys=list(map(tuple,plan["keys"]))
    unique=set(keys)
    required={k for k in vacant if k[0]==0}
    mode=plan["mode"]
    check(mode in MODES and plan["start"]==turn["prefill"]["prefill_jobs"] and
          len(unique)==len(keys)==len(plan["jobs"])==plan["cursor"]-plan["start"]
          and unique<=vacant and (unique==vacant if mode=="all" else
                                  unique==required if mode=="l0" else
                                  len(unique)==8 and unique<=required if mode=="first8" else
                                  not unique),"wrong prompt phase or stable213 set")
    for (layer,key),(sector,n,cart) in zip(keys,plan["jobs"],strict=True):
        check((sector,n,cart)==(e.fill.BASES[layer*24+key],N,owner[1][layer,key]),
              "missing or misdirected prefix")
    homes=sorted(a for _,_,a in plan["jobs"])
    check(all(a%512==0 and a>=0x2530000 and a+N*SECTOR<=0x3700000 for a in homes)
          and all(a+N*SECTOR<=b for a,b in zip(homes,homes[1:])),"shared fill destination")


def bind(timing,plan,endpoints):
    wall,bands,wires,reads=timing
    groups=plan["groups"]
    terms=plan["terms"]
    size=len(groups)
    post=terms["publish"]//size if size else 0
    check((not size or post in (2542,2584)) and terms["poll"]==size*350 and
          terms["updates"]==len(plan["jobs"])*128 and plan["count"]==sum(terms.values()) and
          not plan["misses"] and not plan["drain"] and not terms["work"] and not terms["pi"],
          "requires a charged 16-band no-deferral input")
    schedule=[]
    def add(kind,index,a,b,payload):
        check(0<=a<b and (not schedule or schedule[-1][3]<=ticks(a)),"overlap at issue")
        schedule.append((kind,index,ticks(a),ticks(b),payload))
    add(2,0,*wires[0],reads[0][1])
    pages=[]
    charge=terms["checks"]
    for i,(base,lead,wire,work) in enumerate(bands):
        if i%16==0 and i//16<=size:
            g=i//16
            if g:
                old=groups[g-1]
                n=old["jobs"]
                offset=old["first"]-plan["start"]
                add(1,offset,base+charge,base+charge+350,n)
                charge+=350
                check(old["observed"]==base+charge,"nonmatching predicted observation")
                charge+=128*n
            if g<size:
                x=groups[g]
                n=x["jobs"]
                offset=x["first"]-plan["start"]
                width=post+350*int(x["first"]%64+n>64)
                add(0,offset,base+charge,base+charge+width,n)
                charge+=width
                check(x["band"]==i and x["posted"]==base+charge and
                      x["full_head"]==x["first"]+n and offset==len(pages)
                      and 1<=n<=8,"wrong post phase or wrap")
                commands=plan["jobs"][offset:offset+n]
                raw=e.joined.raw_service(endpoints,commands)
                check(x["end"]==x["posted"]+ceil(raw[-1]*e.fill.SERVICE["nominal"][0]),
                      "wrong donor price")
                # Use the underlying donor endpoints. Joint overlap arises
                # from arbitration. Never apply a measured ratio again here.
                for (sector,num,cart),a,b in zip(commands,[0,*raw[:-1]],raw,strict=True):
                    price=round(((b-a)*1000/46.875-22030-(num-1)*20940)/20)
                    check(num==N and 0<price<=100000,"bad effective startup")
                    pages.append((cart,sector,price))
        a,b=wires[i+1]
        check(a==base+lead and b-a==wire and work>=wire,"changed successor window")
        add(2,i+1,a+charge,a+charge+work,reads[i+1][1])
    check(charge==plan["count"] and len(pages)==len(plan["jobs"]) and
          len(schedule)==308+2*size and schedule[-1][3]<ticks(wall+charge),
          "lost cost or post")
    return Strips(plan,tuple(schedule),tuple(pages),reads,wall+charge)


def programs(root):
    def read(file):
        return json.loads(file.read_text())
    folder=root/FOLDER
    scores=read(folder/"score.json")["arms"]
    media=e.joined.v6_discovery.inputs(root.parents[3])["media"]["r"]
    seen={}
    for reader,path in (("a12","consumer/expert/native/signed/value/a12/retain"),
                        ("body","prefill/retain/packet")):
        timing=head_plan(read(folder/f"signed/trace-{reader}-strips.json"))
        prior=read(root/path/"admission.json")
        owner=e.allocation(prior["arena"])
        for d in DONORS:
            turn=prior["results"][e.ARM.format(d)]["turns"]["b01"]
            basis=[]
            for m in MODES:
                f=scores[reader]["results"][d][POLICY+m]["first_fills"]["b01"]
                check(f["mode"]==m and f["jobs"][:len(basis)]==basis,
                      "not a nested prior-only fill")
                validate_owners(owner,turn,f)
                series=bind(timing,f,media[d]["8"])
                basis=f["jobs"]
                key="phase" if m=="phase" else d+"_"+m
                if key in seen:
                    check(seen[key].render()==series.render(),"different reader, simulate separately")
                else:
                    seen[key]=series
    return seen


def files(build,tag):
    return build/f"strips_{tag}.input",build/f"strips_{tag}.log"


def execute(build,tag,series):
    inp,log=files(build,tag)
    if not inp.exists():
        with inp.open("x") as dst:
            dst.write(series.render())
    check(inp.read_text()==series.render(),"changed strip input")
    line=shlex.join(["./Vtb_chip","+DIGEST=/dev/null","+LIMIT=95000000","+STRIPS="+inp.name])
    cmd=(f"ulimit -c 0; set -C; if test ! -f {log.name}; then {line} >{log.name} 2>&1 || exit 1; fi; "
         f"awk '/^STRIPS_OK$/ {{ok++}} END {{exit !(ok==1)}}' {log.name}")
    r=subprocess.run(["fleet-ssh","-C",str(build),"mac.local",cmd])
    print(tag,r.returncode,flush=True)
    return r.returncode==0


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("build",type=Path)
    p.add_argument("--run",action="store_true")
    args=p.parse_args()
    data=programs(args.root.resolve())
    if args.run:
        with ThreadPoolExecutor(max_workers=3) as pool:
            ok=list(pool.map(lambda k:execute(args.build.resolve(),k,data[k]),data))
        check(all(ok),"failed strip simulation")
    else:
        for k,v in data.items():
            print(k,len(v.pages),len(v.reads),len(v.calendar))


if __name__=="__main__":
    cli()
