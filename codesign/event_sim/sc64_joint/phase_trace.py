"""Run matched ordinary and diagnostic captures from the actual b01 input files."""
import argparse
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import subprocess

from . import frame,pack_trace
from .ledger import check

FAST=233
SLOW=235
PACKED=203


def handoffs(root,build,prior):
    for d,mode,s,tr,w,h,f,log in pack_trace.cases(root,build,prior):
        if mode==PACKED:
            yield d,mode,s,tr,w,h,f,log
            yield d,SLOW,s,tr,w,h,f,build/f"pack_{d}_{SLOW}.log"


def split(first):
    """Hold total card delay fixed at each command, moving 16 clocks to each gap."""
    ds=tuple((a,n,lba,lat-16*(n-1)) for a,n,lba,lat in first.layer.descriptors)
    check(min(d[3] for d in ds)>0,"not enough startup delay for the paired control")
    return replace(first,layer=replace(first.layer,descriptors=ds))


def single(root,build,*,create=False,defer=False):
    windows,_=frame.programs(root)
    first=split(windows[0]) if defer else windows[0]
    source=build/("phase_defer.input" if defer else "phase_first.input")
    text=frame.render([first],0)
    if create and not source.exists():
        with source.open("x") as f:
            f.write(text)
    check(first.layer.cursor==first.layer.number==0 and source.read_text()==text,
          "wrong first layer or initial ring origin")
    for mode in (PACKED,FAST,SLOW):
        yield first,mode,source,build/f"{source.stem}_{mode}.log"


def one(case):
    _,mode,source,log=case
    line=shlex.join(["./Vtb_chip","+DIGEST=/dev/null","+LIMIT=60000000",
                     "+LD="+source.name,"+FRAME",f"+RAM_TRACE={mode}"]+
                    (["+DEFER_TO_GAPS"] if source.stem=="phase_defer" else []))
    cmd=(f"ulimit -c 0; set -C; if test ! -f {log.name}; then {line} >{log.name} 2>&1 || exit 1; fi; "
         f"awk '/^LEDGER_OK$/ {{n++}} /^FRAME_OK$/ {{ok++}} "
         f"END {{exit !(n==1 && ok==1)}}' {log.name}")
    r=subprocess.run(["fleet-ssh","-C",str(log.parent),"mac.local",cmd])
    print("first",mode,r.returncode,flush=True)
    return r.returncode==0


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","build","prior"):
        p.add_argument(name,type=Path)
    p.add_argument("--part",choices=("all","first","full","defer"),default="all")
    args=p.parse_args()
    root,build,prior=args.root.resolve(),args.build.resolve(),args.prior.resolve()
    with ThreadPoolExecutor(max_workers=4) as pool:
        if args.part!="full":
            short=list(single(root,build,create=True,defer=args.part=="defer"))
            check(all(list(pool.map(one,short))),"incomplete short capture")
        if args.part in ("all","full"):
            full=list(handoffs(root,build,prior))
            check(len(full)==4 and all(list(pool.map(pack_trace.execute,full))),
                  "incomplete signed capture")


if __name__=="__main__":
    cli()
