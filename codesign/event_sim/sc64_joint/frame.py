"""Run one continuous A12 guest frame with a single ring and SDRAM lifetime."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import subprocess

from .activation_score import check_trace
from .ledger import check, ticks, Layer
from .prep import native_cases
from .window_trace import TAG


@dataclass(frozen=True)
class Window:
    layer: Layer
    native: dict
    origin: int
    gates: dict
    quiet: int


def programs(root, policy=TAG):
    folder = root/"early/folded/slots/prep/carry/activation/isolated"
    plan = json.loads((folder/f"trace-a12-{policy}.json").read_text())
    previous = cursor = 0
    windows = []
    for _,i,layer,native,origin,*_ in native_cases(root, (policy,)):
        check(layer.cursor == cursor and layer.number == len(windows), "noncontiguous layer")
        gates = check_trace(native, layer, origin, plan, policy)
        start, = [a for a,b,units,label in plan["spans"] if label==f"L{i} list publication"]
        gap = start-previous
        check(gap == int(gap) and gap >= 0, "bad inter-layer gap")
        windows.append(Window(layer, native, origin, gates, ticks(int(gap))))
        previous = plan["layers"][i]["expert"]+native["pi"][-1]["joined"]
        cursor += len(layer.descriptors)
    tail = plan["ticks"]-previous
    check(tail == int(tail) and tail >= 0 and len(windows)==12, "incomplete step")
    return windows, ticks(int(tail))


def backing(layers):
    """All permanent data has to coexist at its real address before any TAIL."""
    cold = sorted(set((cart, 512*sectors, lba*512) for layer in layers
                      for cart,sectors,lba,price in layer.descriptors))
    hot = sorted(set((p[0],p[1],p[3]) for layer in layers for p in layer.fragments if p[7]==1))
    for i,(addr,size,source) in enumerate(hot):
        check(all(b+n<=addr or addr+size<=b for b,n,_ in cold), "resident overlaps staging")
        check(all(b+n<=addr or addr+size<=b or source-addr==s-b
                  for b,n,s in hot[:i]), "inconsistent resident data")
    return cold, hot


def render(windows, after, *, initial=None):
    cold, hot = backing([x.layer for x in windows]) if initial is None else initial
    rows = [(len(windows),len(cold),len(hot),after), *cold, *hot]
    result = [" ".join(map(str,r))+"\n" for r in rows]
    for x in windows:
        header,body = x.layer.render().split("\n",1)
        result.extend([header+"\n",f"{x.layer.early} {x.layer.early_period} {x.quiet}\n",body])
    return "".join(result)


def arguments(doc, reduce=False):
    parser = argparse.ArgumentParser(description=doc)
    for name in ("root","stock","window"):
        parser.add_argument(name,type=Path)
    if reduce:
        parser.add_argument("out",type=Path)
    parser.add_argument("--policy",default=TAG,choices=(TAG,"hot611","probe611","probe6only611"))
    args=parser.parse_args()
    stock,window=args.stock.resolve(),args.window.resolve()
    check(stock!=window,"use independent builds")
    return args, (("off",stock,0),("release",stock,11),("ordinary",window,11),
                  ("extended",window,75))


def files(build, policy, mode):
    return build/f"frame_{policy}.input", build/f"frame_{policy}_{mode}.log"


def execute(build, policy, mode):
    source,log = files(build,policy,mode)
    line = shlex.join(["./Vtb_chip","+DIGEST=/dev/null","+LIMIT=300000000",
                       "+LD="+source.name,"+FRAME",f"+RAM_TRACE={mode}"])
    cmd=(f"ulimit -c 0; set -C; if test ! -f {log.name}; then {line} >{log.name} 2>&1 || exit 1; fi; "
         f"awk '/^LEDGER_OK$/ {{n++}} /^FRAME_OK$/ {{done++}} "
         f"END {{exit !(n==12 && done==1)}}' {log.name}")
    result=subprocess.run(["fleet-ssh","-C",str(build),"mac.local",cmd])
    print(build.name, policy, mode, result.returncode, flush=True)
    return result.returncode==0


def cli():
    args, arms = arguments(__doc__)
    text=render(*programs(args.root.resolve(),args.policy))
    for _,build,mode in arms:
        source,_=files(build,args.policy,mode)
        if not source.exists():
            with source.open("x") as dst:
                dst.write(text)
        check(source.read_text()==text,"changed initial frame")
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(execute,build,args.policy,mode) for _,build,mode in arms]
        check(all([j.result() for j in jobs]),"unfinished frame")


if __name__ == "__main__":
    cli()
