"""Capture the signed readout and first A12 step through one halfword stream."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import subprocess

from .ledger import check
from .signed_handoff import DONORS,bind,files,program,schedules


MODES=(0,11,203)


def cases(root,build,prior):
    """Re-use the exact signed-fill inputs. Only recorder controls differ."""
    for d,m,s,tr,layers in schedules(root,modes=("all",)):
        windows=bind(s,tr,layers,d)
        head,frame,_=files(prior,d,m)
        check(head.read_text()==s.render() and frame.read_text()==program(s,windows),
              "different handoff input")
        for mode in MODES:
            yield d,mode,s,tr,windows,head,frame,build/f"pack_{d}_{mode}.log"


def command(head, frame, mode):
    # Even CAPTURE=0 performs the frame-arm transaction and shifts refresh.
    args = ["./Vtb_chip", "+DIGEST=/dev/null", "+LIMIT=300000000",
            "+STRIPS=" + str(head), "+HANDOFF=" + str(frame)]
    if mode is not None:
        args.append(f"+CAPTURE={mode}")
    return shlex.join(args)


def execute(case):
    d,mode,_,_,_,head,frame,log=case
    line=command(head, frame, mode)
    cmd=(f"ulimit -c 0; set -C; if test ! -f {log.name}; then {line} >{log.name} 2>&1 || exit 1; fi; "
         f"awk '/^LEDGER_OK$/ {{n++}} /^HANDOFF_OK$/ {{ok++}} "
         f"END {{exit !(n==12 && ok==1)}}' {log.name}")
    r=subprocess.run(["fleet-ssh","-C",str(log.parent),"mac.local",cmd])
    print(d,mode,r.returncode,flush=True)
    return r.returncode==0


def parse(doc,score=False):
    p=argparse.ArgumentParser(description=doc)
    for key in ("root","build","prior"):
        p.add_argument(key,type=Path)
    if score:
        p.add_argument("out",type=Path)
    args=p.parse_args()
    return (args.root.resolve(),args.build.resolve(),args.prior.resolve()),getattr(args,"out",None)


def cli():
    paths,_=parse(__doc__)
    items=list(cases(*paths))
    check(len(items)==len(DONORS)*len(MODES),"missing profile")
    with ThreadPoolExecutor(max_workers=3) as pool:
        passed=list(pool.map(execute,items))
    check(all(passed),"incomplete handoff capture")


if __name__=="__main__":
    cli()
