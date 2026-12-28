"""Exercise all diagnostic SD levels, backpressure, saturation and reset in isolation."""
import argparse
import json
from pathlib import Path
import subprocess

from .capacity import modify
from .ledger import check
from .replay_score import records


def exercise(fpga,build,*,loss=False):
    src=fpga/"rtl-e/n64/n64_profiler.sv"
    option="state-pack-loss-decode-short" if loss else "state-pack-decode-short"
    rtl=modify(src.name,src.read_text(),option)
    stimulus=Path(__file__).with_name("trace_pack_tb.sv").read_text()
    command=("export TMPDIR=$PWD; iverilog -g2012 -s tb_pack -o packed_levels /dev/stdin "
             "&& vvp packed_levels")+(" +LOSS" if loss else "")
    log=subprocess.check_output(["fleet-ssh","-C",str(build),"mac.local",command],
                                input=rtl+"\n"+stimulus,text=True)
    rows=records(log,"LEVEL",("state","words"))
    total=0
    for i,r in zip(range(1,17),rows,strict=True):
        total+=1 if i%16<4 else 2
        check(r["state"]==i%16 and r["words"]==total,"invalid SD packed state")
    check(log.splitlines().count("PACK_LEVELS_OK")==1,"incomplete test")
    metrics=dict(levels=len(rows),single=4,exceptional=12,level_halfwords=total,
                 off_cleared=1,reset_cleared=1,rearmed=1,no_partial=1)
    if loss:
        events=records(log,"LOSS_CLEAR",("reset","status"))
        check(events==[dict(reset=0,status=0x4808),dict(reset=1,status=0x4800)],
              "missing recovery after lost transitions")
        metrics.update(loss_off=events[0]["status"],loss_reset=events[1]["status"],
                       loss_disarmed=len(events))
    return dict(metrics=metrics,states=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fpga",type=Path)
    p.add_argument("build",type=Path)
    p.add_argument("--loss",action="store_true")
    args=p.parse_args()
    print(json.dumps(exercise(args.fpga.resolve(),args.build.resolve(),loss=args.loss),indent=2))
