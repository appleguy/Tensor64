"""Check short and long SD phase headers, collision warnings and list restart."""
import argparse
import json
from pathlib import Path
import subprocess

from .capacity import modify
from .ledger import check
from .pack_trace_score import decode
from .replay_score import records


def run(fpga,build):
    src=fpga/"rtl-e/n64/n64_profiler.sv"
    rtl=modify(src.name,src.read_text(),"state-phase-decode-short")
    bench=Path(__file__).with_name("trace_phase_tb.sv").read_text()
    cmd="export TMPDIR=$PWD; iverilog -g2012 -s tb_phase -o phase_levels /dev/stdin && vvp phase_levels"
    text=subprocess.check_output(["fleet-ssh","-C",str(build),"mac.local",cmd],
                                 input=rtl+"\n"+bench,text=True)
    check(text.splitlines().count("PHASE_OK")==1,"incomplete event cases")
    expected=[
        (233,0,[(5,2),(5,3),(7,0),(5,2),(5,0),(7,1),(5,2),(5,3),(7,0),(5,1),(5,0),(7,1)]),
        (203,0,[(5,3),(5,0)]),
        (235,1,[(5,3),(4,0xdf07),(5,0)]),
        (235,1,[(4,0xd811)]),
        (235,0,[(5,3),(7,0),(5,0)])]
    cases=[]
    for (mode,bad,signature),section in zip(expected,text.split("BEGIN,")[1:],strict=True):
        (end,)=records(section,"END_CAPTURE",("count","status"))
        data=records(section,"HALF",("index","value"))
        check(int(section.splitlines()[0])==mode and end["count"]==len(data)
              and all(x["index"]==i for i,x in enumerate(data)) and end["status"]>>14==2+bad,
              "wrong control, halfword count, order or lost bit")
        raw=[x["value"] for x in data]
        decoded,full=decode(mode,end["status"]&~0x4000,raw)
        check(not full and [(x["kind"],x["value"]) for x in decoded]==signature,
              "invented cursor or missing event")
        if mode==233:
            check([x["width"] for x in decoded if x["kind"]==7]==[2,2,1,1],
                  "changed header length")
        cases.append(dict(mode=mode,raw=raw,decoded=decoded,**end))
    return dict(cases=cases,metrics=dict(fixture_cases=len(cases),collisions=2,reported=2,
                                       false_retirements=0,short_phase=2,long_phase=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fpga",type=Path)
    p.add_argument("build",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.fpga.resolve(),args.build.resolve()),separators=(",",":")))
