"""Test silent SD trace loss around a busy fall, a stalled marker and timer wrap."""
import argparse
import json
from pathlib import Path
import subprocess

from .capacity import modify
from .ledger import check
from .pack_trace_score import decode
from .replay_score import records

CASES=(("stock",11),("state-pack-decode-short",203),("state-pack-loss-decode-short",203))


def score(text,mode):
    check(text.splitlines().count("PULSE_OK")==1,"incomplete trace fixture")
    signals=iter(records(text,"DATA","id index value".split()))
    stimuli=records(text,"CASE","id kind lead stall width last status words".split())
    summary={}
    for expected,x in enumerate(stimuli,1):
        check(x["id"]==expected,"missing case")
        raw=[]
        for i in range(x["words"]):
            word=next(signals)
            check(word["id"]==expected and word["index"]==i,"bad write order")
            raw.append(word["value"])
        st=x["status"]
        trace,full=decode(mode,st&~0x4000,raw)
        actual=[w["value"] for w in trace if w["kind"]==5]
        marks=[w["value"] for w in trace if w["kind"]==4]
        kind=x["kind"]
        if kind<2:
            bucket=("marker" if kind else "quiet")+str(x["stall"])
            check(marks==([0xc074] if kind else []) and
                  actual in ([2,3,0],[2,3,x["last"],0]),"wrong SD path or marker")
            missed=(len(actual)==3)
        elif kind==2:
            bucket="wrap"
            check(actual==[2,0] and not marks,"changed paused level")
            missed=trace[-1]["at"]*32<x["stall"]-32
        else:
            bucket="stalled_mark"
            check(actual==[2,0] and marks==[0x1b11],"unexpected blocked pair")
            missed=True
        x.update(raw=raw,missing=int(missed),flagged=int(bool(st&0x4000)))
        row=summary.setdefault(bucket,dict(tests=0,missing=0,silent=0,flagged=0,false_alarm=0,
                                           longest_missing=0))
        row["tests"]+=1
        row["missing"]+=int(missed)
        row["silent"]+=int(missed and not x["flagged"])
        row["flagged"]+=x["flagged"]
        row["false_alarm"]+=int(not missed and x["flagged"])
        if missed:
            row["longest_missing"]=max(x["width"],row["longest_missing"])
        check(not full,"unexpected full")
    check(next(signals,None) is None and len(stimuli)==514,"wrong case count")
    return stimuli,summary


def run(fpga,build):
    path=fpga/"rtl-e/n64/n64_profiler.sv"
    tb=Path(__file__).with_name("trace_pulse_tb.sv").read_text()
    raw,summary,metrics={},{},{}
    for label,mode in CASES:
        src=modify(path.name,path.read_text(),label)
        command=("export TMPDIR=$PWD; iverilog -g2012 -s tb_pulse -o trace_pulse /dev/stdin "
                 f"&& vvp trace_pulse +MODE={mode}")
        text=subprocess.check_output(["fleet-ssh","-C",str(build),"mac.local",command],
                                     input=src+"\n"+tb,text=True)
        raw[label],summary[label]=score(text,mode)
        metrics.update({f"{label.replace('-','_')}_{name}_{k}":value
                        for name,item in summary[label].items() for k,value in item.items()})
    for a,b in zip(raw[CASES[1][0]],raw[CASES[2][0]],strict=True):
        check(a["raw"]==b["raw"] and a["status"]==(b["status"]&~0x4000) and
              b["flagged"]==b["missing"],"loss warning missed or altered a transition")
    return dict(metrics=metrics,results=summary,cases=raw)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fpga",type=Path)
    p.add_argument("build",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.fpga.resolve(),args.build.resolve()),separators=(",",":")))
