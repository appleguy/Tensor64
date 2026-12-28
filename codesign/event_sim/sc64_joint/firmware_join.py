"""One pending ordinary SD read on Image C, with delayed guest observation.

Use the V8 overlap ledger only to select callback lengths, file-relative
sectors and issue windows. No physical addresses or model bytes are needed.
"""
import argparse
import json
from pathlib import Path

from .firmware_pi import BUS, check_bus
from .firmware_read import FIELDS
from .ledger import check
from .replay_score import records
from .run import read_log


WIDTHS = (13,20,25,38,157,158,203,204)
JOIN = ("case lba sectors ticks scenario fault stop reply poll verify "
        "stores words data0").split()
SCENARIOS = ("late","busy","reset_during","nmi_during","reset_after","nmi_after")


def make_vectors(ledger):
    check(ledger["hz"] == 46_875_000,"changed guest clock")
    rows = [r for r in ledger["transitions"] if r["kind"]=="within"]
    ref = ledger["scenarios"]["within"]
    check(len(rows)==ref["calls"] and sum(r["sectors"] for r in rows)==ref["sectors"]
          and all(r["retained"]==512 for r in rows),"incomplete native census")
    check({r["sectors"] for r in rows}==set(WIDTHS),"different within-projection widths")
    first = {w:min((r for r in rows if r["sectors"]==w),key=lambda r:r["issue_slots"])
             for w in WIDTHS}
    def row(r,scenario=0,fault=0):
        # 100 MHz DUT, two instruction slots per 46.875 MHz Count.
        ticks = (r["issue_slots"]*16+14)//15 if scenario!=1 else 0
        return dict(idx=r["idx"],lba=r["sector"],sectors=r["sectors"],ticks=ticks,
                    scenario=scenario,fault=fault)
    samples = [row(first[w]) for w in WIDTHS]
    # Exercise the same request on failure, abandonment and fresh issue.
    selected = first[25]
    samples.append(row(selected,1))
    for scenario in (0,2,3,4,5):
        if scenario:
            samples.append(row(selected,scenario))
        samples.extend([row(selected,scenario,1),row(selected)])
    samples.append(row(max(rows,key=lambda r:r["issue_slots"])))
    return samples


def write_vectors(vectors,out):
    with out.open("x") as f:
        print(len(vectors),file=f)
        for row in vectors:
            print(*(row[k] for k in JOIN[1:6]),file=f)


def verify(v,job,j,bus):
    check(all(v[k]==j[k] for k in JOIN[1:6]),"different stimulus")
    check((job["case"],job["lba"],job["sectors"],job["error"],job["staged"],job["offset"])==
          (j["case"],j["lba"],j["sectors"],j["fault"],1,0),"different media job")
    check(job["response"] < job["rx"] <= job["dat"] <= job["sync"] < job["end"] < j["stop"]
          and 0 < job["store"] <= job["sync"] and 0 < job["ack"] <= job["dma"] <= job["sync"]
          and job["cmds"]==2 and job["stops"]==1 and job["polls"]>0,"bad SD drain")
    check(job["seen"]==job["pi"]==0 and j["stop"]<j["reply"]<=j["poll"]
          and j["poll"]>=v["ticks"] and j["verify"]>0,"early publication")
    check(j["data0"] == (0x02000015 if j["fault"] else 0x02000000),"wrong reply")
    words = j["sectors"]*256
    check(j["stores"]==job["stores"]==job["accepts"]==words and job["rx_bytes"]==2*words,
          "incomplete landing")
    publish = v["scenario"]<2 and not v["fault"]
    check(j["words"]==(words if publish else 0) and publish==(bus is not None),
          "invalid lease")
    if publish:
        pi=sum(bus[k] for k in ("entry","span","exit"))
        check_bus(bus,"f",dict(job,seen=words,pi=pi),28)
    return dict(j,idx=v["idx"],outcome=SCENARIOS[j["scenario"]],
                hold=j["poll"]-j["reply"],payload=bus,media=job)


def score(vectors,text):
    check("%Error" not in text and "FAIL" not in text,"fixture failed")
    n = len(vectors)
    check(records(text,"FW_JOIN_OK",["n"])==[{"n":n}] and
          records(text,"FW_SETTINGS",["rate","gap"])==[dict(rate=3,gap=10)],"bad fixture")
    stats, = records(text,"FW_OK","lat reps commands stops violations".split())
    check((stats["lat"],stats["commands"],stats["stops"],stats["violations"])==
          (10000,2*n,n,0),"wrong settings or storage error")
    jobs = records(text,"FW",FIELDS)
    joins = records(text,"FW_JOIN",JOIN)
    reads = records(text,"FW_BUS",BUS)
    payload = {r["case"]:r for r in reads}
    check(len(payload)==len(reads) and set(payload)<=set(range(n)),"unmatched payload")
    rows=[]
    for i,(v,j,job) in enumerate(zip(vectors,joins,jobs,strict=True)):
        check(i==j["case"],"reordered command")
        rows.append(verify(v,job,j,payload.get(i)))
    timed = rows[:len(WIDTHS)]
    metrics = dict(cases=n,widths=len(timed),crc=sum(r["fault"] for r in rows),
                   reset_or_nmi=sum(r["scenario"]>=2 for r in rows),
                   published=len(reads),withheld=n-len(reads),
                   checked_B=sum(2*r["words"] for r in rows),
                   discarded_B=sum(2*r["stores"] for r in rows if not r["words"]),
                   min_hold_us=min(r["hold"] for r in timed)/100,
                   max_hold_us=max(r["hold"] for r in rows)/100,
                   abandoned_success=sum(r["scenario"]>=2 and not r["fault"] for r in rows),
                   shortest_margin_index=min(timed,key=lambda r:r["hold"])["idx"])
    return dict(metrics=metrics,commands=rows,settings=stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger",type=Path)
    parser.add_argument("build",type=Path)
    parser.add_argument("out",type=Path,nargs="?")
    args=parser.parse_args()
    vectors=make_vectors(json.loads(args.ledger.read_text()))
    if args.out is None:
        write_vectors(vectors,args.build/"join.txt")
    else:
        result=score(vectors,read_log(args.build/"join.log","FW_OK,"))
        with args.out.open("x") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
        print(json.dumps(result["metrics"]))
