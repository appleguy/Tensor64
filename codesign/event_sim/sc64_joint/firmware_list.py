"""Replay existing Image C list grants at the ordinary paired b18 offsets.

Keep the measured isolated service, command setup, PI and CPU profiles.
Only change the incremental SD time lost while the previous page drains.
The chip sees an absolute time from TAIL acceptance, not the worker clock.
"""
import argparse
import csv
import io
import json
from pathlib import Path

from ..v8_native_buffers import STEPS, chains
from .firmware_pair import vectors, waited_samples, write_manifest
from .firmware_pair_score import check_read, compare
from .firmware_pi import BUS
from .firmware_rdram import collect, load, lookup
from .firmware_rdram_score import LEDGER, changes, score
from .ledger import check
from .replay_score import records
from .run import read_log


FIELDS = ("case slot lba sectors old_lba old_sectors delay done started ended pi_ticks "
          "acks stores rx pause peak visits under debt fill first_rx first_write "
          "last_write setup poll returned head").split()
MODES = ("prime","serial","immediate","order0","order1")


def verify(row, share, expected):
    case,_,_,sectors,_,old,delay=expected
    check([row[k] for k in FIELDS[:7]]==expected, "wrong list command")
    check(row["head"]==(case+1)%64 and 0<row["first_rx"]<=row["first_write"]
          <=row["last_write"]<=row["done"]<=row["poll"]<row["returned"]
          and row["setup"]>0, "wrong list retirement")
    words=sectors*256
    check(row["stores"]==row["acks"]==words and row["rx"]==2*words
          and row["visits"]*(8 if share else 1)==words
          and 0<=row["under"]<=words and 0<=row["fill"]<=(16 if share else 0),
          "lost words or wrong grant width")
    if delay<0:
        check(row["pi_ticks"]==row["under"]==0 and
              (row["started"]>row["returned"] if old else row["started"]==row["ended"]==-1),
              "serial overlap")
    else:
        check(abs(row["started"]-max(798,delay))<=1 and
              row["poll"]>=row["ended"]>row["started"],"early PI or status read")


def parse(samples,text,lat,share):
    n=len(samples)
    check(n>0 and share in (0,1) and "FAIL" not in text and "%Error" not in text
          and "MODEL fifo overflow" not in text,"list pin failure")
    check(records(text,"FW_PAIR_OK",["n"])==[dict(n=n)] and
          records(text,"FW_SETTINGS",["rate","gap"])==[dict(rate=3,gap=10)] and
          records(text,"FW_LIST_OFF",["share","head"])==[dict(share=share,head=5*n%64)],
          "wrong list mode, reset or timing")
    check(records(text,"FW_OK","lat reps commands stops violations".split())==
          [dict(lat=lat,reps=4,commands=n*10,stops=n*5,violations=0)],"card mismatch")
    jobs=records(text,"FW_LIST",FIELDS)
    buses=records(text,"FW_BUS",BUS)
    check(len(jobs)==5*n and len(buses)==8*n,"incomplete list run")
    out=[]
    for i,sample in enumerate(samples):
        old,m,lba,k,p0,p1=sample["args"]
        modes={}
        for arm,(name,delay) in enumerate(zip(MODES,(-1,-1,0,p0,p1),strict=True)):
            j=5*i+arm
            job=jobs[j]
            expected=[j,1-i%2,lba,k,old,m,delay] if arm else [j,i%2,old,m,0,0,-1]
            verify(job,share,expected)
            rec=dict(pair=job)
            if arm:
                start=8*i+2*(arm-1)
                prev,following=buses[start:start+2]
                check_read(prev,j,0,m)
                check_read(following,j,1,k)
                check(prev["span"]+prev["exit"]==job["ended"]-job["started"],
                      "incorrect PI release")
                rec.update(previous=prev,following=following,delta=job["done"]-jobs[5*i+1]["done"])
            modes[name]=rec
        out.append(dict(sample,modes=modes))
    return out


def pin_metrics(rows):
    jobs=[m["pair"] for row in rows for m in row["modes"].values()]
    drains=[m for row in rows for m in row["modes"].values() if "previous" in m]
    overlap=[m for m in drains if m["pair"]["pi_ticks"]]
    checks=[m[k] for m in drains for k in ("previous","following")]
    return dict(commands=len(jobs),paired_probes=len(rows),pi_transfers=len(checks),
                checked_B=sum(x["words"]*2 for x in checks),overlap=len(overlap),
                under_words=sum(x["under"] for x in jobs),visits=sum(x["visits"] for x in jobs),
                stores=sum(x["stores"] for x in jobs),pauses=sum(x["pause"]>0 for x in jobs),
                max_pause_us=max(x["pause"] for x in jobs)/100,max_debt_B=max(x["debt"] for x in jobs),
                min_delta_ticks=min(x["delta"] for x in drains),
                max_delta_ticks=max(x["delta"] for x in drains),
                min_fast_fill=min(x["low"] for x in checks),
                max_rx_level=max(x["peak"] for x in jobs),
                max_collector=max(x["fill"] for x in jobs),
                max_submit_ticks=max(x["setup"] for x in jobs),
                max_read_ticks=max(x["returned"]-x["poll"] for x in jobs))


def result(data,stream,dual,ordinary,fresh,extra,share,lat,writer):
    groups=[g for phase in STEPS for g in chains(data[0][phase],"chain")]
    single=compare(groups,data[2],stream,fresh)
    out=score(data,dual,dict(shapes=fresh),extra,writer)
    out.update(shapes=fresh,single=single)
    metrics=out["metrics"]
    metrics.update(pin_metrics(fresh+extra),share=share,lat=lat)
    for name,item in single.items():
        metrics[name+"_extra_s"]=item["penalty_s"]
        metrics[name+"_exposed_s"]=item["fitted_s"]
    for speed,policies in out["scenarios"].items():
        for name in ("normal","long","all"):
            old=ordinary["scenarios"][str(speed)][name]["summary"]
            new=policies[name]["summary"]
            saved=changes(old,new)
            policies[name]["from_spi"]=saved
            for k,v in saved.items():
                metrics[f"x{speed}_{name}_from_spi_{k}"]=v
            summary=policies[name]["summary"]
            # A visit is a non-preempted write run of one or eight words.
            # No cycle or energy estimate is attached to the count alone.
            metrics[f"x{speed}_{name}_write_visits"]=summary["payload_B"]//(16 if share else 2)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",nargs=5,type=Path)
    for k in ("lookahead","stream","dual","pairs","ordinary","fresh","aged","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--share",type=int,required=True,choices=(0,1))
    p.add_argument("--extra-log",type=Path,action="append",default=[])
    p.add_argument("--extend",type=Path)
    a=p.parse_args()
    data=load(a.inputs,a.lookahead)
    pairs=json.loads(a.pairs.read_text())
    prior=json.loads(a.ordinary.read_text())
    lat=pairs["metrics"]["lat"]
    groups=[g for phase in STEPS for g in chains(data[0][phase],"chain")]
    samples=vectors(groups,data[2])+waited_samples(groups,data[2])
    check([s["args"] for s in samples]==[s["args"] for s in pairs["shapes"]],"different pair set")
    fresh=parse(samples,read_log(a.fresh,"FW_OK,"),lat,a.share)
    band=collect(data,lookup(pairs["shapes"]))
    check([s["args"] for s in band]==[s["args"] for s in prior["supplement"][:len(band)]],
          "different ordinary offsets")
    extra=parse(band,read_log(a.aged,"FW_OK,"),lat,a.share)
    for path in a.extra_log:
        probes=collect(data,lookup(fresh+extra))
        extra.extend(parse(probes,read_log(path,"FW_OK,"),lat,a.share))
    if a.extend:
        probes=collect(data,lookup(fresh+extra))
        if probes:
            a.extend.mkdir(exist_ok=True)
            write_manifest(probes,a.extend)
        print("new offsets",len(probes))
        return
    buf=io.StringIO(newline="")
    writer=csv.writer(buf)
    writer.writerow(LEDGER)
    output=result(data,json.loads(a.stream.read_text()),json.loads(a.dual.read_text()),
                  prior,fresh,extra,a.share,lat,writer)
    with (a.out/"transfers.csv").open("x",newline="") as f:
        f.write(buf.getvalue())
    with (a.out/"score.json").open("x") as f:
        json.dump(output,f,separators=(",",":"))
        f.write("\n")
    for speed,policies in output["scenarios"].items():
        item=policies["normal"]
        print(speed,item["summary"]["exposed_s"],item["from_spi"])


if __name__=="__main__":
    main()
