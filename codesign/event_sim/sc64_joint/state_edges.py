"""Align SD-only recorder states with the final data, collector, commit and HEAD.

The equations apply to the fast list reader, independent CMD18 transfers and
unstalled final blocks. Every complete state sequence is checked on readback.
"""
import argparse
import json
from pathlib import Path

from .ledger import check
from .window_trace_score import PERIOD


def terminal(job):
    # sd_dat STATE_RX writes byte 512 at count 1024 and exits at 1041.
    # sd_clk mode 3 uses two core clocks per rising edge. The final bus
    # ACK monitor runs on the positive edge, the busy monitor on the negative.
    dat = job["rx"] + 2*(1041-1024)
    dma = job["ack"] + 2
    stamp = max(dat,dma)
    final = [(0,stamp)] if dat==dma else [(1 if dat<dma else 2,min(dat,dma)),(0,stamp)]
    return dat,dma,final


def decode_states(words):
    stamp = 0
    for w in words:
        stamp+=w["ticks"]
        if w["kind"]==5:
            yield w["value"],stamp*PERIOD,w["index"]


def explain(bus,words,*,live,start=0):
    states = iter(decode_states(words))
    rows=[]
    for i,layer in enumerate(bus,start):
        end = layer["end"]
        check(not end["joins"] and end["jobs"]==end["stops"],"needs independent CMD18 service")
        pins=iter(layer["pins"]) if live else None
        for x in layer["sd"]:
            dat,dma,fall=terminal(x)
            changes=[(2,None),(3,None),*fall]
            prior=0
            samples=[]
            for value,clock in changes:
                level,recorded,idx=next(states)
                check(value==level,"missing or unexpected recorded level")
                if live:
                    p=next(pins)
                    check((p["before"],p["value"])==(prior,value) and
                          (clock is None or p["tick"]==clock),"different SD input edge")
                    clock=p["tick"]
                prior=value
                samples.append((recorded,idx,clock))
            off=max(dat,dma)
            visible=x["visible"]
            check(x["commit"]<=x["head"]<=visible,"early release")
            record=dict(layer=i,ordinal=x["n"],
                        slot=x["slot"],sectors=x["sectors"],rx=x["rx"],ack=x["ack"],
                        dat=dat,dma=dma,quiet=off,commit=x["commit"],head=x["head"],
                        seen=visible,commit_lag=x["commit"]-off,head_lag=x["head"]-off,
                        returned_lag=visible-off,separation=abs(dat-dma),
                        dma_first=int(dma<dat),dat_first=int(dat<dma),tie=int(dma==dat),
                        after_idle=int(x["commit"]>off),after_dma=int(x["commit"]>dma),
                        head_after_idle=int(x["head"]>off),
                        index=samples[-1][1],states=len(samples),
                        equal_ticks=sum(r==s for (r,_,_),(s,_,_) in zip(samples,samples[1:])),
                        close_pair=int(dat!=dma and samples[-1][0]==samples[-2][0]))
            if live:
                record.update(
                    start=samples[0][2],dma_start=samples[1][2],
                    active=off-samples[0][2],recorded=samples[-1][0]-samples[0][0],
                    duration_error=(samples[-1][0]-samples[0][0])-(off-samples[0][2]))
            rows.append(record)
        if live:
            check(next(pins,None) is None,"extra SD input")
    check(next(states,None) is None,"extra recorded SD level")
    return rows


def summarize(rows):
    totals={k:sum(x[k] for x in rows) for k in (
        "dma_first","dat_first","tie","after_idle","after_dma","head_after_idle","states",
        "equal_ticks","close_pair")}
    totals.update(jobs=len(rows))
    for k in ("commit_lag","head_lag","returned_lag","duration_error","separation"):
        if k in rows[0]:
            values=[x[k] for x in rows]
            totals.update({k+"_min":min(values),k+"_max":max(values)})
    return totals


def score(independent,full,attention):
    def read(directory):
        return json.loads((directory/"events.json").read_text())
    raw=read(independent)
    rows=[]
    for i in range(12):
        section=raw[str(i)]
        rows.extend(explain([section["bus"]],section["trace"],live=False,start=i))
    release=read(full)
    groups=dict(independent=rows,
                continuous=explain(release["bus"],release["arms"]["release"]["words"],live=True))
    for key,entry in read(attention).items():
        groups[key]=explain(entry["bus"],entry["words"],live=True)
    for name,values in groups.items():
        check(all((r["layer"],r["ordinal"],r["slot"])==(t["layer"],t["ordinal"],t["slot"])
                  for r,t in zip(values,rows,strict=True)),"ring differs across frames")
    combined=[x for k,g in groups.items() if k!="independent" for x in g]
    return groups,dict(metrics=summarize(combined),groups={k:summarize(g) for k,g in groups.items()},
                       combined=[dict(x,frame=k) for k,g in groups.items() for x in g if x["tie"]])


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("independent","full","attention","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    raw,summary=score(args.independent,args.full,args.attention)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,entry in (("events",raw),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(entry,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
