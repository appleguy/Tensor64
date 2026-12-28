"""Measure interference for two ordinary Image C pages, then price .349.

Keep the observed SD waits in both donor orders. Only add the difference
between overlapping and isolated chip simulations for the same next read.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

from ..v8_native_buffers import simulate
from ..v8_sd_profile import HZ, ORDERS
from .firmware_pair import (PAIR, POLL, ages, lead, load_inputs, shape, startup,
                            vectors, waited_samples)
from .firmware_pi import BUS, check_bus
from .firmware_read import FIELDS
from .ledger import check
from .replay_score import records
from .run import read_log


def verify_transfer(job,pair,index,slot,lba,n,prev,prev_n,delay):
    check([pair[k] for k in PAIR[:7]]==[index,slot,lba,n,prev,prev_n,delay],
          "wrong pair or timing")
    check([job[k] for k in FIELDS[:6]]==[index,0,lba,n,1,0],"different SD request")
    check(job["response"]<job["rx"]<=job["dat"]<=job["sync"]<job["end"]<pair["done"]
          and 0<job["store"]<=job["sync"] and 0<job["ack"]<=job["dma"]<=job["sync"]
          and job["cmds"]==2 and job["stops"]==1 and job["polls"]>0,"missing SD drain")
    check(job["stores"]==job["accepts"]==n*256 and job["rx_bytes"]==n*512
          and job["pi"]==job["seen"]==pair["errors"]==0 and pair["peak"]==job["peak"],
          "incomplete or failed job")
    check(0<=pair["pause"]<=pair["pi_ticks"] and pair["pause"]<=job["stalls"] and
          0<=pair["blocked"]<=pair["pi_ticks"],"invalid PI interval")
    if delay<0:
        check(pair["pi_ticks"]==0 and (not prev_n or pair["started"]>pair["done"]),
              "isolated job overlaps PI")
    else:
        check(abs(pair["started"]-max(798,delay))<=1,"PI lead changed")


def check_read(bus,index,piece,sectors):
    check((bus["case"],bus["offset"])==(index,piece),"wrong PI owner")
    job = dict(case=index,offset=piece,seen=sectors*256,
               pi=sum(bus[k] for k in ("entry","span","exit")))
    check_bus(bus,"f",job,28)


def parse(samples,text,lat):
    check("FAIL" not in text and "%Error" not in text,"pin failure")
    n=len(samples)
    check(records(text,"FW_PAIR_OK",["n"])==[dict(n=n)] and
          records(text,"FW_SETTINGS",["rate","gap"])==[dict(rate=3,gap=10)],"bad controls")
    setup,=records(text,"FW_OK","lat reps commands stops violations".split())
    check((setup["lat"],setup["commands"],setup["stops"],setup["violations"])==
          (lat,n*10,n*5,0),"missing read, stop or storage timing")
    jobs,pairs,buses=(records(text,k,fields) for k,fields in
                       (("FW",FIELDS),("FW_PAIR",PAIR),("FW_BUS",BUS)))
    check(len(jobs)==len(pairs)==5*n and len(buses)==8*n,"incomplete transcript")
    outputs=[]
    for i,v in enumerate(samples):
        old,m,lba,k,p0,p1=v["args"]
        modes={}
        for arm,delay in enumerate((-1,-1,0,p0,p1)):
            j=5*i+arm
            pair=pairs[j]
            slot=i%2 if arm==0 else 1-i%2
            expected=(lba,k,old,m) if arm else (old,m,0,0)
            verify_transfer(jobs[j],pair,j,slot,*expected,delay)
            rec=dict(pair=pair,media=jobs[j])
            if arm:
                ptr=8*i+2*(arm-1)
                read,verify=buses[ptr:ptr+2]
                check_read(read,j,0,m)
                check_read(verify,j,1,k)
                check(read["span"]+read["exit"]==pair["ended"]-pair["started"],"wrong release")
                rec.update(previous=read,following=verify,
                           delta=pair["done"]-pairs[5*i+1]["done"])
            modes[("prime","serial","immediate","order0","order1")[arm]]=rec
        outputs.append(dict(v,modes=modes))
    return outputs


def extra(lookup,a,b,age,clocks,rep,reserve):
    # A prefetched command may already be done at payload start. Never
    # delay such a read. Require a matched pin case for all others.
    if age+lead(clocks,a.sectors,rep)>=b.costs[rep][1]-reserve:
        return 0,"done"
    k=(*shape(a,b),age,rep)
    check(k in lookup,f"missing age case {k}")
    return max(0,round(lookup[k]*HZ/1e8)), "active" if age else "fresh"


def adjusted(group,lookup,clocks,rep,options):
    # A depth-two run can have at most one other pending command at a
    # drain. Reprice against that issue's age and re-evaluate checkpoints
    # until the same prefix produces the same successor costs.
    current=group
    for iteration in range(1,len(group)+2):
        elapsed=ages(current,rep,options)
        changes=Counter()
        trial=[group[0]]
        for a,b,age in zip(group,group[1:],elapsed):
            penalty,kind=extra(lookup,a,b,age,clocks,rep,options.get("reserve",0))
            changes[kind]+=1
            changes["penalty"]+=penalty
            costs=list(b.costs)
            submit,sd,drain,wire=costs[rep]
            costs[rep]=submit,sd+penalty,drain,wire
            trial.append(replace(b,costs=tuple(costs)))
        if current==trial:
            changes["iterations"]=iteration
            return simulate(trial,rep,2,**options),changes
        current=trial
    raise ValueError("age replay failed to settle")


def compare(groups,clocks,reference,samples):
    lookup={}
    for row in samples:
        old,m,lba,n,_,_=row["args"]
        for rep in range(2):
            lookup[m,n,row.get("age",0),rep]=row["modes"][f"order{rep}"]["delta"]
    policies={}
    serial=reference["metrics"]["serialized_s"]
    for ctrl,blocked,options in (("chain_2","chain_blocked",{}),
                                  ("chain_poll2","chain_poll2_blocked",POLL)):
        orders=[]
        for rep in range(len(ORDERS)):
            total=Counter()
            for g in groups:
                base=simulate(g,rep,2,**options)
                full=simulate(g,rep,2,wire_blocked=True,**options)
                calibrated,delta=adjusted(g,lookup,clocks,rep,options)
                check(calibrated["serial"]==base["serial"]+delta["penalty"],"lost service")
                # The common serial reference excludes all simulated contention.
                # Subtract elapsed from this reference, never from a longer one.
                total.update(delta)
                total.update(dict(open=base["saved"],blocked=full["saved"],
                                  fitted=base["serial"]-calibrated["elapsed"],
                                  extra_elapsed=calibrated["elapsed"]-base["elapsed"],
                                  polls=calibrated["polls"],busy=calibrated["busy"]))
            orders.append(total)
        result={k+"_s":serial-mean(t[k] for t in orders)/HZ for k in ("open","blocked","fitted")}
        for model,k in ((ctrl,"open"),(blocked,"blocked")):
            check(abs(result[k+"_s"]-reference["scenarios"][model]["exposed_s"])<1e-9,
                  "changed two-page controls")
        for k in ("extra_elapsed","penalty"):
            result[k+"_s"]=mean(t[k] for t in orders)/HZ
        for k in ("polls","busy","done","fresh","active"):
            result[k]=mean(t[k] for t in orders)
        result["orders"]=orders
        policies[ctrl]=result
    return policies


def score(rows,policies,lat):
    fresh=[r for r in rows if not r.get("age")]
    pairs=[r["modes"][mode] for r in fresh for mode in ("order0","order1")]
    overlapping=[r for r in pairs if r["pair"]["pi_ticks"]]
    readbacks=[r["modes"][mode] for r in rows
               for mode in ("serial","immediate","order0","order1")]
    m=dict(shapes=len(fresh),calls=sum(r["count"] for r in rows),vectors=len(rows),
           commands=5*len(rows),lat=lat,overlap=len(overlapping),pauses=sum(
               r["pair"]["pause"]>0 for r in overlapping),
           peak=max(r["pair"]["peak"] for r in overlapping),
           max_acks=max(r["pair"]["acks"] for r in overlapping),
           max_stores=max(r["pair"]["stores"] for r in overlapping),
           max_pause_us=max(r["pair"]["pause"] for r in overlapping)/100,
           max_delta_us=max(r["delta"] for r in pairs)/100,
           min_low=min(min(t["low"] for t in (r["previous"],r["following"])) for r in readbacks),
           pi_transfers=len(readbacks)*2,
           checked_B=2*sum(r["previous"]["words"]+r["following"]["words"] for r in readbacks))
    for name,policy in policies.items():
        for k,v in policy.items():
            if k!="orders":
                m[name+"_"+k]=v
    return dict(metrics=m,policies=policies,shapes=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs=5,type=Path)
    for key in ("prior","build","reference","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--log",default="pair.log")
    parser.add_argument("--lat",type=int)
    args=parser.parse_args()
    groups,clocks=load_inputs(args.inputs)
    reference=json.loads(args.reference.read_text())
    samples=vectors(groups,clocks)+waited_samples(groups,clocks)
    lat=args.lat or startup(clocks,json.loads(args.prior.read_text()))
    data=parse(samples,read_log(args.build/args.log,"FW_OK,"),lat)
    result=score(data,compare(groups,clocks,reference,data),lat)
    with args.output.open("x") as f:
        json.dump(result,f,separators=(",",":"))
        f.write("\n")
    print(json.dumps(result["metrics"]))
