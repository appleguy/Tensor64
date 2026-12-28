"""Compare list ownership and service under a fixed TBI reader event trace.

The reported bus window contains the pin accesses, a measured guest PI
lead for a concurrent transfer and a wait to the next legal HEAD read.
It omits all other CPU work and the opaque native fallbacks.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from ..v8_sd_profile import observations
from .firmware_pair import lead, ticks
from .firmware_pair_score import check_read
from .firmware_pi import BUS
from .firmware_reader import load
from .ledger import check
from .replay_score import records
from .run import read_log


BASE="seq run req lba width addr"
SD=(BASE+" head prep start first_rx last_write ready poll returned "
    "acks stores visits under stops peak debt").split()
PI=(BASE+" words pending lead start end").split()
TIME=("window","submit","wire","arm_restore","lead_idle","command_busy",
      "command_wait","sd_under_pi","poll","stops","entry","matched","all_leads")


def identify(row,seq,item):
    _,run,req,lba,n,addr,_=item
    check([row[k] for k in BASE.split()]==[seq,run,req,lba,n,addr],"changed reader order")


def check_sd(row,seq,item,ordinal,share,last):
    identify(row,seq,item)
    check(row["head"]==ordinal%64 and row["prep"]>0 and
          row["start"]<row["first_rx"]<=row["last_write"]<=row["ready"]<=row["poll"]
          <row["returned"] and row["poll"]>=last,"premature HEAD read")
    check(row["stores"]==row["acks"]==row["width"]*256
          and row["stores"]==row["visits"]*(8 if share else 1)
          and 0<=row["under"]<=row["stores"],"different collector grant or traffic")


def check_pi(row,bus,seq,item,active,last):
    identify(row,seq,item)
    check_read(bus,row["req"],row["run"],row["width"])
    check(row["words"]==bus["words"] and row["pending"]==(active["req"] if active else -1)
          and abs(row["lead"]-item[-1])<=1 and
          row["start"]-bus["entry"]>=last and
          row["end"]-row["start"]==bus["span"]+bus["exit"],"wrong FAST phase or pending SD")
    if active:
        check(row["start"]==active["start"]+row["lead"] and active["poll"]>=row["end"],
              "read cart status during PI")
    else:
        check(row["lead"]==0,"unowned delay")


def parse(plan,runs,text,share,clocks,order):
    check(not any(t in text for t in ("FAIL","%Error","MODEL fifo overflow","MODEL sd:")),
          "pin failure")
    sd,pi,buses=(records(text,tag,fields) for tag,fields in
                 (("FR_SD",SD),("FR_PI",PI),("FW_BUS",BUS)))
    ok,=records(text,"FR_OK","share ops commands pi pairs end".split())
    check((ok["share"],ok["ops"],ok["commands"],ok["pi"],ok["pairs"])==
          (share,len(plan),len(sd),len(pi),sum(bool(r[-1]) for r in plan))
          and len(sd)*2+len(pi)==len(plan) and len(pi)==len(buses),"incomplete reader run")
    check(records(text,"FW_SETTINGS",["rate","gap"])==[dict(rate=3,gap=10)] and
          records(text,"FW_OK","lat reps cmds stops violations".split())==
          [dict(lat=25462,reps=4,cmds=2*len(sd),stops=len(sd),violations=0)],"changed card")
    stats={}
    current=None
    last=0
    n_sd=n_pi=0
    for run,(name,info) in enumerate(runs.items()):
        s=Counter()
        start=info["first_seq"]
        for seq in range(start,start+info["ops"]):
            item=plan[seq]
            op,idx,req,lba,n,addr,delay=item
            check(idx==run,"phase mismatch")
            if op==0:
                check(current is None,"already live")
                current=sd[n_sd]
                n_sd+=1
                check((current["run"],current["req"],current["addr"])==(idx,req,addr) and
                      current["start"]-current["prep"]>=last,"overlapping issue")
                if seq==start:
                    first=current["start"]-current["prep"]
                s.update(submit=current["prep"],sd_B=n*512,commands=1)
                last=current["start"]
            elif op==1:
                check(current is not None,"HEAD with no owner")
                check_sd(current,seq,item,n_sd,share,last)
                ready=current["ready"]
                s.update(command_busy=ready-current["start"],command_wait=max(0,ready-last),
                         poll=current["returned"]-current["poll"],visits=current["visits"],
                         stores=current["stores"],under=current["under"],stops=current["stops"])
                last=current["returned"]
                current=None
            else:
                row,bus=pi[n_pi],buses[n_pi]
                n_pi+=1
                check_pi(row,bus,seq,item,current,last)
                if seq==start:
                    first=row["start"]-bus["entry"]
                if current:
                    s["pairs"]+=1
                    span=max(0,min(current["ready"]-row["start"],bus["span"]))
                    s["sd_under_pi"]+=span
                    s["in_flight"]+=int(span>0)
                    s["lead_idle"]+=row["start"]-bus["entry"]-last
                row.update(bus=bus)
                s.update(pi_B=n*512,pi_commands=1,wire=bus["span"],arm_restore=bus["entry"]+bus["exit"],
                         entry=bus["entry"],all_leads=ticks(lead(clocks,n,order)))
                last=row["end"]
        check(current is None,"live command at pass boundary")
        s["window"]=last-first
        check(s["window"]==sum(s[k] for k in ("submit","wire","arm_restore","lead_idle",
                                              "command_wait","poll")),"unpriced pin interval")
        # In the pin run an unpaired PI starts immediately. Charge it the
        # same cache+FAST+issue lead as a paired PI for a matched comparison.
        s["matched"]=s["window"]-s["lead_idle"]-s["entry"]+s["all_leads"]
        check(s["pi_commands"]+info["opaque"]==info["callbacks"],"unrepresented PI")
        stats[name]=dict(s)
    check(n_sd==len(sd) and n_pi==len(pi) and last<ok["end"],"incomplete retirements")
    totals=sum((Counter(s) for s in stats.values()),Counter())
    summary={k:totals[k] for k in (*TIME,"commands","sd_B","pi_B","pi_commands","visits",
                                    "stores","under","pairs","in_flight")}
    summary.update({k+"_ms":totals[k]/100000 for k in TIME})
    summary.update(low=min(b["low"] for b in buses),peak=max(r["peak"] for r in sd),
                   debt=max(r["debt"] for r in sd),paused=sum(r["stops"]>0 for r in sd),
                   moved=sum(len(phase["moved"]) for phase in runs.values()))
    return dict(summary=summary,phases=stats,inputs=runs,sd=sd,pi=pi)


def difference(old,new):
    for k in ("commands","pi_commands","sd_B","pi_B","stores","all_leads"):
        check(old[k]==new[k],"changed reader traffic")
    return {k:old[k]-new[k] for k in ("visits","window_ms","matched_ms","command_busy_ms",
                                      "command_wait_ms","wire_ms","stops_ms","lead_idle_ms")}


def score(trace,physical,build,order):
    cases,metrics={},{}
    clocks=observations(json.loads(physical.read_text()))
    for name in ("recorded","ahead"):
        plan,runs=load(trace,physical,name=="ahead",order)
        for share in (0,1):
            path=build/f"{name}{order}-{share}.log"
            key=f"{name}_{share}"
            item=parse(plan,runs,read_log(path,"FR_OK,"),share,clocks,order)
            cases[key]=item
            for k,v in item["summary"].items():
                if k not in TIME:
                    metrics[f"{key}_{k}"]=v
    comparisons={}
    for key,a,b in (("recorded_share","recorded_0","recorded_1"),
                    ("ahead_share","ahead_0","ahead_1"),
                    ("plain_earlier","recorded_0","ahead_0"),
                    ("shared_earlier","recorded_1","ahead_1"),
                    ("joint","recorded_0","ahead_1")):
        comparisons[key]=diff=difference(cases[a]["summary"],cases[b]["summary"])
        for k,v in diff.items():
            metrics[f"{key}_{k}"]=v
    moved=cases["ahead_1"]["summary"]["moved"]
    for name in ("plain","shared"):
        if moved:
            metrics[name+"_margin_us_per_move"]=comparisons[name+"_earlier"]["matched_ms"]*1000/moved
    return dict(metrics=metrics,cases=cases,comparisons=comparisons,order=order)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("trace","physical","build","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--order",type=int,choices=(0,1),default=0)
    a=p.parse_args()
    result=score(a.trace,a.physical,a.build,a.order)
    with a.out.open("x") as f:
        json.dump(result,f,separators=(",",":"))
        f.write("\n")
    print(json.dumps(result["comparisons"]))
