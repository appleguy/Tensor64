"""How much foreground issue work can an Image C list reader afford?

Keep tag_setup, isolated card wait, all PI costs, and row checks intact.
Measured descriptor stage and TAIL timings come from a different guest.
No measured elapsed credit is implied by replacing sector_set + sd_issue.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

from ..v8_sd_profile import HZ, ORDERS
from .firmware_rdram import load, lookup
from .firmware_rdram_score import replay
from .ledger import check


ROM="32f7057950e8c29b04be7bc63e1c3eabe771380f877b61190e6803bb493635e3"


def prices(donor):
    check((donor["target"],donor["evidence"],donor["hz"],donor["rom_zhash"])==
          ("v6-head-sd","MEASURED-PHYS",HZ,ROM),"wrong list donor")
    active=[c["sd"] for c in donor["cases"] if c["sd"]["jobs"]]
    check(len(active)==4 and all(r["jobs"]==r["final_head"]==8 and r["polls"]==r["ok"]==1
          and r["head"]==0x80080008 and not r["sd_bad"] and not r["sd_guard"] and
          r["post_hi"]-r["post_lo"]==r["post"] and r["stage_hi"]-r["stage_lo"]==r["stage"]
          and r["head_hi"]-r["head_lo"]<=256 for r in active),"different list evidence")
    stage=max(r["stage"]+r["post"] for r in active)
    group=max(p["group_cost"] for p in donor["details"]["pairs"])
    check(0<stage<group,"invalid active brackets")
    return dict(stage_post=stage,group=group,double_group=2*group)


def tariff(data,fee):
    """Replace a serial foreground interval and rebase the serial comparator."""
    parts,control,clocks,retained=data
    updated={}
    base={}
    summary={}
    for phase,ref in control.items():
        rows=[]
        budget=[0]*len(ORDERS)
        tags=[0]*len(ORDERS)
        for call in parts.get(phase,()):
            costs=[]
            for rep,(issue,*tail) in enumerate(call.costs):
                charges=clocks[call.sectors][rep]["charges"]["fast"]
                tag=charges["tag_setup"]
                command=charges["sector_set"]+charges["sd_issue"]
                check(issue==tag+command,"issue already discounted")
                costs.append((tag+fee,*tail))
                budget[rep]+=command
                tags[rep]+=tag
            rows.append(replace(call,costs=tuple(costs)))
        net=[value-fee*len(rows) for value in budget]
        updated[phase]=rows
        base[phase]=dict(ref,wall_by_order=[v-n for v,n in zip(ref["wall_by_order"],net,strict=True)])
        summary[phase]=dict(n=len(rows),tags=tags,ordinary=budget,net=net)
    return (updated,base,clocks,retained),summary


def fixed(a,b,budgets):
    # issue_sd is exclusive. With no outstanding PI or SD, issue time
    # shifts the remainder of that chain without changing subsequent ages.
    for phase,old in a["phases"].items():
        for rep,(prior,new) in enumerate(zip(old,b["phases"][phase],strict=True)):
            net=budgets[phase]["net"][rep]
            for k in set(prior)|set(new):
                expected=net if k in ("serial_io","io","exposed") else 0
                check(prior.get(k,0)-new.get(k,0)==expected,f"unexpected {phase} {rep} {k} change")


def score(data,list_run,ordinary,donor):
    price=lookup(list_run["shapes"]+list_run["supplement"])
    check(list_run["metrics"]["share"]==1,"requires W8")
    intervals=prices(donor)
    metrics={}
    results={}
    for name,fee in intervals.items():
        sample,budget=tariff(data,fee)
        n=sum(b["n"] for b in budget.values())
        total=mean(sum(b["ordinary"][idx] for b in budget.values()) for idx in range(len(ORDERS)))
        metrics.update(commands=n,ordinary_command_s=total/HZ,ordinary_per_issue=total/n,
                       tag_setup_s=sum(mean(b["tags"]) for b in budget.values())/HZ)
        metrics[name+"_count"]=fee
        metrics[name+"_paid_s"]=fee*n/HZ
        metrics[name+"_setup_saved_s"]=(total-fee*n)/HZ
        result=dict(fee=fee,phases=budget,speeds={})
        for speed in (1,4):
            k=str(speed)
            fitted=list_run["scenarios"][k]["normal"]
            spi=ordinary["scenarios"][k]["normal"]
            trial=replay(sample,speed,"normal",price)
            fixed(fitted,trial,budget)
            old=spi["summary"]["exposed_s"]
            after=fitted["summary"]["exposed_s"]
            new=trial["summary"]["exposed_s"]
            threshold=(total+(old-after)*HZ)/n
            check(abs(old-new-(threshold-fee)*n/HZ)<1e-9,"unpaid foreground time")
            result["speeds"][k]=dict(exposed_s=new,saved_s=old-new,threshold=threshold,
                                      after_contention_s=after,calendar=trial["phases"])
            metrics[f"x{speed}_threshold_count"]=threshold
            for key in ("exposed_s","saved_s"):
                metrics[f"x{speed}_{name}_{key}"]=result["speeds"][k][key]
        results[name]=result
    return dict(metrics=metrics,results=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs=5,type=Path)
    for name in ("lookahead","list_run","ordinary","donor","out"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    data=load(a.inputs,a.lookahead)
    result=score(data,*(json.loads(x.read_text()) for x in (a.list_run,a.ordinary,a.donor)))
    with a.out.open("x") as f:
        json.dump(result,f,separators=(",",":"))
        f.write("\n")
    print(json.dumps(result["metrics"]))
