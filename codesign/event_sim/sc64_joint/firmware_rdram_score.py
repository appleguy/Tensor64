"""Separate SD occupancy changes from CPU, PI and wall changes on .355."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
from statistics import mean

from ..v8_native_buffers import chains
from ..v8_native_rdram import Policy
from ..v8_sd_profile import HZ, ORDERS
from .firmware_pair import write_manifest
from .firmware_pair_score import parse
from .firmware_rdram import Occupancy, collect, load, lookup
from .ledger import check
from .run import read_log


FIELDS=("sd_commands","pi_commands","work","wire","sd_service","extra_sd","issue_delay",
        "sd_exposed","pi_exposed","io","pi_math_overlap","sector_copy_count","pairs",
        "in_flight","delayed","reordered","sd_checks","pi_checks","exposed")
LEDGER=("speed order policy phase pi_index sd_index pi_sectors sd_sectors age "
        "pi_start_after_sd sd_remaining_at_pi issue_later extra_sd pi_wire").split()


def replay(data,speed,when,price,writer=None,blocked=False):
    parts,control,clocks,retained=data
    policy=Policy(cpu_speed=speed,sd_blocked=blocked)
    result={}
    total=[Counter() for _ in ORDERS]
    for phase,base in control.items():
        rows=[]
        for rep in range(len(ORDERS)):
            row=Counter()
            for g in chains(parts.get(phase,()),"chain"):
                log=[]
                c=Occupancy(g,clocks,retained,2,rep,policy,price=price,when=when,log=log)
                item=c.run()
                if price is not None:
                    check(len(log)==item["pairs"] and sum(t[-2] for t in log)==item["extra_sd"],
                          "missing transfer occupancy")
                    if writer is not None:
                        for fields in log:
                            writer.writerow([speed,rep,when,phase,*fields])
                for peak in ("cart_peak","rdram_peak"):
                    row[peak]=max(row[peak],item.pop(peak))
                row.update(item)
                row["payload_B"]+=sum(c.sectors*512 for c in g)
            row["exposed"]=base["wall_by_order"][rep]-row["saved"]
            rows.append(row)
            total[rep].update(row)
        result[phase]=rows
    summary={k:mean(t[k] for t in total) for k in (*FIELDS,"payload_B")}
    for k in ("work","wire","sd_service","extra_sd","issue_delay","sd_exposed",
              "pi_exposed","io","pi_math_overlap","sector_copy_count","exposed"):
        summary[k+"_s"]=summary[k]/HZ
    summary["sd_occupied_s"]=summary["sd_service_s"]+summary["extra_sd_s"]
    summary["poll_s"]=(summary["sd_checks"]+summary["pi_checks"])*policy.check/HZ
    return dict(phases=result,summary=summary)


def agreement(row,expected):
    for phase,both in expected["phases"].items():
        for rec,ref in zip(row["phases"][phase],both["orders"],strict=True):
            check(all(rec[k]==v for k,v in ref.items()),"different .355 calendar")
    check(abs(row["summary"]["exposed_s"]-expected["exposed_s"])<1e-9,"different .355 total")


def changes(old,new):
    # Positive deltas save time. A change can cost time even if it saves
    # command occupancy. Serial timings, work and payload stay fixed.
    for k in ("work","wire","sd_service","sd_commands","pi_commands","sector_copy_count","payload_B"):
        check(old[k]==new[k],"changed work or wire")
    fields=("sd_occupied_s","sd_exposed_s","pi_exposed_s","poll_s","exposed_s")
    delta={k:old[k]-new[k] for k in fields}
    check(abs(delta["exposed_s"]-sum(delta[k] for k in fields[1:4]))<1e-9,
          "unpriced exposure")
    return delta


def score(data,reference,pairs,supplement,writer=None):
    prices=lookup([*pairs["shapes"],*supplement])
    results,metrics={},{}
    for speed in (1,4):
        key="chain_2_row32"+("_4x_cpu" if speed!=1 else "")
        scenarios={}
        for blocked in (False,True):
            name="blocked" if blocked else "open"
            base=replay(data,speed,"normal",None,blocked=blocked)
            agreement(base,reference["results"][key+("_blocked" if blocked else "")])
            scenarios[name]=base
        for when in ("normal","long","all"):
            row=replay(data,speed,when,prices,writer)
            row["gain"]=changes(scenarios.get("normal",scenarios["open"])["summary"],row["summary"])
            scenarios[when]=row
        results[speed]=scenarios
        for name,row in scenarios.items():
            for field in ("exposed_s","wire_s","work_s","sd_service_s","sd_exposed_s","pi_exposed_s",
                          "poll_s","payload_B","reordered","issue_delay_s","extra_sd_s","in_flight"):
                if name in ("open","blocked") and field!="exposed_s":
                    continue
                metrics[f"x{speed}_{name}_{field}"]=row["summary"][field]
            for k,v in row.get("gain",{}).items():
                metrics[f"x{speed}_{name}_gain_{k}"]=v
    metrics["additional_sd_commands"]=5*len(supplement)
    metrics["additional_checked_B"]=2*sum(rec["previous"]["words"]+rec["following"]["words"]
        for v in supplement for rec in v["modes"].values() if "previous" in rec)
    return dict(metrics=metrics,scenarios=results,supplement=supplement)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",nargs=5,type=Path)
    for k in ("lookahead","pairs","reference","log","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--extra-log",action="append",type=Path,default=[])
    p.add_argument("--extend",type=Path,help="prepare previously unrepresented ages for pin replay")
    args=p.parse_args()
    data=load(args.inputs,args.lookahead)
    paired=json.loads(args.pairs.read_text())
    reference=json.loads(args.reference.read_text())
    samples=collect(data,lookup(paired["shapes"]))
    extra=parse(samples,read_log(args.log,"FW_OK,"),paired["metrics"]["lat"])
    for prior in args.extra_log:
        new=collect(data,lookup(paired["shapes"]+extra))
        extra.extend(parse(new,read_log(prior,"FW_OK,"),paired["metrics"]["lat"]))
    if args.extend:
        new=collect(data,lookup(paired["shapes"]+extra))
        if new:
            args.extend.mkdir(exist_ok=True)
            write_manifest(new,args.extend)
        print("additional pairs",len(new))
        raise SystemExit()
    buf=io.StringIO(newline="")
    writer=csv.writer(buf)
    writer.writerow(LEDGER)
    result=score(data,reference,paired,extra,writer)
    with (args.out/"transfers.csv").open("x",newline="") as f:
        f.write(buf.getvalue())
    with (args.out/"score.json").open("x") as f:
        json.dump(result,f,separators=(",",":"))
        f.write("\n")
    for speed,policies in result["scenarios"].items():
        for name in ("normal","long","all"):
            s=policies[name]["summary"]
            print(speed,name,*(round(s[k],7) for k in
                  ("exposed_s","extra_sd_s","issue_delay_s","reordered","in_flight")))
