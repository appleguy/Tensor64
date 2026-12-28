"""Native compact T1 ACKs with the alternate continuation flag on and off."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from ..t1_natural import FORMATS, paired_inputs
from ..t1_packed import Lease, replay
from .chains import launch, read_chain
from .ledger import check
from .paced import schedule
from .replay_score import describe
from .t1_card import inputs, price_wave, profiles
from .t1_stream import plan

MODES = (("ordered",None),("both",None),("both",100),("both",50),("both",0))


def extract(tapes,parent):
    paired_inputs(tapes)
    samples = {}
    for arm,kind in FORMATS.items():
        demand,forecast = tapes[arm]
        check(forecast["native_zhash"]==parent["source_zhash"][arm+"_k-routes.json"],
              "wrong input tape")
        pair = [dict(cases=[next(c for c in t["cases"] if c["case"]=="b01")])
                for t in (demand,forecast)]
        for mib in (48,56):
            key = f"{mib}_{arm}"
            pending = []

            def wave(leases,blocks,cost,pools,free):
                if leases[0].key[0]==3:
                    pending.append(leases)

            def position(case,stop,label,counts):
                if label=="later:6":
                    leases, = pending
                    check(len(leases)==4,"rank count")
                    samples[key] = [l._asdict() for l in leases]
                pending.clear()

            replay(*pair,mib,kind=kind,observe=position,observe_wave=wave)
            check(key in samples,"missing natural wave")
    return samples


def studies(samples,profile):
    for label,rows in samples.items():
        leases = [Lease(**r) for r in rows]
        for variant,retained in MODES:
            suffix = variant if retained is None else "follow"+str(retained)
            p = plan(leases,variant,"tn_"+label+"_"+suffix,separate_sources=True)
            chain = (0,0) if retained is None else (4,retained)
            price = price_wave(leases,profile,variant,retained,0)
            clocks = [profile.card_clocks(w.sectors) for w in p.writes]
            yield label, suffix, p, clocks, chain, price


def run_native(build,study):
    label,_,p,clocks,chain,_ = study
    return launch(build,(label,p,schedule(p,0,clocks),chain))


def reduce(build,studies):
    results,metrics,events = {},{},{}
    for label,suffix,p,clocks,chain,expected in studies:
        detail,info = read_chain(p,(build/(p.name+".log")).read_text(),chain,service=clocks)
        check(info["joins"]==expected["joins"],"crossed an expert source gap")
        sd = detail["sd"]
        row = describe(detail)
        row.update(info,final_ack=sd[-1]["ack"],final_store=sd[-1]["commit"],
                   model_end_s=expected["elapsed_s"],model_sd_s=expected["media_s"])
        cases = results.setdefault(label,{})
        if cases:
            ref = cases["ordered"]
            check(all(row[k]==ref[k] for k in ("words","sd_bytes","requests","jobs")),
                  "unequal traffic")
        cases[suffix] = row
        row["vs_ordered_ticks"] = cases["ordered"]["pi_done"]-row["pi_done"]
        if "both" in cases:
            row["vs_both_ticks"] = cases["both"]["pi_done"]-row["pi_done"]
            row["vs_both_model_s"] = cases["both"]["model_end_s"]-row["model_end_s"]
        for k in ("cmds","joins","jobs","pi_done","final_head","final_visible",
                  "final_ack","final_store","words","wrong","sd_bad","min_fill","vs_ordered_ticks"):
            metrics[label+"_"+suffix+"_"+k] = row[k]
        events[p.name] = dict(detail,chain=info)
        print(label,suffix,row["pi_done"],row["joins"],row.get("vs_both_ticks"))
    return dict(cases=results,metrics=metrics),events


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent","price","timed","build","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--run",action="store_true")
    args = parser.parse_args()
    path = args.out/"leases.json"
    profile, = (p for p in profiles(inputs(args.price,args.timed)) if p.name=="ranked")
    if args.run:
        tapes = {a:[json.loads(sys.stdin.readline()) for _ in range(2)] for a in FORMATS}
        samples = extract(tapes,json.loads(args.parent.read_text()))
        if path.exists():
            check(json.loads(path.read_text())==json.loads(json.dumps(samples)),"different wave")
        else:
            path.write_text(json.dumps(samples,indent=2)+"\n")
        jobs = list(studies(samples,profile))
        with ThreadPoolExecutor(max_workers=2) as pool:
            ok = list(pool.map(lambda s:run_native(args.build,s),jobs))
        check(all(ok),"incomplete continuation experiment")
    else:
        result,events = reduce(args.build,studies(json.loads(path.read_text()),profile))
        for key,value in (("summary",result),("events",events)):
            with (args.out/(key+".json")).open("x") as out:
                json.dump(value,out,separators=(",",":"))
                out.write("\n")
