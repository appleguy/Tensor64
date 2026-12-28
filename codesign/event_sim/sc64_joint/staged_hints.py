"""Measure the price of early vs demand continuation on the longer staged fill.

Retain the stock unhinted control for every input. Hinted builds are
separate from the 636/666/722 decision. Model source sectors as contiguous
per the file-offset trace, without implying anything about actual media.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .ledger import check, run_layer
from .ledger_score import load, ERRORS
from .staged import BASE, NEW, bind_cases
from .staged_score import boundary
from .staging_carry import measure

MODES = ("paid","half","free")
ARMS = (("off","off"),*((scope,mode) for mode in MODES for scope in ("all","demand")))


def job(build,layer,scope,mode,fn):
    demand_only = scope == "demand"
    name = "demand_only_slots" if demand_only else "slots_full"
    return fn(build,name,layer,mode,demand_only=demand_only)


def observation(data,layer):
    result = measure(data,layer)
    result.update(early_polls=data["idle"][0]["iterations"],
                  early_stopped=layer.early-result["early_links"],
                  early_visible=data["sd"][layer.early-1]["visible"])
    seams = boundary(data,layer,NEW if layer.number else BASE)
    result.update(min_slack=min((x["slack"] for x in seams),default=0),
                  short_jobs=len(seams),
                  short_joins=sum(data["sd"][x["cold"]]["carried"] for x in seams))
    return result


def score(build,tasks,stock):
    raw,layers,metrics,totals = {},{},{},{}
    for i,layer in enumerate(tasks):
        key = f"stage611_{i:02}" if i else "aligned-fused_00"
        ref=stock[key]
        row=layers[key]={}
        for scope,mode in ARMS:
            tag=scope+"_"+mode
            data=raw[f"{tag}_{i:02}"]=job(build,layer,scope,mode,load)
            if scope=="off":
                check(data==ref,"unhinted build differs from stock")
            if scope=="demand":
                check(data["sd"][:layer.early] == ref["sd"][:layer.early] and
                      data["idle"][0] == ref["idle"][0] and
                      data["posts"][:2] == ref["posts"][:2],"changed early service")
                check([x for x in data["pi"] if x["rank"]==4] ==
                      [x for x in ref["pi"] if x["rank"]==4],"changed projection")
            row[tag] = observation(data,layer)
            check(all(row[tag][k]==row["off_off"][k] for k in ("pi_bytes","sd_bytes",
                  "demand_requests","posts","wrap","adjacent")), "changed work")
            if scope=="demand":
                check(row[tag]["demand_links"]==row["all_"+mode]["demand_links"] and
                      not row[tag]["early_links"],"mismatched demand links")
    for scope,mode in ARMS:
        tag=scope+"_"+mode
        group=[r[tag] for r in layers.values()]
        total=totals[tag]={k:sum(x[k] for x in group) for k in group[0]}
        for k in ("margin","floor","min_slack"):
            total[k]=min(x[k] for x in group if k!="min_slack" or x["short_jobs"])
        total.pop("early_visible")
        total["gain"]=totals["off_off"]["joined"]-total["joined"]
        if scope=="demand":
            all_on=totals["all_"+mode]
            for k in ("joined","early_seen","early_head","demand_total","early_polls","stops"):
                total["early_saving_"+k]=total[k]-all_on[k]
            total["early_changed_layers"]=sum(r[tag]["early_polls"]!=r["all_"+mode]["early_polls"]
                                              for r in layers.values())
        metrics.update({tag+"_"+k:v for k,v in total.items()})
    for k in ERRORS+["words","visits","jobs","wrap","requests","posts","joins","cmds","stops"]:
        metrics[k]=sum(d["end"][k] for d in raw.values())
    metrics.update(cases=len(raw),stock_matches=len(tasks))
    return dict(observed=raw),dict(metrics=metrics,totals=totals,layers=layers)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","build","stock","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    build=args.build.resolve()
    cases=bind_cases(args.root.resolve(),(BASE,NEW))
    tasks=[cases[NEW if i else BASE,i][0] for i in range(12)]
    if args.run:
        work=[(build,layer,scope,mode,run_layer) for scope,mode in ARMS for layer in tasks]
        with ThreadPoolExecutor(max_workers=2) as pool:
            ok=list(pool.map(lambda a: job(*a),work))
        check(all(ok),"failed conditional hint case")
        return
    raw,summary=score(build,tasks,json.loads(args.stock.read_text())["observed"])
    args.out.mkdir(parents=True,exist_ok=True)
    for name,value in (("events",raw),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
