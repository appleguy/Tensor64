"""Ask whether early CMD18 handoffs affect the subsequent four-rank consumer.

Disable the hint in every early descriptor. Keep all file sectors, writes,
prices, polls, joins, owner transitions and demand hints unchanged.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .ledger import check, run_layer, stem
from .ledger_score import ERRORS, load
from .prefetch import select
from .staging_carry import measure, MODES


def job(layer, tag, build, mode):
    return build, "demand_only_"+tag, layer, mode


def compare(layer, control, all_on, demand_only):
    n = layer.early
    # Fresh command timing must be the same on the early side.
    check(control["sd"][:n] == demand_only["sd"][:n] and
          control["posts"][:2] == demand_only["posts"][:2] and
          control["reads"][0] == demand_only["reads"][0] and
          [p for p in control["pi"] if p["rank"]==4] ==
          [p for p in demand_only["pi"] if p["rank"]==4], "early control mismatch")
    # Compare retirement and PI activity separately from the initial list.
    both = measure(all_on, layer)
    now = measure(demand_only, layer)
    check(not now["early_links"] and now["demand_links"] == both["demand_links"] and
          now["stops"] == both["stops"]+both["early_links"], "wrong command scope")
    result = {k: now[k] for k in ("stops","joined","demand_links","polls","active_pi",
                                  "early_seen","early_head","margin","floor")}
    for k in ("joined","final_head","demand_start","early_head","early_seen",
              "polls","active_pi","demand_wait","demand_catchup","stops"):
        result["delta_"+k] = now[k]-both[k]
    result["gain_vs_off"] = control["end"]["joined"] - demand_only["end"]["joined"]
    for key in ("sd","posts","reads","pi","idle"):
        a,b = all_on[key], demand_only[key]
        if key=="sd":
            a,b = a[n:],b[n:]
        result[key+"_different"] = sum(x!=y for x,y in zip(a,b))+abs(len(a)-len(b))
    return result


def score(build, tasks, off, carry):
    raw, rows, metrics = {}, {}, {}
    for tag,layer in tasks:
        row = rows[tag] = {}
        bank = f"prefetch_{tag}_mixed"
        control = off[stem(bank,layer,"off")]
        for mode in MODES[1:]:
            base = carry[stem(bank,layer,mode)]
            args = job(layer,tag,build,mode)
            name = stem(args[1],layer,mode)
            data = raw[name] = load(*args,demand_only=True)
            row[mode] = compare(layer,control,base,data)
    totals = {}
    for mode in MODES[1:]:
        group = [r[mode] for r in rows.values()]
        tally = totals[mode] = {}
        for k in group[0]:
            reduce = min if k in ("floor","margin") else sum
            tally[k] = reduce(x[k] for x in group)
        tally["max_abs_delta_joined"] = max(abs(x["delta_joined"]) for x in group)
        metrics.update({mode+"_"+k:v for k,v in tally.items()})
    metrics.update(cases=len(raw), layers=len(rows))
    for k in ERRORS+["words","visits","jobs","requests","wrap","joins"]:
        metrics[k] = sum(d["end"][k] for d in raw.values())
    return dict(observed=raw),dict(metrics=metrics,totals=totals,layers=rows)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","build","off","carry","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--run",action="store_true")
    args = parser.parse_args()
    studies = select(args.root.resolve(),range(12),aligned=True)
    tasks = [(tag,entry) for tag,(entry,_) in studies.items()
             if tag=="fixed_00" or tag.startswith("aligned-fused_")]
    check(len(tasks)==12 and all(layer.early == 8 for tag,layer in tasks),"unexpected reader")
    build = args.build.resolve()
    if args.run:
        work = [job(layer,tag,build,mode) for tag,layer in tasks for mode in MODES[1:]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            ok = list(pool.map(lambda a: run_layer(*a,demand_only=True),work))
        check(all(ok),"one or more controls failed")
        return
    off, carry = (json.loads(p.read_text())["observed"] for p in (args.off,args.carry))
    raw, result = score(build,tasks,off,carry)
    args.out.mkdir(parents=True,exist_ok=True)
    for filename,data in (("events",raw),("summary",result)):
        with (args.out/(filename+".json")).open("x") as f:
            json.dump(data,f,separators=(",",":"))
            f.write("\n")


if __name__ == "__main__":
    cli()
