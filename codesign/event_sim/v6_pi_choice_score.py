"""Score mirrored rank-selective PI order, including the actual decision.

A full comparison.json is produced by the independent sd-choice decoder.
Use matched repetitions, since the same issue cost can be hidden in one
release window and exposed in another. Do not add a per-PI speedup to wall.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean, median

from .v6_pi_order_score import MS, identity, detail

ORDER = ("b33_0","r33_1","t33_2","b43_3","r43_4","t43_5",
         "t43_6","r43_7","b43_8","t33_9","r33_10","b33_11")
PAIRS = {"33": ((0,1,2),(11,10,9)), "43": ((3,4,5),(8,7,6))}
RANKS = {"b": 0, "r": 8, "t": 14}


def matched(a, b, cases, rows, prices):
    x, y = rows[a], rows[b]
    changes = {k: v-y["times"][k] for k, v in x["times"].items()}
    if changes["combined"] != changes["early"]+changes["wall"]:
        raise ValueError("handoff time incorrectly charged")
    # The decision lies inside the switch interval. It is already paid.
    paired = [(i,c["count"]-d["count"]) for i,(c,d) in enumerate(zip(
        cases[a]["consumer_spans"],cases[b]["consumer_spans"],strict=True))]
    added = sorted(set(y["high"])-set(x["high"]))
    prior = prices[a]["combined"]-prices[b]["combined"]
    return dict(control=x["case"], test=y["case"], delta=changes, forecast=prior,
                error=changes["combined"]-prior, gained=sorted(set(y["carried"])-set(x["carried"])),
                lost=sorted(set(x["carried"])-set(y["carried"])), added_high=added,
                preceding_consumer=[(band,-paired[band-1][1]) for band in added],
                rank_pi=[v-w for v,w in zip(x["exposed_by_rank"],y["exposed_by_rank"],strict=True)])


def score(comparison, forecast, clocks):
    cases, prices = comparison["cases"], forecast["cases"]
    if (comparison["mode"] != "image_c" or not comparison["timing_usable"]
            or any(tuple(x["case"] for x in c) != ORDER for c in (cases,prices))):
        raise ValueError("expected mirrored physical run and pre-run forecast")
    rows = [detail(c) for c in cases]
    for c,row,price in zip(cases,rows,prices,strict=True):
        name = row["case"]
        selected = c["handoff"]["choice"]
        t = c["handoff"]["timing"]
        rank = RANKS[name[0]]
        if (selected["code"] != price["code"] or selected["ranks"] != rank or rank != price["mask"]
                or not t["switch_lo"] <= selected["lo"] < selected["hi"] <= t["switch_hi"]
                or any(not ((1 << (i//28)) & rank) for i in row["high"])):
            raise ValueError("wrong selection or transfer order")
        row.update(code=price["code"],ranks=rank,forecast=price["combined"],
                   unexpected_high=sorted(set(row["high"])^set(price["high"])))
        row["times"].update(decision=selected["hi"]-selected["lo"],switch=c["switch_count"])
    metrics = dict(cases=len(rows), transfers=len(rows)*148,high=sum(len(r["high"]) for r in rows))
    for mode in RANKS:
        group = [r["times"]["decision"] for r in rows if r["case"][0]==mode]
        metrics[mode+"_decision_count"] = mean(group)
    pairs = {}
    errors = {k:[] for k in ("forecast","host_combined","frozen_combined")}
    for layout,order in PAIRS.items():
        if any(identity(cases[i]) != identity(cases[order[0][0]]) for triplet in order for i in triplet):
            raise ValueError("depth, destinations, payload geometry or arithmetic changed")
        out = pairs[layout] = {}
        for first,second,key in ((0,1,"r"),(0,2,"t"),(1,2,"t_vs_r")):
            reps = [matched(triple[first],triple[second],cases,rows,prices) for triple in order]
            fields = reps[0]["delta"]
            avg = {k:mean(rep["delta"][k] for rep in reps) for k in fields}
            starts = [v for r in reps for _,v in r["preceding_consumer"]]
            result = out[key] = dict(repeats=reps,mean=avg,mean_ms={k:v*MS for k,v in avg.items()},
                forecast_ms=mean(r["forecast"] for r in reps)*MS,
                added_consumer_median=median(starts) if starts else None)
            for k in ("combined","wall","pi_exposed","consume","early","outside","decision"):
                metrics[layout+"_"+key+"_"+k+"_ms"] = result["mean_ms"][k]
            if first:
                continue
            variants = clocks["pairs"][layout][key]
            if variants["forecast"] != [r["forecast"] for r in reps]:
                raise ValueError("forecast pair differs from pre-run order")
            for k in errors:
                errors[k].extend(r["delta"]["combined"]-val for r,val in zip(reps,variants[k],strict=True))
    for name, samples in errors.items():
        metrics[name+"_mae_ms"] = mean(map(abs,samples))*MS
    return dict(metrics=metrics,pairs=pairs,rows=rows,errors=errors,
                scope="Positive deltas favor the second arm. Count unless marked ms. "
                      "Choice is inside switch, inside early, inside combined. "
                      "Matched deadlines and synthetic expert payloads, no token throughput claim.")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("lookahead",type=Path)
    p.add_argument("--metrics",type=Path)
    a = p.parse_args()
    def read(path):
        return json.loads((a.lookahead/path).read_bytes())
    result = score(read("rank-choice/measured/comparison.json"),read("diagnosis/forecast.json"),
                   read("diagnosis/masks.json"))
    if a.metrics:
        a.metrics.write_text(json.dumps(result["metrics"],indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.9
