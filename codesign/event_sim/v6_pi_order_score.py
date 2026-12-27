"""Compare identical routed layers differing in which PI fragment starts first.

Receipts must have passed the independent guest decoder. Relative demand and
combined endpoints include different work. Positive savings favor long first.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .v6_prefix_score import BREAKDOWN, measured
from .v6_schedule import MS, IDLE_COUNT

ORDER = ("c33_0", "l33_1", "c43_2", "l43_3", "c23_4", "l23_5",
         "l23_6", "c23_7", "l43_8", "c43_9", "l33_10", "c33_11")
PAIRS = {"A3B3": ((0,1),(11,10)), "A4B3": ((2,3),(9,8)), "A2B3": ((4,5),(7,6))}


def identity(c):
    """Byte ownership and arithmetic must be identical modulo time and order."""
    return dict(buffers=c["buffers"]["addresses"], jobs=[(x["first"],x["jobs"]) for x in c["publications"]],
                pi=sorted((x["index"],x["part"],x["offset"],x["ram"],x["bytes"]) for x in c["transfers"]),
                early=[(x["band"],x["cart"],x["dram"],x["bytes"]) for x in c["handoff"]["transfers"]],
                outputs=[(x["band"],x["input"],x["ram"],x["bytes"],x["winner"]) for x in c["consumer_spans"]])


def detail(c, *, depths=None):
    r = measured(c)
    pages = list(depths) if depths is not None else [int(c["case"][1]),int(c["case"][2]),0,0]
    if (c["early_jobs"] != 8 or c["landed_pages"] != pages or
            c["handoff"]["timing"]["end_head"] != 48-sum(pages) or
            c["handoff"]["timing"]["router_head"] != 8 or len(c["publications"]) != 7 or
            len(c["transfers"]) != 148 or len(c["handoff"]["transfers"]) != 43 or
            len(c["consumer_spans"]) != 112 or sum(r[k] for k in BREAKDOWN) != r["wall"] or
            c["combined_count"] != c["early_count"] + r["wall"]):
        raise ValueError("changed route, head or time accounting")
    nested = [p for p in c["transfers"] if "nested_band" in p]
    high = [p["index"] for p in nested if p["part"] == 1]
    idle = sum(p["reason"] == "idle" for p in c["poll_spans"])
    stalls = Counter()
    for p in c["transfers"]:
        exposed = p["end"]-p.get("launch_lo",p["start"])
        if "nested_band" in p:
            inside = c["consumer_spans"][p["nested_band"]]
            exposed -= inside["count"]
        if exposed < 0:
            raise ValueError("negative exposure")
        stalls[p["index"]//28] += exposed
    if sum(stalls.values()) != r["pi_exposed"]:
        raise ValueError("exposed PI is inconsistent with joined spans")
    return dict(case=c["case"], times=dict(r,combined=c["combined_count"],early=c["early_count"],
                                         idle=idle, other=r["outside"]-idle*IDLE_COUNT),
                high=high, carried=[x["index"] for x in nested],
                exposed_by_rank=[stalls[i] for i in range(4)],
                bands=[p["band"] for p in c["publications"]],post_ends=[p["end"] for p in c["publications"]])


def score(comparison, forecast):
    cases = comparison["cases"]
    if comparison["mode"] != "image_c" or not comparison["timing_usable"] or tuple(
            x["case"] for x in cases) != ORDER:
        raise ValueError("expected verified 12-arm paired order capture")
    rows = [detail(c) for c in cases]
    ids = [identity(c) for c in cases]
    metrics = dict(cases=len(rows),transfers=len(rows)*148,high=sum(len(r["high"]) for r in rows))
    pairs = {}
    for key, order in PAIRS.items():
        if any(ids[i] != ids[order[0][0]] for pair in order for i in pair):
            raise ValueError("pair changed bytes, geometry, descriptors or winners")
        repeats = []
        for a,b in order:
            x,y = rows[a],rows[b]
            if x["high"] or not y["high"]:
                raise ValueError("missing high-first treatment")
            delta = {k:v-y["times"][k] for k,v in x["times"].items()}
            repeats.append(dict(control=x["case"],long=y["case"],delta=delta,
                                rank_pi=[u-v for u,v in zip(x["exposed_by_rank"],y["exposed_by_rank"])],
                                gained=sorted(set(y["carried"])-set(x["carried"])),
                                lost=sorted(set(x["carried"])-set(y["carried"]))))
        savings = {k:mean(d["delta"][k] for d in repeats) for k in repeats[0]["delta"]}
        stats = pairs[key] = dict(repeats=repeats,mean=savings,
                mean_ms={k:savings[k]*MS for k in ("combined","early","wall",*BREAKDOWN)})
        for name in ("combined","wall","pi_exposed","outside"):
            metrics[key+"_"+name+"_ms"] = stats["mean_ms"][name]
    forecasts = {}
    for label in ("frozen","host"):
        prices = forecast[label]["cases"]
        if tuple(x["case"] for x in prices) != ORDER:
            raise ValueError("unexpected prediction order")
        predicted = {}
        for key,order in PAIRS.items():
            estimate = [prices[a]["wall"]-prices[b]["wall"] for a,b in order]
            if estimate != forecast[label]["pairs"][key]["matched"]:
                raise ValueError("pairing error in prior")
            predicted[key] = dict(demand=estimate, mean_ms=mean(estimate)*MS,
                                  wrong_sign=mean(estimate)*pairs[key]["mean"]["wall"]<0)
        residual = [r["times"]["wall"]-p["wall"] for r,p in zip(rows,prices)]
        metrics[label+"_absolute_mae"] = mean(map(abs,residual))
        metrics[label+"_paired_mae"] = mean(abs(residual[a]-residual[b])
                                             for order in PAIRS.values() for a,b in order)
        metrics[label+"_wrong_sign"] = sum(x["wrong_sign"] for x in predicted.values())
        forecasts[label] = dict(pairs=predicted,residual=residual)
    return dict(metrics=metrics,pairs=pairs,rows=rows,predictions=forecasts,
                unit="Count unless labeled ms. Control minus long. Positive favors the longer fragment first.")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("lookahead", type=Path)
    p.add_argument("--metrics",type=Path)
    args = p.parse_args()
    actual = args.lookahead/"bench/measured/comparison.json"
    result = score(json.loads(actual.read_bytes()),json.loads((args.lookahead/"order.json").read_bytes()))
    if args.metrics:
        args.metrics.write_text(json.dumps(result["metrics"],indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.9
