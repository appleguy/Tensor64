"""Score the matched PI rank tables on verified sd-table output.

A saved Count is old minus revised. Keep the two mirror contrasts separate.
The transfer to replay is a sensitivity only. It substitutes demand gains for
three depth codes without claiming that all ring phases behave identically.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .v6_event_cost import observations
from .v6_event_trial import FEATURES, partition
from .v6_pi_order_score import MS, detail, identity
from .v6_range_score import posts

ORDER = ("a3222_0", "b3222_1", "a3320_2", "b3320_3", "a2222_4", "b2222_5",
         "b2222_6", "a2222_7", "b3320_8", "a3320_9", "b3222_10", "a3222_11")
PAIRS = ((0,1),(2,3),(4,5),(7,6),(9,8),(11,10))
CODES = {"3222":437,"3320":460,"2222":312}


def summarize(c):
    name = c["case"]
    layout = name[1:5]
    pages = list(map(int, layout))
    row = detail(c, depths=pages)
    hand = c["handoff"]
    choice = hand["choice"]
    rank_mask = 8 if name[0]=="a" else 14
    if (choice["ranks"],choice["code"],choice["mask"]) != (rank_mask,CODES[layout],255):
        raise ValueError("incorrect table index, rank mask or temporary slot mask")
    used = Counter()
    for p in hand["routes"]:
        used[p["slot"]] += p["bytes"]
        if p["slot"] == 8 and (p["band"]//28 != 1 or p["logical"]>=131072 or
                               p["cart"] != 0x02e60000+p["logical"]):
            raise ValueError("permanent B0 cannot alias temporary D0")
    if used != {s:131072 for s in range(sum(pages))}:
        raise ValueError("incomplete or extra routed pages")
    ledger = partition(observations(c)["rows"])
    if ledger["total"] != row["times"]["wall"]:
        raise ValueError("event ledger does not close")
    times = row["times"]
    times.update({k:ledger["spent"].get(k,0) for k in FEATURES})
    times["lookup"] = choice["hi"]-choice["lo"]
    times["post_to_router"] = hand["timing"]["router_lo"]-hand["timing"]["post_hi"]
    times["drain"] = c["drain_count"]
    times["handover"] = c["switch_count"]
    times["other_early"] = times["early"]-times["post_to_router"]-times["drain"]-times["handover"]
    row.update(code=choice["code"], ranks=rank_mask, releases=posts(c),
               terminal=hand["timing"]["end_head"], routed=used,
               rank_end=[c["consumer_spans"][i]["end"] for i in (27,55,83,111)],
               idle_polls=sum(p["reason"]=="idle" for p in c["poll_spans"]))
    return row


def contrast(a,b,raw_a,raw_b):
    delta = {k:v-b["times"][k] for k,v in a["times"].items()}
    if delta["combined"] != delta["early"]+sum(delta[k] for k in FEATURES):
        raise ValueError("double counted time at overlap")
    before,after = set(a["carried"]), set(b["carried"])
    shared = before & after
    changed = sorted((set(b["high"])-set(a["high"])) & shared)
    # Both runs carried the same band. Only the order of its fragments differs.
    work = [raw_a["consumer_spans"][i-1]["count"]-raw_b["consumer_spans"][i-1]["count"]
            for i in changed]
    return dict(old=a["case"],new=b["case"],layout=a["case"][1:5],
                delta=delta,saved_ms=delta["combined"]*MS,
                rank_end=[x-y for x,y in zip(a["rank_end"],b["rank_end"],strict=True)],
                prefix_advance=[a["post_ends"][k]-b["post_ends"][k] for k in (1,3,5)],
                exposed_by_rank=[x-y for x,y in zip(a["exposed_by_rank"],b["exposed_by_rank"],strict=True)],
                gained=sorted(after-before),lost=sorted(before-after),reversed=changed,
                preceding_consumer=work)


def transfer(pairs, schedule):
    selected = {x["code"]:x for x in schedule["layouts"] if x["code"] in CODES.values()}
    if len(selected)!=3 or any((s["old"],s["new"])!=(8,14) for s in selected.values()):
        raise ValueError("wrong archived change set")
    coverage = sum(x["uses"] for x in selected.values())
    by_layout = {}
    for layout,code in CODES.items():
        gains = [p["delta"]["wall"]*MS for p in pairs if p["layout"]==layout]
        n = selected[code]["uses"]
        by_layout[layout] = dict(uses=n,demand_ms=gains,
                                 substituted_ms_per_token=mean(gains)*n/535)
    revised = sum(x["substituted_ms_per_token"] for x in by_layout.values())
    profiles = {}
    for label in ("range_resident1","range_resident6"):
        previous = schedule["summary"][label]["retune_gain"]["gain_ms"]
        part = sum(x["contribution_ms"][label] for x in selected.values())
        profiles[label] = dict(original_ms=previous,three_modeled_ms=part,
                               others_unchanged_ms=previous-part,
                               substituted_ms=previous-part+revised)
    return dict(calls=coverage,changed=schedule["changed_layers"],layers=535*12,
                by_layout=by_layout,profiles=profiles,
                scope="Demand only. Apply two fixed-phase ABAB observations per code to every reuse. "
                      "All other modeled contributions unchanged.")


def compare_prior(result, prior):
    cases = prior["cases"]
    if tuple(c["case"] for c in cases) != ORDER:
        raise ValueError("incorrect prior mirror")
    for measured,c in zip(result["rows"].values(),cases,strict=True):
        if (c["ranks"] != measured["ranks"] or c["code"] != measured["code"] or
                c["depths"] != list(map(int,c["case"][1:5])) or c["carries"]!=len(c["launch_ids"])):
            raise ValueError("forecast targets different table entries")
        measured["residuals"] = dict(
            wall=measured["times"]["wall"]-c["wall"],
            combined=measured["times"]["combined"]-c["combined"],
            carry=sorted(set(measured["carried"])^set(c["launch_ids"])),
            posts=[x-y["band"] for x,y in zip(measured["bands"],c["posts"],strict=True)])
    for pair,(i,j) in zip(result["pairs"],PAIRS,strict=True):
        a,b = cases[i],cases[j]
        predicted = a["combined"]-b["combined"]
        first = sorted(set(a["launch_ids"])^set(b["launch_ids"]))
        actual = sorted(pair["gained"]+pair["lost"])
        pair.update(prediction=predicted,error=pair["delta"]["combined"]-predicted,
                    demand_error=pair["delta"]["wall"]-(a["wall"]-b["wall"]),
                    first_predicted_carry_change=first[0] if first else None,
                    first_carry_change=actual[0] if actual else None)
    errors = [r["residuals"] for r in result["rows"].values()]
    pairs = result["pairs"]
    result["metrics"].update(
        predicted_ms=mean(p["prediction"] for p in pairs)*MS,
        pair_mae=mean(abs(p["error"]) for p in pairs),
        demand_pair_mae=mean(abs(p["demand_error"]) for p in pairs),
        wall_mae=mean(abs(x["wall"]) for x in errors),
        pair_signs=sum(p["prediction"]*p["delta"]["combined"]>0 for p in pairs),
        demand_signs=sum(p["prediction"]*p["delta"]["wall"]>0 for p in pairs),
        carry_misses=sum(len(x["carry"]) for x in errors),
        release_misses=sum(n!=0 for x in errors for n in x["posts"]))


def score(data, schedule=None, prior=None):
    cases = data["cases"]
    if (data["mode"]!="image_c" or not data["timing_usable"] or
            tuple(c["case"] for c in cases)!=ORDER):
        raise ValueError("expected twelve verified physical table arms")
    rows = [summarize(c) for c in cases]
    groups = {}
    for c in cases:
        layout = c["case"][1:5]
        ident = identity(c)
        if groups.setdefault(layout,ident)!=ident:
            raise ValueError("replicate changed physical addresses, descriptor cuts or consumer results")
    pairs = [contrast(rows[i],rows[j],cases[i],cases[j]) for i,j in PAIRS]
    m = dict(cases=len(cases),pairs=len(pairs),positive=sum(p["saved_ms"]>0 for p in pairs),
             gain_ms=mean(p["saved_ms"] for p in pairs),reversed=sum(len(p["reversed"]) for p in pairs),
             preceding_slow=sum(t<0 for p in pairs for t in p["preceding_consumer"]),
             preceding_count=sum(sum(p["preceding_consumer"]) for p in pairs),
             minimum_ms=min(p["saved_ms"] for p in pairs),maximum_ms=max(p["saved_ms"] for p in pairs))
    for k in (*FEATURES,"early","lookup","wall","tail","last_head"):
        m[k+"_ms"] = mean(p["delta"][k] for p in pairs)*MS
    for layout in CODES:
        group = [p for p in pairs if p["layout"]==layout]
        m["gain_"+layout+"_ms"] = mean(p["saved_ms"] for p in group)
        m["demand_"+layout+"_ms"] = mean(p["delta"]["wall"]*MS for p in group)
    result = dict(metrics=m,rows={r["case"]:r for r in rows},pairs=pairs,
                  scope="Combined gain includes both early windows and paid selection. "
                        "Paired ABAB component, no media clock or complete token measurement.")
    if schedule is not None:
        result["transfer"] = transfer(pairs,schedule)
    if prior is not None:
        compare_prior(result,prior)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    def read(rel):
        return json.loads((args.bench/rel).read_bytes())
    result = score(read("measured/comparison.json"),read("../schedule.json"),read("prior/freeze.json"))
    if args.metrics:
        args.metrics.write_text(json.dumps(result["metrics"],indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
