"""Price useful and wasted early lists in the fixed-calendar handoff test.

The mirrored halves use the paired service profiles chosen before capture.
Separate the observed completion from media time and the combined component
interval from a model prediction that charges route choice and computation.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .v6_prefix_score import BREAKDOWN, TICKS_PER_MS, difference, measured

ORDER = ("cold0","discard1","hit2","hit3","discard4","cold5")
TREATMENTS = ("cold","miss","hit")
CONTRASTS = (("saved","cold","hit"), ("miss_cost","miss","cold"), ("useful","miss","hit"))


def projected(arm):
    c = arm["count"]
    return dict(wall=c["wall"], consume=c["consume"], gate=c["gate"], post=c["post"], poll=c["poll"],
                outside=c["idle"], pi_exposed=c["pi_exposed"], first_ready=arm["first_ready"],
                first_head=arm["first_head"], b_post=arm["b_post"], b_ready=arm["b_ready"],
                last_head=c["last_head"], tail=c["wall"]-c["last_head"],
                combined=arm["fixture"], early=arm["fixture"]-c["wall"], carries=c["carries"])


def physical(case):
    times = measured(case)
    times.update(combined=case["combined_count"], early=case["early_count"], carries=len(case["launch_ids"]))
    return times


def compare(case, arm, *, slots=None):
    actual, predicted = physical(case), projected(arm)
    for row in (actual,predicted):
        if sum(row[k] for k in BREAKDOWN) != row["wall"] or row["early"]+row["wall"] != row["combined"]:
            raise ValueError("timing attribution does not close")
    h = case["handoff"]
    if (case["kernel"]["mode"] != "resident" or len(case["preloads"]) != 8
            or h["timing"]["end_head"] != arm["head"] or len(case["transfers"]) != 148):
        raise ValueError("incompatible component workload")
    for piece, expected in zip(case["transfers"], arm["pi"], strict=True):
        cart = expected["cart"]
        # The second build moves only the cold buffer by an exact multiple
        # of 128 KiB. The four prefetched pages keep their original offsets.
        if 0x02000000 <= cart < 0x02132000:
            cart += 0x00d20000
        if (piece["index"],piece["offset"],piece["bytes"]) != (expected["band"],cart,expected["size"]):
            raise ValueError("PI route or cut changed")
    landed = Counter()
    for p in h["routes"]:
        landed[p["slot"]] += p["bytes"]
    if slots is None:
        slots = range(4) if case["arm"] == "hit" else ()
    if landed != {i:131072 for i in slots}:
        raise ValueError("incomplete landing")
    posts = []
    for p, exp, split in zip(case["publications"], arm["posts"], h["publications"], strict=True):
        if (p["first"],p["jobs"]) != (exp["first"],exp["jobs"]):
            raise ValueError("different publication sizes")
        posts.append(dict(first=p["first"], jobs=p["jobs"], band=p["band"], expected_band=exp["band"],
                          end=p["end"], expected_end=exp["end"], head=p["head"], expected_head=exp["head"],
                          ack=p["ack_sectors"], expected_prior_ack=exp["previous_ack"],
                          encode=split["encode_hi"]-split["stage_lo"], stage=split["stage_hi"]-split["encode_hi"],
                          doorbell=split["post_hi"]-split["post_lo"]))
    carries = set(case["launch_ids"])
    fc = set(arm["launches"])
    return dict(case=case["case"], observed=actual, forecast=predicted, error=difference(actual, predicted),
                lost=sorted(fc-carries), gained=sorted(carries-fc), posts=posts, bytes_by_slot=dict(landed),
                early_head=h["timing"]["router_head"], first_polls=h["polls"]["total"],
                drain=case["drain_count"], switch=case["switch_count"], early_post=case["early_post"],
                initial_pi=case["transfers"][0]["start"], jobs=h["timing"]["end_head"])


def result(comparison, forecast):
    cases = comparison["cases"]
    if (comparison["mode"] != "image_c" or not comparison["timing_usable"]
            or tuple(c["case"] for c in cases) != ORDER
            or any(c["buffers"]["addresses"] != cases[0]["buffers"]["addresses"] for c in cases)):
        raise ValueError("expected matched six-case handoff with fixed RDRAM slots")
    pairs = []
    for profile, indices in (("resident1",(0,1,2)), ("resident6",(5,4,3))):
        arms = forecast["profiles"][profile]["arms"]
        details = {key:compare(cases[i], arms[key]) for key,i in zip(TREATMENTS,indices,strict=True)}
        contrasts = {}
        for label,a,b in CONTRASTS:
            delta = {field:difference(details[a][field],details[b][field])
                     for field in ("observed","forecast","error")}
            delta["ms"] = delta["observed"]["combined"]/TICKS_PER_MS
            contrasts[label] = delta
        pairs.append(dict(profile=profile, details=details, contrasts=contrasts))
    metrics = {}
    for label,_,_ in CONTRASTS:
        rows = [pair["contrasts"][label] for pair in pairs]
        for field in ("observed","forecast","error"):
            for k in ("combined","early","wall","carries","last_head","tail"):
                metrics[f"{label}_{field}_{k}"] = mean(r[field][k] for r in rows)
        metrics[label+"_ms"] = mean(r["ms"] for r in rows)
    metrics.update(ready_at_first=sum(c["handoff"]["timing"]["router_head"] == 8 for c in cases),
                   used_bytes=cases[2]["routed_bytes"], second_page_bytes=cases[2]["routed_bytes"]//2,
                   hit_carries=mean(c["look_count"] for c in cases[2:4]))
    return dict(units="Count except explicit ms, jobs, carries and bytes", metrics=metrics,
                policy="saved = cold - hit, miss_cost = discard - cold, useful = discard - hit",
                scope="Fixed attention PI and wait gate, four ABAB expert fixtures. No model chooser or raw SD trace.",
                selected=forecast["selected"], slots=cases[0]["buffers"]["addresses"], pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("forecast", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    report = result(json.loads(args.comparison.read_bytes()),json.loads(args.forecast.read_bytes()))
    if args.metrics:
        args.metrics.write_text(json.dumps(report["metrics"],indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
