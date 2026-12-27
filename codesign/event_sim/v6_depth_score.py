"""Compare useful prefix allocation at constant early traffic on the six physical layouts.

All times are in Count. A cold rank may still read A or B as fixture data.
This comparison must preserve every PI byte and early job across the arms.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .v6_prefix_score import BREAKDOWN, measured
from .v6_schedule import MS
from .v6_rank_handoff import read

ORDER = ("A2B2","A3B2","A4B2","A4B3","A3B3","A2B3")
PAIRS = dict(a3_b2=("A2B2","A3B2"),a3_b3=("A2B3","A3B3"),
             a4_b2=("A3B2","A4B2"),a4_b3=("A3B3","A4B3"),
             b3_a2=("A2B2","A2B3"),b3_a3=("A3B2","A3B3"),b3_a4=("A4B2","A4B3"),
             all=("A2B2","A4B3"),equal_five=("A3B2","A2B3"),equal_six=("A3B3","A4B2"))


def case_score(c,x,alt):
    actual = measured(c)
    posts = c["publications"]
    expected = x["posts"]
    if (c["landed_pages"] != x["depths"] or c["early_jobs"] != 8 or
            c["handoff"]["timing"]["end_head"] != x["terminal"] or
            c["handoff"]["timing"]["router_head"] != 8 or
            sum(actual[k] for k in BREAKDOWN) != actual["wall"] or
            c["combined_count"] != c["early_count"]+actual["wall"]):
        raise ValueError("changed prefix, ring or timing interval")
    pi = [p for p in x["events"] if p["kind"] == "pi"]
    if len(pi)!=148 or any((a["index"],a["offset"],a["bytes"])!=(b["band"],b["cart"],b["size"])
                             for a,b in zip(c["transfers"],pi,strict=True)):
        raise ValueError("changed PI placement")
    if any((p["first"],p["jobs"])!=(q["first"],q["jobs"]) for p,q in zip(posts,expected,strict=True)):
        raise ValueError("different actual list")
    totals = Counter()
    for part in c["handoff"]["routes"]:
        totals[part["slot"]] += part["bytes"]
    if dict(totals)!={i:131072 for i in range(8) if x["mask"]>>i&1}:
        raise ValueError("consumed different landing pages")
    wall = actual["wall"]
    actual.update(combined=c["combined_count"],early=c["early_count"],carries=len(c["launch_ids"]))
    return dict(case=c["case"],observed=actual,base=x["ticks"],sector=alt["wall"],
                base_error=wall-x["ticks"],sector_error=wall-alt["wall"],
                gained=sorted(set(c["launch_ids"])-set(x["launches"])),
                lost=sorted(set(x["launches"])-set(c["launch_ids"])),
                base_bands=[p["band"] for p in expected],sector_bands=[p[4] for p in alt["posts"]],
                actual_bands=[p["band"] for p in posts],
                actual_heads=[p["head"] for p in posts],actual_acks=[p["ack_sectors"] for p in posts])


def score(capture, freeze, alt):
    if (capture["mode"]!="image_c" or not capture["timing_usable"] or
            len(capture["cases"])!=12 or
            any(c["buffers"]["addresses"]!=capture["cases"][0]["buffers"]["addresses"]
                for c in capture["cases"])):
        raise ValueError("expected twelve paired, placement-matched observations")
    if [(p["cart"],p["file_sector"],p["lba"]) for p in capture["landing"]] != [
            (p["cart"],p["file_sector"],p["lba"]) for p in freeze["pages"]]:
        raise ValueError("wrong ordered early reads")
    rows = {}
    for i,(c,k) in enumerate(zip(capture["cases"],ORDER+ORDER[::-1],strict=True)):
        name = "resident1" if i<6 else "resident6"
        if c["case"]!=f"d{k[1]}{k[3]}_{i}":
            raise ValueError("incorrect mirror order")
        row = case_score(c,freeze["profiles"][name]["arms"][k],alt["depth"][name][k])
        rows.setdefault(k,[]).append(row)
    values = [r for group in rows.values() for r in group]
    summary = dict(cases=len(values),jobs=sum(c["handoff"]["timing"]["end_head"]
                  for c in capture["cases"]),transfers=sum(len(c["transfers"]) for c in capture["cases"]))
    for method in ("base","sector"):
        summary[method+"_mae"] = mean(abs(q[method+"_error"]) for q in values)
        summary[method+"_b_band_mae"] = mean(abs(q["actual_bands"][1]-q[method+"_bands"][1]) for q in values)
    effects = {}
    for label,(a,b) in PAIRS.items():
        effect = effects[label] = {}
        for k in ("combined","wall","early","carries",*BREAKDOWN,"base","sector"):
            v = [x[k]-y[k] if k in ("base","sector") else x["observed"][k]-y["observed"][k]
                 for x,y in zip(rows[a],rows[b],strict=True)]
            effect[k] = dict(pairs=v,mean=mean(v))
        for k in ("combined","base","sector"):
            summary[f"{label}_{k}_ms"] = MS*effect[k]["mean"]
    return dict(metrics=summary,rows=rows,effects=effects,
                scope="Two matched passes per pair, positive means savings from second pattern. "
                      "Base and sector compare demand only. No raw media trace or full decode.",
                units="Count except explicit ms, band, carry, job, and transfer counts")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--metrics",type=Path)
    args = ap.parse_args()
    base = args.root/"console-cycle-20261227"
    d = base/"search/depth"
    result = score(read(d/"bench/measured/comparison.json"),read(d/"freeze.json"),
                   read(base/"v6/rank-watch/position/score.json"))
    if args.metrics:
        args.metrics.write_text(json.dumps(result["metrics"],indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.7
