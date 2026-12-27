"""Do measured interior timings transfer by exact file address after prefix hits?

This is a diagnostic for the same ABAB fixture and controller. Only replace a
full 256-sector transfer with one at the exact same relative sector, length
and rank in the K144 donor. The first, shorter transfer keeps its prior. No
fit uses measurements from the scored cases. Keep gaps, host and PI unchanged.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

from .v6_handoff import demand, OFFSETS
from .v6_handoff_decisions import diagnose
from .v6_handoff_score import compare
from .v6_rank_handoff import read, SCRATCH, selected, SLOTS, ORDER, CONTRASTS
from .v6_rank_watch import raw_jobs, category
from .v6_schedule import K144, MS, PAGE, TOP, profiles


def by_sector(service, depths):
    """Apply only where the caller knows the same K144 source at each rank.

    The local index advances in the donor by one interior command per hit.
    The shifted 144-sector prefix has no exact match. Skipping a whole
    expert or changing its partition needs a different model.
    """
    width = len(K144)
    if (len(depths) != TOP or len(service.dat) != TOP * width or
            any(type(n) is not int or not 0 <= n < width for n in depths)):
        raise ValueError("expected four K144 prefix depths with a remaining short job")
    if K144[1:] != (PAGE,) * (width-1):
        raise ValueError("requires equal-sized interior commands")
    data = list(service.dat)
    for rank, n in enumerate(depths):
        first = rank * width
        for job in range(1, width - n):
            data[first+job] = service.dat[first+job+n]
    return replace(service, dat=tuple(data))


def source_signature(capture):
    return [(row["lba"],row["sectors"]) for row in capture["files"]]


def trial(case, donor, prior, pages, *, watch=False):
    label = case["arm"]
    slots = () if label == "cold" else SLOTS[label]
    pages = selected(pages, slots)
    depths = tuple(sum(p["hit"] and p["label"][0]==letter for p in pages)
                   for letter in "AB") + (0, 0)
    origin = pages[0]["lba"]-OFFSETS["A"]
    anchor = prior["fixture"]-prior["count"]["wall"]
    result = {}
    for name, service in (("index",donor), ("sector",by_sector(donor,depths))):
        run = demand(service, pages, case["early_jobs"], 2, origin, scratch=SCRATCH)
        run["fixture"] = anchor + run["count"]["wall"]
        if name == "index" and (run["count"] != prior["count"] or
                                run["launches"] != prior["launches"]):
            raise ValueError("index replay differs from original")
        detail = compare(case,run,slots=slots)
        diagnostic = diagnose(case,run,detail,service,pages,scratch=SCRATCH)
        row = result[name] = dict(wall=run["count"]["wall"], error=detail["error"]["wall"],
                                  early=anchor, carries=run["launches"], wrong=diagnostic["changed"],
                                  missed=diagnostic["outside_visibility"],
                                  b_band=run["posts"][1]["band"],
                                  post_errors=[p["end"]-p["expected_end"] for p in detail["posts"]])
        if watch and case["watch"]["on"]:
            jobs = raw_jobs(case,run,diagnostic,service)
            by_band = {}
            for band, d in diagnostic["decisions"].items():
                need = d["required"]
                if need <= 8:
                    continue
                t = jobs[need]["modeled"] + service.visibility
                poll = d["actual_poll"]
                by_band[band] = category(poll["lo"],poll["hi"],(t,t),d["observed"])
            for j in jobs.values():
                j["shifted"] = depths[j["rank"]] > 0 and j["sectors"] == PAGE
            row.update(jobs=list(jobs.values()),decisions=by_band)
    return dict(case=case["case"], arm=label, depths=depths, donor=donor.name, **result)


def mae(values):
    return mean(map(abs,values))


def summarize(rows, name):
    arms = [c[name] for c in rows]
    stats = dict(wall_mae=mae(r["error"] for r in arms),
                 carry_errors=sum(len(r["wrong"]) for r in arms),
                 head_misses=sum(r["missed"] for r in arms),
                 post_mae=mae(n for r in arms for n in r["post_errors"]))
    jobs = [j for r in arms for j in r.get("jobs",[])]
    if jobs:
        decisions = [d for r in arms for d in r.get("decisions",{}).values()]
        stats.update(raw_mae=mae(j["raw_error"] for j in jobs),
                     dat_mae=mae(j["dat_error"] for j in jobs),
                     shifted=sum(j["shifted"] for j in jobs),
                     shifted_dat_mae=mae(j["dat_error"] for j in jobs if j["shifted"]),
                     shifted_endpoint_mae=mae(j["raw_error"] for j in jobs if j["shifted"]),
                     visibility_misses=sum(j["prior_miss"] for j in jobs),
                     carry_mismatch=sum(v in ("earlier","later") for v in decisions),
                     ambiguous=decisions.count("ambiguous"))
    for key,(a,b) in CONTRASTS.items():
        if {a,b} <= {c["arm"] for c in rows}:
            stats[key+"_ms"] = MS*(mean(c[name]["wall"] for c in rows if c["arm"]==a)
                                   -mean(c[name]["wall"] for c in rows if c["arm"]==b))
    return stats


def study(root):
    source = read(root/"chain-resident-watch-measured/comparison.json")
    donors = profiles(source,read(root/"chain-resident-measured/comparison.json"))
    base = root/"console-cycle-20261227/v6"
    trace = read(base/"rank/prediction/forecast.json")
    old = read(root/"v6-list-handoff-20261227/trace.json")
    output = {"scope":"Count. dat/endpoint/visibility conditioned on recorded posts. "
                      "Decision checks also condition on physical poll times. Wall and "
                      "carry_errors use independently scheduled demand.", "metrics":{}}
    for fixture in ("rank-watch", "rank", "handoff"):
        watch, first = fixture == "rank-watch", fixture == "handoff"
        capture = read(base/fixture/"measured/comparison.json")
        if (capture["mode"] != "image_c" or not capture["timing_usable"] or
                (watch and not capture["trace_usable"]) or
                source_signature(capture) != source_signature(source)):
            raise ValueError("cannot transfer position timing to another file or card")
        labels = (("cold","discard","hit","hit","discard","cold") if first else
                  ORDER * (2 if watch else 1))
        rows = []
        for i,(c,label) in enumerate(zip(capture["cases"],labels,strict=True)):
            if c["arm"] != label:
                raise ValueError("case labels changed")
            donor = donors[(i//3 if first else (i%10)//5)]
            prior = (old["profiles"][donor.name]["arms"]["miss" if label=="discard" else label]
                     if first else trace["profiles"][donor.name][label])
            rows.append(trial(c,donor,prior,trace["pages"],watch=watch))
        output[fixture] = rows
        for name in ("index","sector"):
            for k,v in summarize(rows,name).items():
                output["metrics"][fixture.replace("-","_")+"_"+name+"_"+k] = v
    return output, donors


def depth_forecast(root, donors):
    from .v6_prefix_depth import simulate
    freeze = read(root/"console-cycle-20261227/search/depth/freeze.json")
    result = {}
    for donor in donors:
        estimates = result[donor.name] = {}
        for name,base in freeze["profiles"][donor.name]["arms"].items():
            depths = tuple(base["depths"])
            ref = simulate(donor,depths)
            if ref["ticks"] != base["ticks"] or ref["launches"] != base["launches"]:
                raise ValueError("depth replay differs")
            run = simulate(by_sector(donor,depths), depths)
            estimates[name] = dict(wall=run["ticks"], delta=run["ticks"]-ref["ticks"],
                                   carries=run["launches"], posts=run["posts"], raw=run["raw"])
        for row in estimates.values():
            row["gain_ms"] = (estimates["A2B2"]["wall"]-row["wall"])*MS
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--metrics",type=Path)
    args = parser.parse_args()
    result, donors = study(args.root)
    result["depth"] = depth_forecast(args.root,donors)
    if args.metrics:
        args.metrics.write_text(json.dumps(result["metrics"],indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.14.9
