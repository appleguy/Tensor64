"""Cross measured occupancy and card activity after scoring the frozen C/D/E/F run."""
import argparse
from itertools import accumulate
import json
from pathlib import Path

if __package__:
    from .analyze_guest import fence
    from .window_service import (average_dat, check, compute_profile, groups, prepare, prices,
                                 replay, residuals, shape, validate)
else:
    from analyze_guest import fence
    from window_service import (average_dat, check, compute_profile, groups, prepare, prices,
                                replay, residuals, shape, validate)


def inputs(forecast, compute, observed):
    check(observed["mode"] == "image_c" and observed["trace_usable"] and observed["timing_usable"]
          and [f["offset"] for f in observed["files"]] == [9792, 12240, 14688, 17136],
          "need complete CDEF chain")
    check([c["case"] for c in observed["cases"]] == ["k144_0", "k160_1", "k160_2", "k144_3"],
          "incorrect CDEF arms")
    control = compute_profile(groups(compute)["tile"])
    for k in (144, 160):
        key = f"k{k}"
        pair = [c for c in observed["cases"] if c["arm"] == key]
        cuts = shape(k)
        check(len(pair) == 2 and all(c["sources"] == list("cdef") and c["watch"]["on"]
              and [j["sectors"] for j in c["trace"]["jobs"]] == list(cuts)*4
              and tuple(c["sectors_per_descriptor"]) == cuts for c in pair),
              "incorrect CDEF job boundaries")
        prior = forecast["configs"][key]
        measured = dict(prior, latencies=prices(cuts, average_dat(pair, 40)))
        current = compute_profile(pair)
        for mode, cfg, host in (("dat", measured, control), ("host", prior, current),
                                ("both", measured, current)):
            yield f"distinct-{key}-{mode}", k, cfg, host, pair


def decision(case, band, k, physical):
    """The first legal read after the prior band's last fragment decides this prefix."""
    required = fence(band, list(accumulate(512*n for n in shape(k))))
    prev = [t for t in case["transfers"] if t["index"] == band-1][-1]
    polls = case["poll_spans" if physical else "polls"]
    p = next((v for v in polls if v["lo"] >= prev["end"]), None)
    check(p is not None, "missing read after PI")
    if physical:
        check(p["reason"] in ("pi", "join") and p["hi"] <= case["consumer_spans"][band-1]["start"],
              "not the pre-consumer decision")
        lo, hi = case["trace"]["jobs"][required-1]["endpoint_count"]
        head = p["head"]
    else:
        check(p["kind"] in (1, 3), "not a PI or join read")
        lo = hi = case["jobs"][required-1]["raw_close"]
        head = p["new"]
    hit = band in case["launch_ids"]
    check(hit == (head >= required), "read does not explain launch")
    return dict(required=required, hit=hit, head=head, poll=[p["lo"], p["hi"]], raw=[lo, hi],
                poll_minus_raw=[p["lo"]-hi, p["hi"]-lo])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "forecast", "compute", "observed"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--prepare", action="store_true")
    args = cli.parse_args()
    forecast, compute, observed = [json.loads(f.read_text()) for f in
                                    (args.forecast, args.compute, args.observed)]
    scores, runs, flat, choices = {}, {}, {}, {}
    for stem, k, cfg, host, pair in inputs(forecast, compute, observed):
        if args.prepare:
            prepare(args.build, host, "tile", stem+"-", config=cfg)
            continue
        key, mode = f"k{k}", stem.split("-")[-1]
        lines = (args.build/(stem+".log")).read_text().splitlines()
        run = replay(lines, k, host, cfg)
        validate(run, cfg, k, 0, 0)
        by_mode = runs.setdefault(key, {"frozen": forecast["runs"][key]})
        by_mode[mode] = run
        if mode != "both":
            continue
        for label, trial in by_mode.items():
            tag = key+"_"+label
            score = residuals(trial, observed, k, arm=key, names=[c["case"] for c in pair])
            scores[tag] = score
            flat.update({tag+"_"+name: val for name, val in score["metrics"].items()})
        if k == 160:
            # Predeclared misses from the frozen prediction. Keep both physical repeats.
            for band in (48, 52, 104, 108):
                model = {m: decision(v, band, k, False) for m, v in by_mode.items()}
                choices[band] = dict(model=model, measured={c["case"]: decision(c, band, k, True) for c in pair})
    if not args.prepare:
        print(json.dumps(dict(metrics=flat, decisions=choices, scores=scores, runs=runs), indent=2))


if __name__ == "__main__":
    main()
