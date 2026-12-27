"""Score the frozen K144 resident forecast and replay with only host compute replaced."""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

if __package__:
    from .analyze_guest import check, compare
    from .partition import prepare, replay, shape
    from .phase_follow import validate
else:
    from analyze_guest import check, compare
    from partition import prepare, replay, shape
    from phase_follow import validate

ARMS = ("tile", "resident")


def groups(observed):
    cases = observed["cases"]
    check(observed["mode"] == "image_c" and observed["timing_usable"]
          and [c["arm"] for c in cases] == ["tile", "resident", "resident", "tile"],
          "need paired K144 activation measurements")
    for c in cases:
        check(tuple(c["sectors_per_descriptor"]) == shape(144) and
              len(c["preloads"]) == (8 if c["arm"] == "resident" else 0),
              "wrong K144 activation geometry")
    return {a: [c for c in cases if c["arm"] == a] for a in ARMS}


def compute_profile(cases):
    # Only local occupancy goes back into the chip. Exclude clock origins, polls,
    # host issue times, upload subintervals, scheduling decisions and PI stamps.
    return dict(mode="image_c", timing_usable=True, cases=[
        dict(arm="tile", consumer_spans=[dict(band=s["band"], count=s["count"])
                                        for s in c["consumer_spans"]],
             gate_spans=[dict(after=s["after"], count=s["count"]) for s in c["gate_spans"]])
        for c in cases])


def residual(run, cases):
    score = compare(run, cases)
    schedule = [(p["first"], p["band"], p["ack_sectors"]) for p in run["publications"]]
    score["publication_mismatch"] = {
        c["case"]: [(p["first"], p["band"], p["ack_sectors"]) for p in c["publications"]] != schedule
        for c in cases}
    delta = score["delta"]
    delta["other_count"] = delta["total_count"] - sum(delta[k] for k in
        ("consumer_count", "gate_count", "exposed_pi_count"))
    return score


def paired(run_scores):
    """Error in predicted savings, observed control minus variant less the same prediction."""
    t, r = (run_scores[k]["delta"] for k in ARMS)
    return {k: t[k]-r[k] for k in t}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("forecast", type=Path)
    p.add_argument("observed", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--stream", action="store_true")
    args = p.parse_args()
    forecast = json.loads(args.forecast.read_text())
    cfg = forecast["config"]
    rows = groups(json.loads(args.observed.read_text()))
    metrics, scored = {}, {"frozen": {}, "compute": {}}
    for key in ARMS:
        cases = rows[key]
        prof = compute_profile(cases)
        prefix = "observed-"+key
        if args.prepare:
            prepare(args.build, prof, "tile", prefix+"-", config=cfg)
            continue
        if args.stream:
            lines = []
            for line in sys.stdin:
                lines.append(line.rstrip())
                if line.startswith("SDTAIL_DONE,"):
                    break
        else:
            lines = (args.build/(prefix+".log")).read_text().splitlines()
        chip = replay(lines, 144, prof, cfg)
        prior = forecast["forecasts"][key]["run"]
        for label, run in (("frozen", prior), ("compute", chip)):
            validate(run, cfg, 144, 0, 0)
            entry = scored[label][key] = residual(run, cases)
            entry["summary"] = run["summary"]
            entry["ids"] = run["launch_ids"]
            prefix_key = label+"_"+key+"_"
            metrics.update({prefix_key+k: v for k, v in entry["delta"].items()})
            metrics[prefix_key+"head_mae"] = entry["head_mae"]
            metrics[prefix_key+"different_ids"] = sum(len(ids) for row in entry["launches"].values()
                                                        for ids in row.values())
            metrics[prefix_key+"publication_mismatch"] = sum(entry["publication_mismatch"].values())
    if args.prepare:
        return
    saving = mean(c["total_count"] for c in rows["tile"])-mean(c["total_count"] for c in rows["resident"])
    metrics["observed_saved"] = saving
    for label, entries in scored.items():
        diff = paired(entries)
        metrics.update({label+"_paired_"+k: v for k, v in diff.items()})
        metrics[label+"_saved"] = saving - diff["total_count"]
    print(json.dumps(dict(metrics=metrics, residuals=scored), indent=2))


if __name__ == "__main__":
    main()
