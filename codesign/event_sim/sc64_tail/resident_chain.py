"""Drive a resident-input counterfactual with independent measured media and compute."""
import argparse
import json
import sys
from pathlib import Path

if __package__:
    from .analyze_guest import check, compare
    from .partition import host_costs, prepare, replay, shape
    from .phase_follow import inputs, contrast, validate
else:
    from analyze_guest import check, compare
    from partition import host_costs, prepare, replay, shape
    from phase_follow import inputs, contrast, validate


def dense_costs(dense):
    check(dense["timing_usable"] and dense["mode"] == "image_c" and
          [c["mode"] for c in dense["cases"]] == [
              "retimed", "resident", "adjusted", "adjusted", "resident", "retimed"],
          "need the paired resident-input suite")
    base, cached = dense["retimed"], dense["resident"]
    check(base["tile_launches"] == cached["tile_launches"] == 64*48, "invalid number of SP launches")
    saving = (base["compute_without_probe"]-cached["compute_without_probe"])/(64*48)
    upload = cached["activation_count"]-base["activation_count"]
    check(0 < saving < 1000 and 0 < upload < 5000, "inconsistent dense measurements")
    return saving, upload


def transform(case, per_tile, upload):
    """Project the activation change only. No timing or change to the poll/PI sequence is imposed."""
    check(tuple(case["sectors_per_descriptor"]) == shape(144), "need compact K144 schedule")
    bands, gates = [], []
    for band in case["consumer_spans"]:
        local = band["band"] % 28
        check(band["calls"] == (24 if local < 16 else 16), "wrong tile count")
        elapsed = band["count"] - per_tile*band["calls"] + (upload if not local else 0)
        check(elapsed > 0, "negative compute")
        bands.append(dict(band, count=elapsed))
    for g in case["gate_spans"]:
        gates.append(dict(g, count=g["count"] + upload*2/3))
    return dict(arm="tile", consumer_spans=bands, gate_spans=gates)


def forecast_inputs(card, balance, dense):
    check(balance["timing_usable"] and balance["mode"] == "image_c", "need physical host costs")
    cases = [c for c in balance["cases"] if c["arm"] == "k144"]
    check(len(cases) == 6, "need all six K144 controls")
    control = dict(balance, cases=[dict(c, arm="tile") for c in cases])
    _, media = inputs(card, 144)
    cfg = dict(host_costs(control, "tile", 4), latencies=media["latencies"])
    per_tile, upload = dense_costs(dense)
    profiles = dict(tile=control)
    for name, factor in (("half", .5), ("resident", 1.0)):
        profiles[name] = dict(mode="image_c", timing_usable=True, cases=[
            transform(c, factor*per_tile, upload) for c in cases])
    return profiles, cfg, dict(per_tile=per_tile, upload=upload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    for key in ("card", "balance", "dense"):
        p.add_argument(key, type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--stream", action="store_true")
    args = p.parse_args()
    profiles, cfg, flat = forecast_inputs(*(json.loads(f.read_text()) for f in
                                           (args.card, args.balance, args.dense)))
    results = {}
    for name, host in profiles.items():
        prefix = "rsp-"+name
        if args.prepare:
            prepare(args.build, host, "tile", prefix+"-", config=cfg)
            continue
        if args.stream:
            lines = []
            for line in sys.stdin:
                lines.append(line.rstrip())
                if line.startswith("SDTAIL_DONE,"):
                    break
        else:
            lines = (args.build/(prefix+".log")).read_text().splitlines()
        run = replay(lines, 144, host, cfg)
        validate(run, cfg, 144, 0, 0)
        if name == "tile":
            base = run
        entry = results[name] = contrast(run, base)
        if name == "tile":
            entry["control"] = compare(run, host["cases"])
            entry["metrics"]["control_wall_error"] = entry["control"]["delta"]["total_count"]
        for field in ("consumer_count", "gate_count", "tail_count", "b_pub", "c_pub"):
            entry["metrics"][field] = run["summary"][field]
        flat.update({name+"_"+k: v for k, v in entry["metrics"].items()})
    if not args.prepare:
        print(json.dumps(dict(config=cfg, forecasts=results, metrics=flat), indent=2))


if __name__ == "__main__":
    main()
