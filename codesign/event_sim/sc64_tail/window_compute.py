"""Transfer an earlier linked tiled compute profile to the C/D/E/F replay.

The default prediction uses the older A/B profiles and isolated DAT forecast.
The optional calibration uses C/D/E/F spans from the opposite partition only.
Whole consumer spans can include concurrent PI effects. PI durations themselves
are not added.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .late_gate import responses, sweep
    from .window_diagnostics import decision
    from .window_service import check, compute_profile, prepare, replay, residuals, shape, validate
else:
    from late_gate import responses, sweep
    from window_diagnostics import decision
    from window_service import check, compute_profile, prepare, replay, residuals, shape, validate


def profiles(control):
    """Return earlier A/B costs by K, averaged across the two passes by profile()."""
    check(control["mode"] == "image_c" and control["timing_usable"] and control["trace_usable"]
          and control["clear"] == 0x8003ae00
          and [r["offset"] for r in control["files"]] == [4896, 7344] * 2,
          "need the earlier A/B trace with matching tiled reducer placement")
    data = {}
    for index, k in enumerate((144, 160)):
        key = f"k{k}"
        cases = [c for c in control["cases"] if c["arm"] == key]
        check([c["case"] for c in cases] == [f"{key}_{index}", f"{key}_{7-index}"]
              and all(c["watch"]["on"] and c["sp"]["mode"] == "tile"
                      and c["sources"] == list("abab")
                      and tuple(c["sectors_per_descriptor"]) == shape(k)
                      for c in cases), "wrong A/B control cases")
        data[k] = cases
    return {"same": {k: compute_profile(data[k]) for k in data},
            "pooled": {k: compute_profile(data[144] + data[160]) for k in data},
            "fixed": {k: compute_profile(data[144]) for k in data}}


def cross_profiles(control, calibration):
    """For each target, extract only the opposite partition's local timings."""
    base = profiles(control)["same"]
    check(calibration["mode"] == "image_c" and calibration["timing_usable"]
          and calibration["trace_usable"] and calibration["clear"] == control["clear"]
          and [r["offset"] for r in calibration["files"]] == [9792, 12240, 14688, 17136],
          "expected earlier C/D/E/F controls")
    result = {"gate": {}, "bands": {}, "both": {}}
    for index, (k, other) in enumerate(((144, 160), (160, 144))):
        source = [c for c in calibration["cases"] if c["arm"] == f"k{other}"]
        check([c["case"] for c in source] == [f"k{other}_{j}" for j in (1-index, 2+index)]
              and all(c["sources"] == list("cdef") and c["watch"]["on"]
                      and tuple(c["sectors_per_descriptor"]) == shape(other)
                      and c["sp"]["mode"] == "tile" for c in source), "wrong opposite partition")
        alternate = compute_profile(source)
        for mode in result:
            mixed = [dict(arm="tile",
                          consumer_spans=(old if mode == "gate" else new)["consumer_spans"],
                          gate_spans=(old if mode == "bands" else new)["gate_spans"])
                     for old, new in zip(base[k]["cases"], alternate["cases"], strict=True)]
            result[mode][k] = dict(mode="image_c", timing_usable=True, cases=mixed)
    return result


def predict(build, prior, control, preparing, opposite=None, gate_sweep=False):
    runs = {}
    data = profiles(control) if opposite is None else cross_profiles(control, opposite)
    if gate_sweep:
        data = sweep(profiles(control)["same"], data["both"])
    for mode, costs in data.items():
        runs[mode] = {}
        for k, source in costs.items():
            key = f"k{k}"
            if k == 144 and mode == "fixed":
                if not preparing:
                    runs[mode][key] = runs["same"][key]
                continue
            cfg = prior["configs"][key]
            prefix = ("transfer-" if opposite is None else "opposite-") + key + "-" + mode
            if preparing:
                prepare(build, source, "tile", prefix + "-", config=cfg)
                continue
            lines = (build / (prefix + ".log")).read_text().splitlines()
            run = replay(lines, k, source, cfg)
            validate(run, cfg, k, 0, 0)
            runs[mode][key] = run
    return runs


def score(runs, prior, observed):
    check(observed["mode"] == "image_c" and observed["timing_usable"] and observed["trace_usable"]
          and observed["clear"] == 0x8003ae00
          and [r["offset"] for r in observed["files"]] == [9792, 12240, 14688, 17136],
          "expected C/D/E/F physical trace")
    scores, flat, decisions = {}, {}, {}
    models = {"frozen": prior["runs"], **runs}
    for index, k in enumerate((144, 160)):
        key = f"k{k}"
        names = [f"{key}_{index}", f"{key}_{3-index}"]
        targets = [c for c in observed["cases"] if c["case"] in names]
        check(len(targets) == 2 and all(c["sources"] == list("cdef") for c in targets),
              "expected two C/D/E/F repeats")
        for label, trials in models.items():
            run = trials[key]
            name = label + "_" + key
            r = scores[name] = residuals(run, observed, k, arm=key, names=names)
            flat.update({name + "_" + field: v for field, v in r["metrics"].items()})
            for field in ("consumer_count", "gate_count", "exposed_pi_count"):
                flat[name + "_" + field + "_delta"] = r["guest"]["delta"][field]
        if k == 160:
            for band in (48, 52, 104, 108):
                decisions[band] = {
                    "models": {m: decision(rs[key], band, k, False) for m, rs in models.items()},
                    "physical": {c["case"]: decision(c, band, k, True) for c in targets}}
    for name, rs in models.items():
        flat[name + "_contrast"] = rs["k160"]["summary"]["total_count"] - rs["k144"]["summary"]["total_count"]
        flat[name + "_contrast_error"] = flat[name + "_k160_wall_delta"] - flat[name + "_k144_wall_delta"]
    return dict(runs=runs, scores=scores, metrics=flat, decisions=decisions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "prior", "control"):
        p.add_argument(name, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--score", nargs=2, type=Path, metavar=("PREDICTION", "TARGET"))
    p.add_argument("--opposite", type=Path, help="calibrate from opposite C/D/E/F partition")
    p.add_argument("--gate-sweep", action="store_true", help="vary only gate 99 of the opposite controls")
    p.add_argument("--baseline", type=Path, help="opposite predictions to compare when scoring gate sensitivity")
    args = p.parse_args()
    if args.gate_sweep and args.opposite is None:
        p.error("--gate-sweep requires --opposite")
    if args.baseline and not args.score:
        p.error("--baseline requires scoring")
    prior = json.loads(args.prior.read_text())
    if args.score:
        if args.opposite:
            p.error("supply --opposite during preparation and prediction, before scoring")
        runs, observed = (json.loads(path.read_text()) for path in args.score)
        result = score(runs, prior, observed)
        if args.baseline:
            baseline = json.loads(args.baseline.read_text())["both"]
            base = profiles(json.loads(args.control.read_text()))["same"]
            result["responses"] = responses(runs, baseline, base)
            for name, entry in result["responses"].items():
                result["metrics"][name + "_feedback"] = entry["feedback"]
                result["metrics"][name + "_wall_change"] = entry["changes"]["total_count"]
    else:
        other = json.loads(args.opposite.read_text()) if args.opposite else None
        result = predict(args.build, prior, json.loads(args.control.read_text()), args.prepare, other,
                         args.gate_sweep)
    if not args.prepare:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
