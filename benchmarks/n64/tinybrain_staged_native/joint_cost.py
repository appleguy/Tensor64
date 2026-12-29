"""Receipt-calibrated deltas for the joint residency replay."""
import argparse
import json
from pathlib import Path
from statistics import linear_regression, mean

RATE = 46_875_000


def receipt(score):
    return next(iter(score["captures"].values()))["result"]


def phase_anchor(phase):
    pi_ticks = phase["rail"]["pi"]
    return dict(ticks=phase["ticks"], pi_ticks=pi_ticks, pi_bytes=phase["pi_bytes"],
                sd_ticks=phase["rail"]["sd"], sd_bytes=phase["sd_bytes"])


def replay(candidate, reference, calibration):
    """Rebase matched model deltas on an observed reference, keeping integer Count ticks."""
    rows = []
    fixed_ticks = calibration["added_decision_ticks"]
    for trial, control, anchor in zip(candidate["phases"], reference["phases"],
                                      calibration["anchors"], strict=True):
        if trial["phase"] != control["phase"]:
            raise ValueError("phase order differs")
        model_delta = trial["ticks"] - control["ticks"]
        extra = fixed_ticks if trial["phase"] > 1 and trial["replacements"] else 0
        rows.append(dict(phase=trial["phase"], model_delta_ticks=model_delta,
                         calibration_ticks=extra, ticks=anchor["ticks"] + model_delta + extra,
                         reference_pi_ticks=anchor["pi_ticks"]))
    total = calibration["reference_total_ticks"] + sum(
        row["model_delta_ticks"] + row["calibration_ticks"] for row in rows)
    return dict(phases=rows, total_ticks=total,
                delta_ticks=total - calibration["reference_total_ticks"])


def calibrate(pair, model, reference, *, fit_equal_sd):
    if not pair["matched"]:
        raise ValueError("calibration requires matched demand and PI traffic")
    baseline = receipt(pair[reference])
    early = receipt(pair["early"])
    anchors = [phase_anchor(phase) for phase in baseline["phases"][1:]]
    rows = []
    for base, actual, trial, control in zip(baseline["phases"][2:], early["phases"][2:],
                                            model["early"]["phases"][1:],
                                            model[reference]["phases"][1:], strict=True):
        groups = trial["replacements"]
        if groups != actual["fill"]["groups"] or trial["phase"] != actual["i"]:
            raise ValueError("replacement count differs from the forecast")
        observed = actual["ticks"] - base["ticks"]
        predicted = trial["ticks"] - control["ticks"]
        rows.append(dict(phase=actual["i"], groups=groups, observed_ticks=observed,
                         model_ticks=predicted, residual_ticks=observed - predicted,
                         sd_bytes_delta=actual["sd_bytes"] - base["sd_bytes"]))
    sample = [r for r in rows if not fit_equal_sd or r["sd_bytes_delta"] == 0]
    groups = [r["groups"] for r in sample]
    residuals = [r["residual_ticks"] for r in sample]
    fit = linear_regression(groups, residuals)
    leave_one_out = [linear_regression(groups[:i] + groups[i+1:],
                                       residuals[:i] + residuals[i+1:]).slope
                     for i in range(len(groups))
                     if len(set(groups[:i] + groups[i+1:])) > 1]
    result = dict(reference=reference, reference_total_ticks=baseline["ids"]["total"],
                  observed_total_ticks=early["ids"]["total"], anchors=anchors,
                  observed_early=[phase_anchor(phase) for phase in early["phases"][1:]],
                  added_decision_ticks=round(mean(residuals)) if fit_equal_sd else 0,
                  diagnostic_fit=dict(intercept_ticks=fit.intercept, ticks_per_group=fit.slope,
                                      leave_one_out_slopes=leave_one_out,
                                      residual_range_ticks=[min(residuals), max(residuals)]),
                  observations=rows)
    result["replay"] = replay(model["early"], model[reference], result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("b10", "b18", "forecast"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    forecast = json.loads(args.forecast.read_text())
    data = {"count_hz": RATE}
    for name, reference in (("b10", "fixed"), ("b18", "serial")):
        pair = json.loads(getattr(args, name).read_text())
        data[name] = calibrate(pair, forecast[name], reference, fit_equal_sd=name == "b10")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
