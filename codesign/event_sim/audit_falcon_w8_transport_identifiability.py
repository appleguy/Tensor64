"""Check what the frozen Falcon transport calibration can predict before timing."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.n64.falcon_w8_sd_replay.audit_capture import verify

PLAN_SHA = "93982fefbdd0f568859f0186c62f73a98e03d7f11b61959dc29dbada68a99327"
CONTRAST_PLAN_SHA = "1521adf8ef4b997a6eb05324b4937e5202a38a7a4d6fc305b08fbc3dc051fd97"
TICK_HZ = 46_875_000
TARGET_SECONDS = 0.750
MODELS = {
    "per_command": (0,),
    "command_plus_bytes": (0, 1),
    "plus_logical_boundaries": (0, 1, 2),
    "plus_short_indicator": (0, 1, 2, 3),
}
NAMES = ("commands", "request_8192B_equivalents", "logical_read_boundaries", "short_commands")


def feature(row):
    n = row["commands"]
    named_boundaries = sum(v for k, v in row["locality"].items() if k.startswith("across_reads:"))
    if not (n > 0 and 0 < row["request_bytes"] <= n*8192
            and row["request_bytes"] % 512 == 0 and 0 <= row["short_commands"] <= n
            and named_boundaries == row["read_last"]-row["read_first"]
            and sum(row["locality"].values()) == n-1):
        raise ValueError("incoherent command counts or transition geometry")
    return n, row["request_bytes"]/8192, named_boundaries, row["short_commands"]


def design(x, h):
    inverse = np.linalg.pinv(x, rcond=1e-12)
    w = h @ inverse
    rank = int(np.linalg.matrix_rank(x))
    residual = float(np.linalg.norm(h-w@x))
    # Prediction is invariant to unidentifiable coefficient combinations only
    # when the held-out feature vector lies in the calibration row space.
    observable = residual <= 1e-9 * float(np.linalg.norm(h))
    return w, dict(rank=rank, columns=x.shape[1],
                   full_column_rank=rank == x.shape[1],
                   condition_unit_definition="1 command, 8192 requested bytes, 1 boundary, 1 short command",
                   condition_number=round(float(np.linalg.cond(x)), 6) if rank == x.shape[1] else None,
                   transport_holdout_estimable=observable,
                   holdout_projection_residual_l2=round(residual, 8),
                   holdout_weights=[round(float(z), 8) for z in w] if observable else None)


def audit(raw_plan, log=None):
    digest = hashlib.sha256(raw_plan).hexdigest()
    if digest not in (PLAN_SHA, CONTRAST_PLAN_SHA):
        raise ValueError("wrong frozen replay plan")
    plan = json.loads(raw_plan)
    base, heldout = plan["calibration_slices"], plan["heldout_slice"]
    matrix = np.array([feature(p) for p in base], dtype=float)
    target = np.array(feature(heldout), dtype=float)
    evidence = verify(log, raw_plan) if log is not None else None
    count = target[0]
    # For extra calibration use relative-to-command noise weighting; retain
    # the exact original audit semantics for the legacy cohort.
    scale = matrix[:, 0] if digest == CONTRAST_PLAN_SHA else np.ones(len(matrix))
    results = {}
    for model, cols in MODELS.items():
        x, h = matrix[:, cols], target[list(cols)]
        fit_rows = x / scale[:, None]
        fit_weights, item = design(fit_rows, h)
        w = fit_weights / scale
        if digest == CONTRAST_PLAN_SHA:
            item["condition_unit_definition"] += "; each calibration row divided by its command count"
            if item["transport_holdout_estimable"]:
                item["holdout_weights"] = [round(float(v), 8) for v in w]
        item["features"] = [NAMES[i] for i in cols]
        if item["transport_holdout_estimable"]:
            # Worst signed slice errors of bound epsilon*time[i], evaluated
            # around proportional-to-command timing, not hardware jitter.
            item["relative_prediction_error_bound_multiplier"] = round(float(abs(w) @ matrix[:, 0] / count), 8)
            if evidence:
                arm = evidence["parts"]
                for metric in ("raw_ticks", "wrapper_ticks"):
                    y = np.array([r[metric] for r in arm[:-1]])
                    predicted = float(w @ y)
                    actual = arm[-1][metric]
                    coefs = np.linalg.lstsq(fit_rows, y / scale, rcond=1e-12)[0]
                    item[metric] = dict(calibration_only_prediction_ticks=round(predicted, 6),
                                        actual_heldout_ticks=actual,
                                        relative_error_vs_heldout=round((predicted-actual)/actual, 8),
                                        negative_fit_coefficients=[NAMES[i] for i,v in zip(cols,coefs,strict=True)
                                                                   if v < 0])
        results[model] = item
    return dict(plan_sha256=digest, calibration_features=matrix.tolist(), holdout_features=target.tolist(),
                feature_names=NAMES, models=results,
                calibration_exact_short_count_alias=(
                    "24 * short = 32 * (commands - requested_bytes/8192) - 9 * boundaries"),
                short_count_alias_holds_calibration=bool(
                    np.all(24*matrix[:,3] == 32*(matrix[:,0]-matrix[:,1])-9*matrix[:,2])),
                alias_implied_holdout_short_count=(32*(target[0]-target[1])-9*target[2])/24,
                transport_only_scenario=dict(target_ms=1000*TARGET_SECONDS,
                                              total_nominal_tick_budget=int(TICK_HZ*TARGET_SECONDS),
                                              min_decimal_MB_per_s=heldout["request_bytes"]/1e6/TARGET_SECONDS,
                                              max_average_us_per_command=1e6*TARGET_SECONDS/count),
                captured_log_parsed=evidence is not None,
                physical_provenance_verified=False, decoder_cadence_verified=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=Path)
    cli.add_argument("--log", type=Path)
    a = cli.parse_args()
    print(json.dumps(audit(a.plan.read_bytes(), a.log.read_text() if a.log else None), sort_keys=True, indent=2))
