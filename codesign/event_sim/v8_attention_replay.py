"""Reprice frozen V8 decode forecasts against validated staged console scores."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

from .v8_tick_workload import AttentionFoldSlope, decode_kv_length


def read_score(path):
    score = json.loads(path.read_text())
    capture, = (entry for entry in score["captures"].values() if "phases" in entry["result"])
    result = capture["result"]
    if not result["physical"] or score["hz"] != 46_875_000:
        raise ValueError("expected a validated physical Count receipt")
    prompt = int(next(field[7:] for field in result["terminal"].split(",")
                      if field.startswith("prompt=")))
    steps = []
    for i, (step, phase) in enumerate(zip(score["steps"], result["phases"][2:], strict=True), 1):
        op = phase["operators"]["attention"]
        steps.append(dict(step, kv_length=decode_kv_length(prompt, i),
                          attention_outside_count=op["wall"] - op["reader"]))
    return score["hz"], steps


def compare_attention(steps, model, hz):
    """Remove each run's first-step intercept to test context scaling only."""
    ref = steps[0]
    rows = []
    for step in steps:
        live = step["kv_length"]
        pred = model.delta_ticks(live, ref["kv_length"]) / hz
        actual = (step["attention_outside_count"] - ref["attention_outside_count"]) / hz
        rows.append(dict(kv_length=live, input=step["input"], output=step["output"],
                         predicted_delta_s=pred, observed_delta_s=actual,
                         residual_s=actual - pred))
    return rows


def reconcile(directory):
    forecast_path = directory / "staged-resident-frequency" / "generalization.json"
    forecast = json.loads(forecast_path.read_text())["cases"]["b10"]
    scores = {
        "TB10": directory / "staged-resident-b10" / "b10" / "SIM-SCORE.json",
        "TBF0": directory / "staged-resident-b10" / "b10-frequency" / "SIM-SCORE.json",
    }
    hz, calibration = read_score(scores["TBF0"])
    first, last = calibration[0], calibration[-1]
    media_keys = ("sd_calls", "sd_bytes", "pi_calls", "pi_bytes")
    if any(first[key] != last[key] for key in media_keys):
        raise ValueError("attention calibration endpoints have unmatched media")
    model = AttentionFoldSlope(first["kv_length"], last["kv_length"],
                               last["attention_outside_count"] - first["attention_outside_count"],
                               str(scores["TBF0"]))
    b18_scores = {
        tag: directory / folder / "score.json"
        for tag, folder in (("TBM3", "staged-three"), ("TBRH", "staged-resident"),
                            ("TBRQ", "staged-resident-attention"),
                            ("TBRX", "staged-resident-expert"), ("TBRF", "staged-resident-frequency"))
    }
    # Frozen wall used the mean of the TBRQ decode decisions as its base.
    _, b18_reference = read_score(b18_scores["TBRQ"])
    reference_live = mean(step["kv_length"] for step in b18_reference)
    b10 = {}
    for tag, policy in (("TB10", "TBRX"), ("TBF0", "TBRF")):
        _, steps = read_score(scores[tag])
        rows = compare_attention(steps, model, hz)
        frozen = forecast["policies"][policy]["steps"]
        for row, step, old in zip(rows, steps, frozen, strict=True):
            if any(step[key] != old[key] for key in ("input", "output", *media_keys)):
                raise ValueError("unmatched score and frozen forecast")
            correction = model.delta_ticks(step["kv_length"], reference_live) / hz
            row.update(wall_s=step["wall_s"], frozen_s=old["estimated_s"],
                       revised_s=old["estimated_s"] + correction,
                       frozen_residual_s=step["wall_s"] - old["estimated_s"],
                       revised_residual_s=step["wall_s"] - old["estimated_s"] - correction,
                       check=("other_policy" if tag == "TB10" else
                              "fit_endpoint" if step["kv_length"] in (model.first_live, model.last_live)
                              else "interpolation"))
        b10[tag] = rows
    b18 = {}
    for tag, path in b18_scores.items():
        _, steps = read_score(path)
        rows = compare_attention(steps, model, hz)
        for row in rows:
            if row is rows[0]:
                row["check"] = "local_reference"
            else:
                row["check"] = ("below_calibration_range" if row["kv_length"] < model.first_live
                                else "other_prompt_overlap")
        b18[tag] = rows
    return dict(author="tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d",
                forecast=str(forecast_path), fit=asdict(model), reference_live=reference_live,
                hz=hz, b10=b10, b18=b18)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score_directory", type=Path)
    print(json.dumps(reconcile(parser.parse_args().score_directory.resolve()), indent=2))
