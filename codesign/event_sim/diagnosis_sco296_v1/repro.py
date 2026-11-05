#!/usr/bin/env python3
"""Reproduce the disclosed empty64 calibration FAIL without hardware or tuning.

Default exits 1 while the original 2% calibration criterion fails.
--verify-diagnosis exits 0 when the preserved failure and diagnosis reproduce;
that is a HOST diagnostic check, never a calibration PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from codesign.pipeline.probe_trace import stopwatch_trace
from codesign.pipeline.rsp import simulate_rsp

FREEZE = ROOT / "docs/research_notes/2026-10-29_tick_pipeline_stopwatch_predictions_v1.json"
SCORE = ROOT / "docs/research_notes/2026-10-29_tick_pipeline_score_v1.json"


def reproduce(frozen: dict, scored: dict, limit: float) -> dict:
    source = (ROOT / frozen["source"]).read_bytes()
    if hashlib.sha256(source).hexdigest() != frozen["source_sha256"]:
        raise ValueError("source no longer matches the immutable prediction")
    result = simulate_rsp(stopwatch_trace(source.decode(), tiles=frozen["tiles"]))
    predicted = result.cycles * 3 / 4
    observed = scored["physical_median_count_ticks"]
    error = 100 * (predicted - observed) / observed
    return {
        "case": frozen["case"],
        "rsp_clocks": result.cycles,
        "instructions": result.instructions,
        "dual_issues": result.dual_issues,
        "stalls": result.stalls,
        "sim_body_count_ticks": predicted,
        "physical_launch_to_halt_median_count_ticks": observed,
        "signed_error_pct": error,
        "criterion_abs_pct": limit,
        "calibration_pass": abs(error) <= limit,
    }


def verify_diagnosis(freeze: dict, score: dict) -> dict:
    by_case = {row["case"]: row for row in score["cases"]}
    results = []
    for frozen in freeze["cases"]:
        scored = by_case[frozen["case"]]
        result = reproduce(frozen, scored, freeze["scoring"]["max_case_abs_pct"])
        assert result["rsp_clocks"] == frozen["rsp_clocks"]
        assert result["instructions"] == frozen["instructions"]
        assert result["dual_issues"] == frozen["dual_issues"]
        assert result["stalls"] == frozen["stalls"]
        assert result["sim_body_count_ticks"] == frozen["count_ticks"] == scored["prediction_count_ticks"]
        assert result["signed_error_pct"] == scored["signed_error_pct"]
        assert result["calibration_pass"] == scored["pass_case_2pct"]
        results.append(result)
    assert score["verdict"] == "FAIL"
    assert [r["case"] for r in results if not r["calibration_pass"]] == ["empty_tiles64_fixture0"]
    assert freeze["launch_wait_prior_count_ticks"] == {
        "point": 0, "low": 0, "high": 4096,
        "source": "ANALYTIC unmeasured envelope retained from initial freeze",
    }
    fraction = freeze["scoring"]["max_case_abs_pct"] / 100
    bands = [((1 - fraction) * r["physical_median_count_ticks"] - r["prediction_count_ticks"],
              (1 + fraction) * r["physical_median_count_ticks"] - r["prediction_count_ticks"])
             for r in score["cases"]]
    low, high = max(b[0] for b in bands), min(b[1] for b in bands)
    assert low > high, "a universal additive correction is no longer excluded"
    return {
        "host_diagnosis_check": "PASS",
        "original_calibration_verdict": "FAIL",
        "worst_case_abs_error_pct": max(abs(r["signed_error_pct"]) for r in results),
        "all_five_frozen_points_and_scores_reproduced": True,
        "common_2pct_additive_offset_intersection": {"low": low, "high": high, "empty": True},
        "evidence": "HOST diagnostic / SIM vs disclosed historical PHYS / UNCLEAN",
    }


def verify_private_evidence(saved_score: dict) -> dict:
    """Optional exact replay; requires the original local private artifacts."""
    from codesign.pipeline.score_stopwatch import score

    assert score() == saved_score, "original 108-row private score replay differs"
    samples = [dict(field.split("=", 1) for field in line.split(",")[2:])
               for line in Path(saved_score["capture_path"]).read_text().splitlines()
               if line.startswith("T64RSP,SAMPLE,")]
    source = (ROOT / "benchmarks/n64/rsp_stopwatch_probe/rsp_stopwatch_empty.S").read_text()
    aggregates = []
    for tiles in (64, 256, 1024):
        result = simulate_rsp(stopwatch_trace(source, tiles=tiles))
        values = [int(r["ticks"]) for r in samples if int(r["variant"]) == 3 and int(r["tiles"]) == tiles]
        predicted = result.cycles * 3 / 4
        aggregates.append({
            "tiles": tiles, "n": len(values),
            "physical_median": statistics.median(values),
            "physical_min": min(values), "physical_max": max(values),
            "first_fixture": values[0], "later_fixture_median": statistics.median(values[1:]),
            "sim_body_count_ticks": predicted,
            "median_phys_minus_sim": statistics.median(values) - predicted,
        })
    recorded = json.loads(Path(__file__).with_name("evidence.json").read_text())
    assert aggregates == recorded["empty_diagnostic_aggregates"]
    return {"original_private_score_replay_equal": True,
            "original_capture_samples_validated": 108,
            "original_calibration_verdict": "FAIL",
            "empty_diagnostic_aggregates": aggregates,
            "evidence": "HOST post-hoc diagnosis / historical PHYS / UNCLEAN; not a new holdout"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-diagnosis", action="store_true")
    mode.add_argument("--verify-private-evidence", action="store_true")
    args = parser.parse_args()
    freeze, score = json.loads(FREEZE.read_text()), json.loads(SCORE.read_text())
    if args.verify_diagnosis:
        output = verify_diagnosis(freeze, score)
        status = 0
    elif args.verify_private_evidence:
        output = verify_private_evidence(score)
        status = 0
    else:
        frozen = next(r for r in freeze["cases"] if r["case"] == "empty_tiles64_fixture0")
        scored = next(r for r in score["cases"] if r["case"] == frozen["case"])
        output = reproduce(frozen, scored, freeze["scoring"]["max_case_abs_pct"])
        output["evidence"] = "SIM body vs disclosed historical PHYS launch-to-HALT / UNCLEAN"
        status = 0 if output["calibration_pass"] else 1
    print(json.dumps(output, indent=2, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
