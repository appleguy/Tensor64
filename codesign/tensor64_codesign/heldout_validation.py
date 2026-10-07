"""Strict held-out physical validation for Tensor64 schedule predictions.

The validator intentionally rebuilds the calibration from its original normalized
input records and then recomputes the prediction before comparing against held-out
physical runs. This prevents a validation artifact from silently joining the wrong
plan/calibration/prediction chain or reusing a run that participated in fitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .calibration import (
    CalibrationError,
    build_cost_calibration,
    validate_cost_calibration,
)
from .chakra_plan import validate_chakra_plan
from .heldout_cases import HeldoutCaseError, match_plan_to_heldout_case
from .ids import stable_id
from .manifests import load_json
from .perfetto import (
    PerfettoError,
    _physical_intervals,
    _plan_lineage,
    _prediction_intervals,
)
from .scheduler import SchedulerError, predict_plan


FREEZE_KIND = "tensor64_heldout_prediction_freeze"
FREEZE_SCHEMA_VERSION = 1
VALIDATION_KIND = "tensor64_heldout_physical_validation"
VALIDATION_SCHEMA_VERSION = 1


class HeldoutValidationError(ValueError):
    """Raised when evidence is not a valid held-out physical comparison."""


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise HeldoutValidationError(
                    f"invalid normalized JSONL at line {line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise HeldoutValidationError(
                    f"normalized JSONL line {line_number} must contain an object"
                )
            rows.append(row)
    return rows


def _stable_run_ids(records: Iterable[dict[str, Any]], *, label: str) -> set[str]:
    run_ids: set[str] = set()
    for record in records:
        run_id = record.get("run_id")
        if run_id is None:
            continue
        if not isinstance(run_id, str) or not run_id.startswith("t64:run:v1:"):
            raise HeldoutValidationError(f"{label} contains an invalid run_id")
        run_ids.add(run_id)
    return run_ids


def _integer_bound_group(value: Any, field: str) -> dict[str, int]:
    if not isinstance(value, dict):
        raise HeldoutValidationError(f"{field} must be an object")
    output: dict[str, int] = {}
    for key in ("lower", "estimate", "upper"):
        item = value.get(key)
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise HeldoutValidationError(f"{field}.{key} must be a non-negative integer")
        output[key] = item
    if not output["lower"] <= output["estimate"] <= output["upper"]:
        raise HeldoutValidationError(f"{field} bounds are unordered")
    return output


def _percentage(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        raise HeldoutValidationError("cannot compute percentage against non-positive wall time")
    return round(numerator * 100.0 / denominator, 6)


def _interval_relation(
    predicted: dict[str, int],
    observed_estimate: int,
    observed_uncertainty: int | None,
) -> str:
    if observed_uncertainty is None:
        if observed_estimate < predicted["lower"]:
            return "observed_faster_than_prediction_lower"
        if observed_estimate > predicted["upper"]:
            return "observed_slower_than_prediction_upper"
        return "observed_point_inside_prediction_interval"

    observed_lower = max(0, observed_estimate - observed_uncertainty)
    observed_upper = observed_estimate + observed_uncertainty
    if observed_upper < predicted["lower"]:
        return "observed_interval_faster_than_prediction_lower"
    if observed_lower > predicted["upper"]:
        return "observed_interval_slower_than_prediction_upper"
    if (
        observed_lower >= predicted["lower"]
        and observed_upper <= predicted["upper"]
    ):
        return "observed_interval_inside_prediction_interval"
    return "observed_and_prediction_intervals_overlap"


def _boundary_uncertainty(intervals: list[dict[str, Any]]) -> int | None:
    first_tick = min(row["start"] for row in intervals)
    last_tick = max(row["end"] for row in intervals)
    first = [row for row in intervals if row["start"] == first_tick]
    last = [row for row in intervals if row["end"] == last_tick]
    if any(row["uncertainty_ticks"] is None for row in (*first, *last)):
        return None
    return max(row["uncertainty_ticks"] for row in first) + max(
        row["uncertainty_ticks"] for row in last
    )


def _validate_dependency_order(
    plan: dict[str, Any], observed_by_node: dict[str, dict[str, Any]]
) -> None:
    for node in plan["nodes"]:
        target = observed_by_node[node["plan_node_id"]]
        for dependency in (*node.get("data_deps", []), *node.get("ctrl_deps", [])):
            predecessor = observed_by_node[dependency]
            if predecessor["end"] > target["start"]:
                raise HeldoutValidationError(
                    f"physical run violates dependency {dependency} -> {node['plan_node_id']}"
                )


def _validate_artifact_chain(
    plan: dict[str, Any],
    prediction: dict[str, Any],
    calibration: dict[str, Any],
    calibration_records: list[dict[str, Any]],
) -> tuple[
    dict[str, str],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    try:
        validate_chakra_plan(plan)
        rebuilt = build_cost_calibration(plan=plan, records=calibration_records)
        if rebuilt != calibration:
            raise HeldoutValidationError(
                "calibration artifact does not reproduce from the supplied fit records"
            )
        validate_cost_calibration(calibration, plan=plan)
        recomputed_prediction = predict_plan(plan, calibration)
        if recomputed_prediction != prediction:
            raise HeldoutValidationError(
                "prediction artifact does not reproduce from the supplied plan and calibration"
            )
        lineage = _plan_lineage(plan, prediction)
        predicted, predicted_by_node = _prediction_intervals(plan, prediction)
    except (CalibrationError, SchedulerError, PerfettoError, ValueError) as exc:
        if isinstance(exc, HeldoutValidationError):
            raise
        raise HeldoutValidationError(str(exc)) from exc
    return lineage, predicted, predicted_by_node


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_heldout_freeze(
    *,
    case_set: dict[str, Any],
    plan: dict[str, Any],
    prediction: dict[str, Any],
    calibration: dict[str, Any],
    calibration_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Bind one preregistered case to its exact final prediction chain."""
    try:
        heldout_case = match_plan_to_heldout_case(case_set, plan)
    except HeldoutCaseError as exc:
        raise HeldoutValidationError(str(exc)) from exc
    lineage, _predicted, _predicted_by_node = _validate_artifact_chain(
        plan, prediction, calibration, calibration_records
    )
    calibration_run_ids = sorted(
        _stable_run_ids(calibration_records, label="calibration input")
    )
    fingerprints = {
        "case_set_sha256": _canonical_sha256(case_set),
        "plan_sha256": _canonical_sha256(plan),
        "prediction_sha256": _canonical_sha256(prediction),
        "calibration_sha256": _canonical_sha256(calibration),
        "calibration_records_sha256": _canonical_sha256(calibration_records),
    }
    freeze_id = stable_id(
        "heldout_freeze",
        case_set["case_set_id"],
        heldout_case["case_id"],
        plan["plan_id"],
        prediction["prediction_id"],
        fingerprints,
        calibration_run_ids,
    )
    return {
        "artifact_kind": FREEZE_KIND,
        "schema_version": FREEZE_SCHEMA_VERSION,
        "freeze_id": freeze_id,
        "case_set_id": case_set["case_set_id"],
        "case_id": heldout_case["case_id"],
        "schedule_structure_sha256": heldout_case["schedule_structure"]["sha256"],
        "plan_id": plan["plan_id"],
        "prediction_id": prediction["prediction_id"],
        "candidate_id": lineage["candidate_id"],
        "hardware_profile_id": lineage["hardware_profile_id"],
        "calibration_revision": lineage["calibration_revision"],
        "clock_domain": prediction["clock_domain"],
        "ticks_per_second": prediction["ticks_per_second"],
        "prediction_chain_fingerprints": fingerprints,
        "calibration_input": {
            "record_count": len(calibration_records),
            "run_ids": calibration_run_ids,
        },
        "freeze_contract": {
            "calibration_rebuilt_from_supplied_fit_records": True,
            "prediction_recomputed_from_supplied_calibration": True,
            "contains_heldout_observations": False,
            "preregistered_case_set_verified": True,
            "schedule_structure_matches_preregistered_case": True,
            "stage": "pre_observation_prediction_chain",
        },
    }


def validate_heldout_freeze(
    freeze: dict[str, Any],
    *,
    case_set: dict[str, Any],
    plan: dict[str, Any],
    prediction: dict[str, Any],
    calibration: dict[str, Any],
    calibration_records: list[dict[str, Any]],
) -> None:
    expected = build_heldout_freeze(
        case_set=case_set,
        plan=plan,
        prediction=prediction,
        calibration=calibration,
        calibration_records=calibration_records,
    )
    if freeze != expected:
        raise HeldoutValidationError(
            "held-out freeze does not exactly bind the supplied pre-observation "
            "prediction chain"
        )


def build_heldout_validation(
    *,
    case_set: dict[str, Any],
    plan: dict[str, Any],
    prediction: dict[str, Any],
    calibration: dict[str, Any],
    calibration_records: list[dict[str, Any]],
    heldout_freeze: dict[str, Any],
    heldout_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare a frozen preregistered prediction chain with physical runs."""
    validate_heldout_freeze(
        heldout_freeze,
        case_set=case_set,
        plan=plan,
        prediction=prediction,
        calibration=calibration,
        calibration_records=calibration_records,
    )
    lineage, _predicted, predicted_by_node = _validate_artifact_chain(
        plan, prediction, calibration, calibration_records
    )

    for record in heldout_records:
        raw = record.get("raw_fields", {})
        has_node = record.get("plan_node_id") is not None or (
            isinstance(raw, dict) and raw.get("plan_node_id") is not None
        )
        if has_node and record.get("source_kind") != "physical":
            raise HeldoutValidationError(
                "held-out schedule records with plan_node_id must be physical"
            )

    try:
        observed_runs, observation_counts = _physical_intervals(
            plan, prediction, lineage, heldout_records
        )
    except PerfettoError as exc:
        raise HeldoutValidationError(str(exc)) from exc

    physical_runs = {
        run_id: [
            row for row in rows if row["record"].get("source_kind") == "physical"
        ]
        for run_id, rows in observed_runs.items()
    }
    physical_runs = {run_id: rows for run_id, rows in physical_runs.items() if rows}
    if not physical_runs:
        raise HeldoutValidationError("no plan-bound physical held-out runs were supplied")

    calibration_run_ids = _stable_run_ids(
        calibration_records, label="calibration input"
    )
    overlap = sorted(calibration_run_ids & set(physical_runs))
    if overlap:
        raise HeldoutValidationError(
            "held-out run_id leakage into calibration input: " + ", ".join(overlap)
        )

    expected_nodes = set(predicted_by_node)
    prediction_wall = _integer_bound_group(
        prediction.get("wall_time_ticks"), "prediction wall_time_ticks"
    )
    prediction_hz = prediction.get("ticks_per_second")
    if (
        not isinstance(prediction_hz, int)
        or isinstance(prediction_hz, bool)
        or prediction_hz <= 0
    ):
        raise HeldoutValidationError("prediction ticks_per_second is invalid")

    contention_status = prediction.get("schedule_model", {}).get(
        "contention_calibration_status", "unknown"
    )
    comparison_eligible = contention_status == "physical_validated"
    validations: list[dict[str, Any]] = []

    for run_id, intervals in sorted(physical_runs.items()):
        observed_by_node = {row["node_id"]: row for row in intervals}
        if set(observed_by_node) != expected_nodes:
            missing = sorted(expected_nodes - set(observed_by_node))
            raise HeldoutValidationError(
                f"physical run {run_id} does not cover every plan node; "
                f"missing={missing[:3]}"
            )
        if any(row["capture_state"] != "complete" for row in intervals):
            raise HeldoutValidationError(
                f"physical run {run_id} contains a non-complete capture"
            )

        rates = {row["ticks_per_second"] for row in intervals}
        if rates != {prediction_hz}:
            raise HeldoutValidationError(
                f"physical run {run_id} tick rate does not match prediction calibration"
            )

        _validate_dependency_order(plan, observed_by_node)

        physical_start = min(row["start"] for row in intervals)
        physical_end = max(row["end"] for row in intervals)
        terminal_node_id = plan.get("terminal_node_id")
        if terminal_node_id is not None:
            terminal = observed_by_node[terminal_node_id]
            if terminal["end"] != physical_end:
                raise HeldoutValidationError(
                    f"physical run {run_id} terminal node does not end the measured schedule"
                )

        physical_wall = physical_end - physical_start
        wall_uncertainty = _boundary_uncertainty(intervals)
        residual = physical_wall - prediction_wall["estimate"]

        node_rows: list[dict[str, Any]] = []
        for node in plan["nodes"]:
            node_id = node["plan_node_id"]
            observed = observed_by_node[node_id]
            predicted = predicted_by_node[node_id]["prediction_row"]
            duration_bounds = _integer_bound_group(
                predicted.get("duration_ticks"), f"{node_id} duration_ticks"
            )
            start_bounds = _integer_bound_group(
                predicted.get("start_ticks"), f"{node_id} start_ticks"
            )
            observed_duration = observed["duration"]
            observed_start = observed["start"] - physical_start
            duration_residual = observed_duration - duration_bounds["estimate"]
            node_rows.append(
                {
                    "plan_node_id": node_id,
                    "event_kind": node["event_kind"],
                    "resource_id": node["resource_id"],
                    "predicted_duration_ticks": duration_bounds,
                    "observed_duration_ticks": observed_duration,
                    "observed_uncertainty_ticks": observed["uncertainty_ticks"],
                    "duration_interval_relation": _interval_relation(
                        duration_bounds,
                        observed_duration,
                        observed["uncertainty_ticks"],
                    ),
                    "duration_residual_ticks_observed_minus_prediction": duration_residual,
                    "duration_absolute_percentage_error": _percentage(
                        abs(duration_residual), observed_duration
                    ),
                    "predicted_start_ticks": start_bounds,
                    "observed_start_ticks_from_run_origin": observed_start,
                    "start_residual_ticks_observed_minus_prediction": (
                        observed_start - start_bounds["estimate"]
                    ),
                }
            )

        validations.append(
            {
                "validation_id": stable_id(
                    "heldout_validation", prediction["prediction_id"], run_id
                ),
                "run_id": run_id,
                "status": (
                    "heldout_physical_complete_contention_validated"
                    if comparison_eligible
                    else "heldout_physical_complete_contention_model_partial"
                ),
                "fit_leakage_check": {
                    "status": "disjoint",
                    "calibration_input_run_count": len(calibration_run_ids),
                    "overlap_run_ids": [],
                },
                "domain_status": {
                    "primitive_feature_domain": "in_domain_by_prediction_construction",
                    "contention_calibration_status": contention_status,
                    "candidate_ranking_eligible": comparison_eligible,
                },
                "predicted_wall_time_ticks": prediction_wall,
                "observed_wall_time_ticks": physical_wall,
                "observed_wall_uncertainty_ticks": wall_uncertainty,
                "wall_interval_relation": _interval_relation(
                    prediction_wall, physical_wall, wall_uncertainty
                ),
                "wall_residual_ticks_observed_minus_prediction": residual,
                "wall_absolute_percentage_error": _percentage(
                    abs(residual), physical_wall
                ),
                "node_count": len(node_rows),
                "nodes": node_rows,
            }
        )

    wall_apes = [row["wall_absolute_percentage_error"] for row in validations]
    point_coverage = sum(
        row["predicted_wall_time_ticks"]["lower"]
        <= row["observed_wall_time_ticks"]
        <= row["predicted_wall_time_ticks"]["upper"]
        for row in validations
    )
    return {
        "artifact_kind": VALIDATION_KIND,
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "plan_id": plan["plan_id"],
        "prediction_id": prediction["prediction_id"],
        "candidate_id": lineage["candidate_id"],
        "hardware_profile_id": lineage["hardware_profile_id"],
        "calibration_revision": lineage["calibration_revision"],
        "clock_domain": prediction["clock_domain"],
        "ticks_per_second": prediction_hz,
        "case_set_id": heldout_freeze["case_set_id"],
        "case_id": heldout_freeze["case_id"],
        "heldout_freeze_id": heldout_freeze["freeze_id"],
        "heldout_contract": {
            "pre_observation_prediction_freeze_verified": True,
            "preregistered_case_set_verified": True,
            "schedule_structure_matches_preregistered_case": True,
            "calibration_rebuilt_from_supplied_fit_records": True,
            "prediction_recomputed_from_supplied_calibration": True,
            "physical_run_ids_disjoint_from_calibration_input": True,
            "physical_wall_time_never_used_for_fitting": True,
        },
        "observation_counts": observation_counts,
        "summary": {
            "physical_run_count": len(validations),
            "prediction_interval_point_coverage_count": point_coverage,
            "prediction_interval_point_coverage_fraction": round(
                point_coverage / len(validations), 6
            ),
            "mean_wall_absolute_percentage_error": round(
                sum(wall_apes) / len(wall_apes), 6
            ),
            "max_wall_absolute_percentage_error": max(wall_apes),
            "candidate_ranking_eligible": comparison_eligible,
        },
        "validations": validations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-set",
        required=True,
        help="preregistered held-out composed case-set JSON",
    )
    parser.add_argument("--plan", required=True, help="Tensor64 Chakra plan JSON")
    parser.add_argument("--prediction", required=True, help="scheduler prediction JSON")
    parser.add_argument("--calibration", required=True, help="physical cost calibration JSON")
    parser.add_argument(
        "--fit-records",
        required=True,
        help="the exact normalized JSONL used to construct the calibration",
    )
    parser.add_argument(
        "--freeze",
        required=True,
        help="pre-observation held-out prediction freeze JSON",
    )
    parser.add_argument(
        "--heldout-records",
        required=True,
        help="normalized plan-bound physical measurement JSONL excluded from fitting",
    )
    parser.add_argument("--output", required=True, help="held-out validation JSON output")
    args = parser.parse_args(argv)

    artifact = build_heldout_validation(
        case_set=load_json(args.case_set),
        plan=load_json(args.plan),
        prediction=load_json(args.prediction),
        calibration=load_json(args.calibration),
        calibration_records=_load_jsonl(args.fit_records),
        heldout_freeze=load_json(args.freeze),
        heldout_records=_load_jsonl(args.heldout_records),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "artifact_kind": artifact["artifact_kind"],
                "candidate_id": artifact["candidate_id"],
                "physical_run_count": artifact["summary"]["physical_run_count"],
                "mean_wall_absolute_percentage_error": artifact["summary"][
                    "mean_wall_absolute_percentage_error"
                ],
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
