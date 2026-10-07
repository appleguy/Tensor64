"""Finalize the complete Tensor64 U11 held-out prediction freeze set.

The finalizer is intentionally all-or-nothing: every preregistered case must
have exactly one structurally matching final plan and one reproducible U10
prediction before any freeze-set artifact is returned or published.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .heldout_cases import HeldoutCaseError, match_plan_to_heldout_case
from .heldout_validation import HeldoutValidationError, build_heldout_freeze
from .ids import stable_id
from .manifests import load_json


FREEZE_SET_KIND = "tensor64_heldout_prediction_freeze_set"
FREEZE_SET_SCHEMA_VERSION = 1


class HeldoutFinalizeError(ValueError):
    """Raised when P6 cannot finalize the complete preregistered case set."""


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise HeldoutFinalizeError(
                    f"{path}:{line_number}: expected JSON object"
                )
            rows.append(value)
    return rows


def build_heldout_freeze_set(
    *,
    case_set: dict[str, Any],
    plans: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    calibration: dict[str, Any],
    calibration_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Finalize all preregistered cases against one candidate-valid calibration."""
    cases = case_set.get("cases")
    if not isinstance(cases, list) or not cases:
        raise HeldoutFinalizeError("held-out case set contains no cases")
    expected_count = case_set.get("case_count")
    if expected_count != len(cases):
        raise HeldoutFinalizeError("held-out case set case_count disagrees with cases")
    if len(plans) != expected_count:
        raise HeldoutFinalizeError(
            f"expected exactly {expected_count} final plans, got {len(plans)}"
        )
    if len(predictions) != expected_count:
        raise HeldoutFinalizeError(
            f"expected exactly {expected_count} final predictions, got {len(predictions)}"
        )

    plan_ids = [plan.get("plan_id") for plan in plans]
    if any(not isinstance(plan_id, str) or not plan_id for plan_id in plan_ids):
        raise HeldoutFinalizeError("every final plan must have a plan_id")
    if len(set(plan_ids)) != len(plan_ids):
        raise HeldoutFinalizeError("duplicate final plan_id supplied")

    prediction_by_plan: dict[str, dict[str, Any]] = {}
    prediction_ids: set[str] = set()
    for prediction in predictions:
        plan_id = prediction.get("plan_id")
        prediction_id = prediction.get("prediction_id")
        if not isinstance(plan_id, str) or not plan_id:
            raise HeldoutFinalizeError("every final prediction must have a plan_id")
        if not isinstance(prediction_id, str) or not prediction_id:
            raise HeldoutFinalizeError("every final prediction must have a prediction_id")
        if plan_id in prediction_by_plan:
            raise HeldoutFinalizeError(
                f"duplicate final prediction for plan_id {plan_id}"
            )
        if prediction_id in prediction_ids:
            raise HeldoutFinalizeError(
                f"duplicate final prediction_id {prediction_id}"
            )
        prediction_by_plan[plan_id] = prediction
        prediction_ids.add(prediction_id)

    if set(prediction_by_plan) != set(plan_ids):
        missing = sorted(set(plan_ids) - set(prediction_by_plan))
        extra = sorted(set(prediction_by_plan) - set(plan_ids))
        raise HeldoutFinalizeError(
            f"final prediction/plan coverage mismatch: missing={missing} extra={extra}"
        )

    expected_case_ids = {case.get("case_id") for case in cases}
    if any(not isinstance(case_id, str) or not case_id for case_id in expected_case_ids):
        raise HeldoutFinalizeError("held-out case set contains invalid case_id")
    if len(expected_case_ids) != expected_count:
        raise HeldoutFinalizeError("held-out case set contains duplicate case_id values")

    freezes: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    for plan in plans:
        try:
            heldout_case = match_plan_to_heldout_case(case_set, plan)
        except HeldoutCaseError as exc:
            raise HeldoutFinalizeError(str(exc)) from exc
        case_id = heldout_case["case_id"]
        if case_id in seen_case_ids:
            raise HeldoutFinalizeError(
                f"multiple final plans resolve to held-out case {case_id}"
            )
        seen_case_ids.add(case_id)
        try:
            freeze = build_heldout_freeze(
                case_set=case_set,
                plan=plan,
                prediction=prediction_by_plan[plan["plan_id"]],
                calibration=calibration,
                calibration_records=calibration_records,
            )
        except HeldoutValidationError as exc:
            raise HeldoutFinalizeError(str(exc)) from exc
        freezes.append(freeze)

    if seen_case_ids != expected_case_ids:
        missing = sorted(expected_case_ids - seen_case_ids)
        extra = sorted(seen_case_ids - expected_case_ids)
        raise HeldoutFinalizeError(
            f"final plan/case coverage mismatch: missing={missing} extra={extra}"
        )

    freezes.sort(key=lambda row: row["case_id"])
    hardware_profiles = {freeze["hardware_profile_id"] for freeze in freezes}
    calibration_revisions = {freeze["calibration_revision"] for freeze in freezes}
    clock_domains = {freeze["clock_domain"] for freeze in freezes}
    ticks_per_second = {freeze["ticks_per_second"] for freeze in freezes}
    if len(hardware_profiles) != 1:
        raise HeldoutFinalizeError(
            "all final held-out cases must use one hardware_profile_id"
        )
    if len(calibration_revisions) != 1:
        raise HeldoutFinalizeError(
            "all final held-out cases must use one calibration_revision"
        )
    if len(clock_domains) != 1 or len(ticks_per_second) != 1:
        raise HeldoutFinalizeError(
            "all final held-out cases must use one clock domain/rate"
        )

    freeze_ids = [freeze["freeze_id"] for freeze in freezes]
    freeze_set_id = stable_id(
        "heldout_freeze_set",
        case_set["case_set_id"],
        freeze_ids,
        FREEZE_SET_SCHEMA_VERSION,
    )
    return {
        "artifact_kind": FREEZE_SET_KIND,
        "schema_version": FREEZE_SET_SCHEMA_VERSION,
        "freeze_set_id": freeze_set_id,
        "case_set_id": case_set["case_set_id"],
        "case_set_sha256": _canonical_sha256(case_set),
        "case_count": expected_count,
        "freeze_count": len(freezes),
        "hardware_profile_id": next(iter(hardware_profiles)),
        "calibration_revision": next(iter(calibration_revisions)),
        "clock_domain": next(iter(clock_domains)),
        "ticks_per_second": next(iter(ticks_per_second)),
        "calibration_sha256": _canonical_sha256(calibration),
        "calibration_records_sha256": _canonical_sha256(calibration_records),
        "status": "finalized_pre_observation_ready_for_u12",
        "finalization_contract": {
            "all_preregistered_cases_present_exactly_once": True,
            "all_final_plans_match_preregistered_schedule_structure": True,
            "all_predictions_reproduced_from_shared_calibration": True,
            "single_hardware_profile_and_calibration_revision": True,
            "contains_heldout_observations": False,
            "partial_freeze_set_forbidden": True,
        },
        "freezes": freezes,
    }


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
        text=True,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-set", required=True)
    parser.add_argument(
        "--plan",
        action="append",
        required=True,
        help="final U10 Chakra plan JSON; repeat once per preregistered case",
    )
    parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        help="final U10 prediction JSON; repeat once per preregistered case",
    )
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--fit-records", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    artifact = build_heldout_freeze_set(
        case_set=load_json(args.case_set),
        plans=[load_json(path) for path in args.plan],
        predictions=[load_json(path) for path in args.prediction],
        calibration=load_json(args.calibration),
        calibration_records=_load_jsonl(args.fit_records),
    )
    output = Path(args.output)
    _atomic_write_json(output, artifact)
    print(
        json.dumps(
            {
                "artifact_kind": artifact["artifact_kind"],
                "freeze_set_id": artifact["freeze_set_id"],
                "case_set_id": artifact["case_set_id"],
                "freeze_count": artifact["freeze_count"],
                "status": artifact["status"],
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
