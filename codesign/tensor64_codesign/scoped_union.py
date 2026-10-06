"""Validate and assemble the accepted schema-17 rev4 scoped evidence union."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

from .calibration import CalibrationError, observation_from_measurement


REV4_SCOPE_EVENTS = {
    "pi_small": {"PI_SLAB_FETCH": 54},
    "pi_large": {"PI_SLAB_FETCH": 24},
    "sp_in": {
        "SP_DMA_ACTIVATION_TO_DMEM": 42,
        "SP_DMA_WEIGHT_TO_DMEM": 42,
    },
    "sp_out": {"SP_DMA_GROUP_DOT_TO_RDRAM": 42},
    "cpu_rsp": {
        "CPU_ACTIVATION_QUANTIZATION": 9,
        "RSP_GEMV_CHUNK": 15,
        "CPU_RSP_WAIT_AND_INVALIDATE": 18,
        "CPU_AFFINE_EPILOGUE": 9,
    },
}
REV4_SCOPE_ORDER = tuple(REV4_SCOPE_EVENTS)


class ScopedUnionError(ValueError):
    """Raised when scoped physical evidence cannot form the accepted rev4 union."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ScopedUnionError(
                    f"{path}: invalid JSONL at line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ScopedUnionError(
                    f"{path}: JSONL line {line_number} must contain an object"
                )
            records.append(record)
    return records


def validate_rev4_scoped_union(
    scopes: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    expected_scopes = set(REV4_SCOPE_EVENTS)
    if set(scopes) != expected_scopes:
        raise ScopedUnionError(
            "rev4 union must contain exactly these scopes: "
            + ", ".join(REV4_SCOPE_ORDER)
        )

    union: list[dict[str, Any]] = []
    sample_ids: set[str] = set()
    run_ids: list[str] = []
    hardware_profiles: set[str] = set()
    calibration_revisions: set[str] = set()
    scope_manifest: dict[str, Any] = {}

    for scope in REV4_SCOPE_ORDER:
        records = scopes[scope]
        event_counts: Counter[str] = Counter()
        scope_run_ids: set[str] = set()
        pending_samples: list[str] = []
        for record in records:
            try:
                observation = observation_from_measurement(record)
            except CalibrationError as exc:
                raise ScopedUnionError(f"{scope}: {exc}") from exc
            pending_samples.append(observation["sample_id"])
            event_counts[observation["event_kind"]] += 1
            scope_run_ids.add(observation["run_id"])
            hardware_profiles.add(observation["hardware_profile_id"])
            calibration_revisions.add(observation["calibration_revision"])
            union.append(record)

        expected_counts = REV4_SCOPE_EVENTS[scope]
        if dict(event_counts) != expected_counts:
            raise ScopedUnionError(
                f"{scope} event counts {dict(event_counts)} do not match "
                f"expected {expected_counts}"
            )
        if len(scope_run_ids) != 1:
            raise ScopedUnionError(f"{scope} must contain exactly one run ID")
        run_id = next(iter(scope_run_ids))
        if run_id in run_ids:
            raise ScopedUnionError("rev4 scoped union must preserve five distinct run IDs")
        run_ids.append(run_id)
        for sample_id in pending_samples:
            if sample_id in sample_ids:
                raise ScopedUnionError(f"{scope}: duplicate stable sample {sample_id}")
            sample_ids.add(sample_id)
        scope_manifest[scope] = {
            "row_count": len(records),
            "event_counts": dict(event_counts),
            "run_id": run_id,
        }

    if len(set(run_ids)) != 5:
        raise ScopedUnionError("rev4 scoped union must preserve five distinct run IDs")
    if len(hardware_profiles) != 1:
        raise ScopedUnionError("rev4 scoped union must use exactly one hardware profile")
    if len(calibration_revisions) != 1:
        raise ScopedUnionError(
            "rev4 scoped union must use exactly one calibration revision"
        )
    if len(union) != 255:
        raise ScopedUnionError(f"rev4 scoped union must contain 255 rows, got {len(union)}")

    total_event_counts = Counter(
        observation_from_measurement(record)["event_kind"] for record in union
    )
    return {
        "records": union,
        "manifest": {
            "schema": "tensor64.rev4_scoped_evidence_union.v1",
            "status": "validated_complete",
            "row_count": len(union),
            "scope_order": list(REV4_SCOPE_ORDER),
            "scopes": scope_manifest,
            "run_ids": run_ids,
            "hardware_profile_id": next(iter(hardware_profiles)),
            "calibration_revision": next(iter(calibration_revisions)),
            "event_counts": dict(total_event_counts),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scope",
        action="append",
        required=True,
        metavar="NAME=JSONL",
        help="normalized scope JSONL; provide each accepted rev4 scope exactly once",
    )
    parser.add_argument("--output", required=True, help="validated union JSONL")
    parser.add_argument("--manifest", required=True, help="validated union manifest JSON")
    args = parser.parse_args(argv)

    scopes: dict[str, list[dict[str, Any]]] = {}
    scope_paths: dict[str, Path] = {}
    for item in args.scope:
        name, separator, raw_path = item.partition("=")
        if not separator or not name or not raw_path:
            parser.error("--scope must be NAME=JSONL")
        if name in scopes:
            parser.error(f"duplicate --scope {name!r}")
        path = Path(raw_path)
        scopes[name] = _read_jsonl(path)
        scope_paths[name] = path

    try:
        result = validate_rev4_scoped_union(scopes)
    except ScopedUnionError as exc:
        parser.error(str(exc))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in result["records"]),
        encoding="utf-8",
    )
    manifest = result["manifest"]
    manifest["inputs"] = {
        scope: {
            "path": str(scope_paths[scope]),
            "sha256": hashlib.sha256(scope_paths[scope].read_bytes()).hexdigest(),
        }
        for scope in REV4_SCOPE_ORDER
    }
    manifest["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output),
        "manifest": str(manifest_path),
        "row_count": manifest["row_count"],
        "hardware_profile_id": manifest["hardware_profile_id"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
