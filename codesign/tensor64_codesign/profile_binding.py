"""Bind a physical resource template to one complete runtime capture."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Iterable

from .evidence import _effective_hardware_profile_id
from .manifests import load_json, validate_resource_manifest


class ProfileBindingError(ValueError):
    """Raised when a capture cannot safely bind a physical resource profile."""


def _require_stable_id(value: Any, kind: str, field: str) -> str:
    prefix = f"t64:{kind}:v1:"
    suffix = value[len(prefix):] if isinstance(value, str) else ""
    if (
        not isinstance(value, str)
        or not value.startswith(prefix)
        or len(suffix) != 24
        or any(char not in "0123456789abcdef" for char in suffix)
    ):
        raise ProfileBindingError(f"{field} must be a stable {kind} ID")
    return value


def load_measurements_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load normalized measurement records with line-specific diagnostics."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ProfileBindingError(
                    f"{path}:{line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(value, dict):
                raise ProfileBindingError(
                    f"{path}:{line_number}: measurement must be an object"
                )
            records.append(value)
    return records


def bind_resource_manifest(
    template: dict[str, Any],
    records: Iterable[dict[str, Any]],
    *,
    run_id: str,
) -> dict[str, Any]:
    """Return a resource manifest bound only to the named complete physical run.

    The template still owns architecture capacities. Runtime PI/RDRAM registers,
    CPU identity, Count provenance, and the effective profile ID come from the
    selected normalized physical measurements. No timing values are inserted.
    """
    validate_resource_manifest(template)
    _require_stable_id(run_id, "run", "run_id")
    hardware = template["hardware_profile"]
    if hardware["profile_kind"] != "physical":
        raise ProfileBindingError("only a physical resource template can be bound")
    if hardware["provenance"]["status"] != "template_requires_runtime_capture":
        raise ProfileBindingError(
            "input profile must be an unbound runtime-capture template"
        )
    base_profile_id = _require_stable_id(
        hardware["hardware_profile_id"], "hardware_profile", "hardware_profile_id"
    )
    calibration_revision = _require_stable_id(
        hardware["calibration_revision"],
        "calibration_revision",
        "calibration_revision",
    )

    selected = [record for record in records if record.get("run_id") == run_id]
    if not selected:
        raise ProfileBindingError(f"run_id {run_id!r} has no measurement records")

    expected_profile_id: str | None = None
    expected_dimensions: dict[str, Any] | None = None
    expected_provenance: dict[str, Any] | None = None
    for index, record in enumerate(selected):
        context = f"run {run_id} record {index}"
        if record.get("record_type") != "tensor64.measurement":
            raise ProfileBindingError(f"{context} is not a normalized measurement")
        if record.get("source_kind") != "physical":
            raise ProfileBindingError(f"{context} is not physical-console evidence")
        if record.get("calibration_revision") != calibration_revision:
            raise ProfileBindingError(
                f"{context} calibration_revision does not match the resource template"
            )

        provenance = record.get("capture_provenance")
        if not isinstance(provenance, dict):
            raise ProfileBindingError(f"{context} lacks capture provenance")
        if provenance.get("capture_state") != "complete":
            raise ProfileBindingError(f"{context} belongs to a non-complete capture")
        if provenance.get("profile_manifest_hardware_profile_id") != base_profile_id:
            raise ProfileBindingError(
                f"{context} was normalized from a different resource template"
            )
        if provenance.get("calibration_status") != "template_requires_runtime_capture":
            raise ProfileBindingError(
                f"{context} was not normalized from the expected unbound template"
            )

        raw_fields = record.get("raw_fields")
        if not isinstance(raw_fields, dict):
            raise ProfileBindingError(f"{context} lacks raw runtime fields")
        if raw_fields.get("hardware_profile_capture") != "runtime_registers_v2":
            raise ProfileBindingError(
                f"{context} requires a runtime_registers_v2 hardware capture"
            )
        effective_id, dimensions = _effective_hardware_profile_id(
            template, raw_fields, source_kind="physical"
        )
        if dimensions.get("profile_binding_status") != "runtime_captured":
            raise ProfileBindingError(f"{context} lacks complete runtime PI/RDRAM registers")
        if set(dimensions.get("pi_register_overrides", {})) != {
            "lat", "pwd", "pgs", "rls"
        }:
            raise ProfileBindingError(f"{context} has incomplete runtime PI registers")
        if set(dimensions.get("rdram_register_overrides", {})) != {
            "mode", "config", "select", "refresh", "latency"
        }:
            raise ProfileBindingError(f"{context} has incomplete runtime RDRAM registers")
        if set(dimensions.get("cpu_identity", {})) != {"cp0_prid", "cp1_fcr0"}:
            raise ProfileBindingError(f"{context} has incomplete CPU identity")
        count_provenance = dimensions.get("count_clock_provenance", {})
        if set(count_provenance) != {
            "clock_domain", "rate_source", "nominal_ticks_per_second",
            "calibration_id",
        }:
            raise ProfileBindingError(f"{context} has incomplete Count provenance")

        if record.get("hardware_profile_id") != effective_id:
            raise ProfileBindingError(
                f"{context} hardware_profile_id fails runtime identity verification"
            )
        if expected_profile_id is None:
            expected_profile_id = effective_id
            expected_dimensions = dimensions
            expected_provenance = provenance
        elif (
            effective_id != expected_profile_id
            or dimensions != expected_dimensions
        ):
            raise ProfileBindingError(
                f"{context} disagrees with the other runtime profile records"
            )
        for field in ("capture_fingerprint_sha256", "telemetry_text_sha256"):
            if provenance.get(field) != expected_provenance.get(field):
                raise ProfileBindingError(
                    f"{context} disagrees on {field} within the selected run"
                )

    assert expected_profile_id is not None
    assert expected_dimensions is not None
    assert expected_provenance is not None
    bound = copy.deepcopy(template)
    bound_hardware = bound["hardware_profile"]
    bound_hardware["hardware_profile_id"] = expected_profile_id
    bound_hardware["provenance"]["status"] = "runtime_captured"
    bound_hardware["provenance"]["notes"] = (
        f"Bound from complete physical run {run_id}; architecture capacities "
        "remain from the resource template. Count rate provenance is retained "
        "as captured and is not assumed calibrated."
    )
    pi_profile = bound_hardware["pi_profile"]
    pi_profile["registers"] = copy.deepcopy(
        expected_dimensions["pi_register_overrides"]
    )
    pi_profile["status"] = "runtime_captured"
    rdram_profile = bound_hardware["rdram_profile"]
    rdram_profile["registers"] = copy.deepcopy(
        expected_dimensions["rdram_register_overrides"]
    )
    rdram_profile["status"] = "runtime_captured"
    bound_hardware["provenance"]["capture"] = {
        "run_id": run_id,
        "capture_state": "complete",
        "source_kind": "physical",
        "record_count": len(selected),
        "capture_fingerprint_sha256": expected_provenance[
            "capture_fingerprint_sha256"
        ],
        "telemetry_text_sha256": expected_provenance["telemetry_text_sha256"],
        "cpu_identity": copy.deepcopy(expected_dimensions["cpu_identity"]),
        "count_clock_provenance": copy.deepcopy(
            expected_dimensions["count_clock_provenance"]
        ),
    }
    validate_resource_manifest(bound)
    return bound


def bind_resource_manifest_file(
    template_path: str | Path,
    measurements_path: str | Path,
    output_path: str | Path,
    *,
    run_id: str,
) -> dict[str, Any]:
    template = load_json(template_path)
    records = load_measurements_jsonl(measurements_path)
    bound = bind_resource_manifest(template, records, run_id=run_id)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(bound, indent=2) + "\n", encoding="utf-8")
    return bound


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bind a physical resource template to one complete runtime capture."
    )
    parser.add_argument("--template", required=True, help="unbound physical resource manifest")
    parser.add_argument("--measurements", required=True, help="normalized measurements.jsonl")
    parser.add_argument("--run-id", required=True, help="exact t64:run:v1 ID to bind")
    parser.add_argument("--output", required=True, help="bound resource manifest output path")
    args = parser.parse_args(argv)
    try:
        bound = bind_resource_manifest_file(
            args.template, args.measurements, args.output, run_id=args.run_id
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    hardware = bound["hardware_profile"]
    print(json.dumps({
        "output": str(Path(args.output)),
        "hardware_profile_id": hardware["hardware_profile_id"],
        "calibration_revision": hardware["calibration_revision"],
        "run_id": hardware["provenance"]["capture"]["run_id"],
        "record_count": hardware["provenance"]["capture"]["record_count"],
        "profile_binding_status": hardware["provenance"]["status"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
