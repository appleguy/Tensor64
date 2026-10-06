"""Ingest existing Tensor64 benchmark text as provenance-rich measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .ids import stable_id
from .manifests import load_json, validate_resource_manifest
from .telemetry import (
    SOURCE_KINDS,
    normalize_positional_record,
    normalize_telemetry_line,
    parse_csvish,
)


MEASUREMENT_TAGS = {
    "T64BENCH/SMOL_PREFILL",
    "T64BENCH/SMOL_PREFILL_HEAD",
    "T64BENCH/SMOL_STEP",
    "T64BENCH/SMOL_STEP_SPLIT",
    "T64BENCH/FINE_EPI",
    "T64BENCH/FINE_MAMBA",
    "T64BENCH/FINE_ATTN",
    "T64BENCH/FINE_PI",
    "T64BENCH/PI_ROOFLINE_STEP",
    "T64BENCH/PI_ROOFLINE",
    "T64BENCH/PI_ROOFLINE_TOTAL",
    "LAYER_ARCHETYPE",
    "PI_BLOCK",
    "PI_DECODE_SLABS",
    "PI_FRONTIER",
    "PI_FRONTIER_BURNIN",
    "PI_RDRAM_EDGE",
    "PI_TRANSACTION_SCALE",
    "PI_TRANSACTION_ALIGNMENT",
    "PI_SOURCE_ROW",
    "PI_SOURCE_DECODE64K",
    "SP_DMA",
    "RSP_COMPUTE",
    "RSP_SYNC_BASELINE",
    "CPU_RSP_OVERLAP",
    "RDRAM_CONTENTION",
    "PI_SP_CONTENTION",
    "CPU_PI_CONTENTION",
    "CACHE_CURVE",
    "T64BENCH/COST_PRIMITIVE",
    "T64BENCH/MAPPED_EVENT",
}
PROFILE_KIND_FOR_SOURCE = {"physical": "physical", "ares": "emulator"}
CAPTURE_STATES = {"complete", "partial", "salvage_only", "unknown"}

# Nintendo defines RI_REFRESH bit 16 as the live refresh-bank state. It can
# legitimately differ between otherwise identical captures, so exclude only
# that volatile bit from stable hardware identity while preserving the raw
# register value in capture provenance and hardware_profile_dimensions.
RI_REFRESH_DYNAMIC_REFRESH_BANK_MASK = 1 << 16


def canonical_rdram_identity(registers: Any) -> dict[str, Any]:
    if not isinstance(registers, dict):
        return {}
    canonical = dict(registers)
    refresh = canonical.get("refresh")
    if isinstance(refresh, int) and not isinstance(refresh, bool):
        canonical["refresh"] = refresh & ~RI_REFRESH_DYNAMIC_REFRESH_BANK_MASK
    return canonical


IDENTITY_KINDS = {
    "model_revision_id": "model_revision",
    "semantic_op_id": "semantic_op",
    "layout_id": "layout",
    "candidate_id": "candidate",
    "mapping_id": "mapping",
    "kernel_id": "kernel",
    "plan_node_id": "plan_node",
}


def _validate_stable_id(value: str, kind: str, context: str) -> None:
    if not value.startswith(f"t64:{kind}:v1:"):
        raise ValueError(f"{context} must be a stable {kind} ID")


def _ticks_per_second_from_text(text: str) -> int | None:
    for line in text.splitlines():
        try:
            tag, fields = parse_csvish(line)
        except ValueError:
            continue
        if tag in {"T64BENCH/START", "META"} and "ticks_per_sec" in fields:
            value = int(fields["ticks_per_sec"], 0)
            if value > 0:
                return value
    return None


def _pi_registers(raw_fields: dict[str, str]) -> dict[str, int]:
    registers: dict[str, int] = {}
    for key in ("lat", "pwd", "pgs", "rls"):
        if key in raw_fields:
            registers[key] = int(raw_fields[key], 0)
    return registers


def _runtime_profile_registers(
    raw_fields: dict[str, str],
) -> tuple[dict[str, int], dict[str, int]]:
    pi = {
        name: int(raw_fields[field], 0)
        for field, name in (
            ("dom1_lat", "lat"),
            ("dom1_pwd", "pwd"),
            ("dom1_pgs", "pgs"),
            ("dom1_rls", "rls"),
        )
        if field in raw_fields
    }
    rdram = {
        name: int(raw_fields[field], 0)
        for field, name in (
            ("ri_mode", "mode"),
            ("ri_config", "config"),
            ("ri_select", "select"),
            ("ri_refresh", "refresh"),
            ("ri_latency", "latency"),
        )
        if field in raw_fields
    }
    return pi, rdram


def _runtime_profile_fields_from_text(text: str) -> dict[str, str]:
    captured: dict[str, str] = {}
    capture_version = None
    for line_number, line in enumerate(text.splitlines(), start=1):
        try:
            tag, fields = parse_csvish(line)
        except ValueError:
            continue
        if tag != "META":
            continue
        if "hardware_profile_capture" in fields:
            version = fields["hardware_profile_capture"]
            if version not in {"runtime_registers_v1", "runtime_registers_v2"}:
                raise ValueError(
                    f"unsupported runtime hardware profile capture {version!r} "
                    f"at telemetry line {line_number}"
                )
            if capture_version is not None and capture_version != version:
                raise ValueError("conflicting runtime hardware profile capture versions")
            capture_version = version
            captured["hardware_profile_capture"] = version
        runtime_fields = {
            key: value
            for key, value in fields.items()
            if (
                key.startswith("dom1_")
                or key.startswith("ri_")
                or key in {
                    "cp0_prid", "cp1_fcr0", "count_clock_domain",
                    "count_rate_source", "count_nominal_ticks_per_second",
                    "count_calibration_id",
                }
            )
        }
        for key, value in runtime_fields.items():
            previous = captured.get(key)
            if previous is not None and previous != value:
                raise ValueError(
                    f"conflicting runtime hardware profile field {key!r} "
                    f"at telemetry line {line_number}"
                )
            captured[key] = value
    if capture_version == "runtime_registers_v2":
        required = {
            "dom1_lat", "dom1_pwd", "dom1_pgs", "dom1_rls",
            "ri_mode", "ri_config", "ri_select", "ri_refresh", "ri_latency",
            "cp0_prid", "cp1_fcr0", "count_clock_domain",
            "count_rate_source", "count_nominal_ticks_per_second",
            "count_calibration_id",
        }
        missing = sorted(required - set(captured))
        if missing:
            raise ValueError(
                f"runtime hardware profile v2 lacks fields: {missing}"
            )
        for register_name in ("cp0_prid", "cp1_fcr0"):
            value = int(captured[register_name], 0)
            if value < 0 or value > 0xFFFFFFFF:
                raise ValueError(f"invalid runtime {register_name}")
        if captured["count_clock_domain"] != "cp0_count":
            raise ValueError("runtime Count clock domain must be cp0_count")
        rate_source = captured["count_rate_source"]
        if rate_source not in {"nominal_unverified", "external_calibrated"}:
            raise ValueError(f"unsupported runtime Count rate source: {rate_source}")
        nominal_rate = int(captured["count_nominal_ticks_per_second"], 0)
        if nominal_rate <= 0:
            raise ValueError("runtime nominal Count rate must be positive")
        calibration_id = captured["count_calibration_id"]
        if rate_source == "nominal_unverified" and calibration_id != "none":
            raise ValueError(
                "nominal-unverified Count rate must use calibration_id=none"
            )
        if rate_source == "external_calibrated":
            _validate_stable_id(
                calibration_id, "count_calibration", "count_calibration_id"
            )
    return captured if capture_version in {
        "runtime_registers_v1", "runtime_registers_v2"
    } else {}


def _counter_interval_from_raw(
    raw_fields: dict[str, str], *, tag: str
) -> dict[str, int] | None:
    names = ("raw_start_counter", "raw_issue_counter", "raw_end_counter")
    present = {name for name in names if name in raw_fields}
    if not present:
        return None
    if "raw_start_counter" not in present or "raw_end_counter" not in present:
        raise ValueError(
            f"{tag} raw counter interval must include start and end endpoints"
        )

    parsed: dict[str, int] = {}
    for name in present:
        value = int(raw_fields[name], 0)
        if value < 0 or value > 0xFFFFFFFF:
            raise ValueError(f"{tag} {name} is outside the 32-bit CP0 Count domain")
        parsed[name] = value

    start = parsed["raw_start_counter"]
    end = parsed["raw_end_counter"]
    interval = {
        "counter_bits": 32,
        "raw_start_counter": start,
        "raw_end_counter": end,
        "wrap_safe_delta_ticks": (end - start) & 0xFFFFFFFF,
    }
    if "raw_issue_counter" in parsed:
        issue = parsed["raw_issue_counter"]
        interval["raw_issue_counter"] = issue
        interval["start_to_issue_delta_ticks"] = (issue - start) & 0xFFFFFFFF
        interval["issue_to_end_delta_ticks"] = (end - issue) & 0xFFFFFFFF

    if tag == "T64BENCH/COST_PRIMITIVE":
        upper = raw_fields.get("duration_upper_ticks")
        if upper is not None and int(upper, 0) != interval["wrap_safe_delta_ticks"]:
            raise ValueError(
                "cost primitive raw Count endpoints disagree with duration_upper_ticks"
            )
        lower = raw_fields.get("duration_lower_ticks")
        if lower is not None and "issue_to_end_delta_ticks" in interval:
            if int(lower, 0) != interval["issue_to_end_delta_ticks"]:
                raise ValueError(
                    "cost primitive raw issue/end counters disagree with "
                    "duration_lower_ticks"
                )
    return interval


def _candidate_id(tag: str, raw_fields: dict[str, str]) -> str | None:
    if tag == "LAYER_ARCHETYPE":
        identity_keys = (
            "name", "mode", "hidden", "intermediate", "projections",
            "state_rows", "state_width", "loops", "q_heads", "kv_heads",
            "head_dim", "context", "overlap_mode", "scope",
        )
    elif tag in {"PI_FRONTIER", "PI_FRONTIER_BURNIN"}:
        identity_keys = ("axis", "lat", "pwd", "pgs", "rls", "path")
    else:
        return None
    identity = {key: raw_fields[key] for key in identity_keys if key in raw_fields}
    if not identity:
        return None
    return stable_id("candidate", tag, identity)


def _effective_hardware_profile_id(
    profile: dict[str, Any],
    raw_fields: dict[str, str],
    *,
    source_kind: str,
) -> tuple[str, dict[str, Any]]:
    hardware = profile["hardware_profile"]
    base_id = hardware["hardware_profile_id"]
    registers = _pi_registers(raw_fields)
    runtime_pi, runtime_rdram = _runtime_profile_registers(raw_fields)
    capture_version = raw_fields.get("hardware_profile_capture")
    runtime_cpu: dict[str, int] = {}
    if "cp0_prid" in raw_fields:
        runtime_cpu["cp0_prid"] = int(raw_fields["cp0_prid"], 0)
    if "cp1_fcr0" in raw_fields:
        runtime_cpu["cp1_fcr0"] = int(raw_fields["cp1_fcr0"], 0)
    runtime_count: dict[str, Any] = {
        name: raw_fields[field]
        for field, name in (
            ("count_clock_domain", "clock_domain"),
            ("count_rate_source", "rate_source"),
            ("count_calibration_id", "calibration_id"),
        )
        if field in raw_fields
    }
    if "count_nominal_ticks_per_second" in raw_fields:
        runtime_count["nominal_ticks_per_second"] = int(
            raw_fields["count_nominal_ticks_per_second"], 0
        )
    complete_runtime_capture = (
        source_kind == "physical"
        and set(runtime_pi) == {"lat", "pwd", "pgs", "rls"}
        and set(runtime_rdram) == {"mode", "config", "select", "refresh", "latency"}
    )
    complete_v2_identity = (
        capture_version == "runtime_registers_v2"
        and set(runtime_cpu) == {"cp0_prid", "cp1_fcr0"}
        and set(runtime_count) == {
            "clock_domain", "rate_source", "calibration_id",
            "nominal_ticks_per_second",
        }
    )
    if complete_runtime_capture:
        registers = runtime_pi
    dimensions: dict[str, Any] = {
        "base_hardware_profile_id": base_id,
        "profile_binding_status": hardware["provenance"]["status"],
        "pi_profile": hardware["pi_profile"],
        "rdram_profile": hardware["rdram_profile"],
    }
    if registers:
        dimensions["pi_register_overrides"] = registers
    if runtime_rdram:
        dimensions["rdram_register_overrides"] = runtime_rdram
    if runtime_cpu:
        dimensions["cpu_identity"] = runtime_cpu
    if runtime_count:
        dimensions["count_clock_provenance"] = runtime_count
    if complete_runtime_capture:
        dimensions["profile_binding_status"] = "runtime_captured"
        effective_parts = [
            base_id,
            hardware["pi_profile"].get("id"),
            hardware["pi_profile"].get("revision"),
            registers,
            hardware["rdram_profile"].get("id"),
            hardware["rdram_profile"].get("revision"),
            canonical_rdram_identity(runtime_rdram),
        ]
        if complete_v2_identity:
            effective_parts.extend((runtime_cpu, runtime_count))
        effective_id = stable_id(
            "hardware_profile",
            *effective_parts,
        )
    elif registers:
        effective_id = stable_id(
            "hardware_profile",
            base_id,
            hardware["pi_profile"].get("id"),
            hardware["pi_profile"].get("revision"),
            registers,
            hardware["rdram_profile"].get("id"),
            hardware["rdram_profile"].get("revision"),
        )
    else:
        effective_id = base_id
    return effective_id, dimensions


def _measurement_rows(text: str, *, source_kind: str):
    positional_header: str | None = None
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        first_field = stripped.split(",", 1)[0].strip()
        if first_field in {"PI_FIELDS", "PI_DECODE_FIELDS"}:
            positional_header = stripped
            continue
        try:
            tag, raw_fields = parse_csvish(stripped)
        except ValueError:
            continue
        if tag not in MEASUREMENT_TAGS:
            continue
        if tag in {"PI_BLOCK", "PI_DECODE_SLABS"} and "=" not in stripped:
            if positional_header is None:
                raise ValueError(
                    f"line {line_number}: positional {tag} record has no field header"
                )
            record = normalize_positional_record(
                stripped,
                field_header_line=positional_header,
                source_kind=source_kind,
            )
        else:
            record = normalize_telemetry_line(stripped, source_kind=source_kind)
        if record.values or record.tag in {"LAYER_ARCHETYPE", "PI_FRONTIER"}:
            yield line_number, record


def ingest_telemetry_text(
    text: str,
    *,
    profile: dict[str, Any],
    source_kind: str,
    capture_state: str,
    ticks_per_second: int | None = None,
    capture_fingerprint: str | None = None,
    metadata: dict[str, Any] | None = None,
    lineage: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Normalize supported benchmark records without merging timing meanings.

    `capture_state` describes the validated saved payload (`complete`,
    `partial`, `salvage_only`, or `unknown`); it is deliberately independent of
    a benchmark's own completion marker.
    """
    if source_kind not in SOURCE_KINDS:
        raise ValueError(f"unknown telemetry source kind: {source_kind}")
    if capture_state not in CAPTURE_STATES:
        raise ValueError(f"unknown capture state: {capture_state}")
    validate_resource_manifest(profile)
    hardware = profile["hardware_profile"]
    expected_kind = PROFILE_KIND_FOR_SOURCE[source_kind]
    if hardware["profile_kind"] != expected_kind:
        raise ValueError(
            f"source kind {source_kind!r} cannot use a "
            f"{hardware['profile_kind']!r} HardwareProfile"
        )
    base_profile_id = hardware["hardware_profile_id"]
    _validate_stable_id(base_profile_id, "hardware_profile", "hardware_profile_id")
    calibration_revision = hardware["calibration_revision"]
    _validate_stable_id(
        calibration_revision, "calibration_revision", "calibration_revision"
    )

    if ticks_per_second is None:
        ticks_per_second = _ticks_per_second_from_text(text)
    if ticks_per_second is None or ticks_per_second <= 0:
        raise ValueError("ticks_per_second is required or must be present in telemetry")

    if lineage is None:
        lineage = {}
    for name, value in lineage.items():
        kind = IDENTITY_KINDS.get(name)
        if kind is None:
            raise ValueError(f"unsupported lineage field: {name}")
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a stable ID string")
        _validate_stable_id(value, kind, name)

    text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if capture_fingerprint is None:
        capture_fingerprint = text_sha256
    if len(capture_fingerprint) != 64:
        raise ValueError("capture_fingerprint must be a SHA-256 hex digest")
    try:
        int(capture_fingerprint, 16)
    except ValueError as exc:
        raise ValueError("capture_fingerprint must be a SHA-256 hex digest") from exc

    run_id = stable_id(
        "run", source_kind, base_profile_id, capture_fingerprint.lower()
    )
    calibration_status = hardware["provenance"]["status"]
    capture_provenance = {
        "capture_state": capture_state,
        "capture_fingerprint_sha256": capture_fingerprint.lower(),
        "telemetry_text_sha256": text_sha256,
        "profile_manifest_hardware_profile_id": base_profile_id,
        "profile_manifest_provenance": hardware["provenance"],
        "calibration_status": calibration_status,
    }
    if metadata is not None:
        capture_provenance["capture_metadata"] = metadata

    runtime_profile_fields = _runtime_profile_fields_from_text(text)

    records: list[dict[str, Any]] = []
    for event_index, (line_number, normalized) in enumerate(
        _measurement_rows(text, source_kind=source_kind)
    ):
        raw_fields = dict(normalized.raw_fields)
        for key, value in runtime_profile_fields.items():
            if key in raw_fields and raw_fields[key] != value:
                raise ValueError(
                    f"telemetry {key} conflicts with the runtime profile META record"
                )
            raw_fields.setdefault(key, value)
        effective_profile_id, dimensions = _effective_hardware_profile_id(
            profile, raw_fields, source_kind=source_kind
        )
        counter_interval = _counter_interval_from_raw(
            raw_fields, tag=normalized.tag
        )
        record: dict[str, Any] = {
            "schema_version": 1,
            "record_type": "tensor64.measurement",
            "run_id": run_id,
            "event_index": event_index,
            "source_line": line_number,
            "source_kind": normalized.source_kind,
            "clock_domain": normalized.clock_domain,
            "ticks_per_second": ticks_per_second,
            "hardware_profile_id": effective_profile_id,
            "calibration_revision": calibration_revision,
            "hardware_profile_dimensions": dimensions,
            "capture_provenance": capture_provenance,
            "tag": normalized.tag,
            "raw_fields": raw_fields,
            "measurements": dict(normalized.values),
        }
        if counter_interval is not None:
            record["counter_interval"] = counter_interval
        embedded_lineage: dict[str, str] = {}
        for name, kind in IDENTITY_KINDS.items():
            value = raw_fields.get(name)
            if value is None:
                continue
            _validate_stable_id(value, kind, name)
            if name in lineage and lineage[name] != value:
                raise ValueError(f"telemetry {name} conflicts with supplied lineage")
            embedded_lineage[name] = value
        candidate_id = embedded_lineage.get("candidate_id") or _candidate_id(
            normalized.tag, raw_fields
        )
        if candidate_id is not None:
            record["candidate_id"] = candidate_id
        if "status" in normalized.raw_fields:
            record["case_status"] = normalized.raw_fields["status"]
        if lineage:
            record.update(lineage)
        record.update(embedded_lineage)
        records.append(record)
    return records


def ingest_capture_bundle(
    telemetry_path: str | Path,
    profile_path: str | Path,
    *,
    source_kind: str,
    capture_state: str,
    output_path: str | Path,
    ticks_per_second: int | None = None,
    metadata_path: str | Path | None = None,
    lineage: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    telemetry_path = Path(telemetry_path)
    profile = load_json(profile_path)
    text = telemetry_path.read_text(encoding="utf-8")
    metadata = load_json(metadata_path) if metadata_path else None
    fingerprint = None
    extractor_text = ""
    if metadata is not None:
        extractor_path = Path(metadata_path).parent / "extractor.txt"
        if extractor_path.is_file():
            extractor_text = extractor_path.read_text(encoding="utf-8")
            if "validated T64HW02 complete:" in extractor_text:
                validated_state = "complete"
            elif "validated T64HW02 partial checkpoint" in extractor_text:
                validated_state = "partial"
            elif "salvage-only:" in extractor_text:
                validated_state = "salvage_only"
            else:
                validated_state = None
            if validated_state is not None and capture_state != validated_state:
                raise ValueError(
                    f"capture state {capture_state!r} conflicts with validated "
                    f"payload state {validated_state!r} in {extractor_path}"
                )
        raw_sram = metadata.get("raw_sram", {})
        if isinstance(raw_sram, dict):
            fingerprint = raw_sram.get("sha256")
    if ticks_per_second is None:
        ticks_per_second = _ticks_per_second_from_text(text)
    if ticks_per_second is None and extractor_text:
        marker = "ticks_per_sec="
        if marker in extractor_text:
            value = extractor_text.split(marker, 1)[1].split()[0].rstrip(",")
            ticks_per_second = int(value, 0)
    records = ingest_telemetry_text(
        text,
        profile=profile,
        source_kind=source_kind,
        capture_state=capture_state,
        ticks_per_second=ticks_per_second,
        capture_fingerprint=fingerprint,
        metadata=metadata,
        lineage=lineage,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry", required=True)
    parser.add_argument("--profile-manifest", required=True)
    parser.add_argument("--source-kind", choices=sorted(SOURCE_KINDS), required=True)
    parser.add_argument("--capture-state", choices=sorted(CAPTURE_STATES), required=True)
    parser.add_argument("--metadata")
    parser.add_argument(
        "--lineage",
        help="optional JSON object carrying stable model/layout/candidate/mapping/plan IDs",
    )
    parser.add_argument("--ticks-per-second", type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    lineage = load_json(args.lineage) if args.lineage else None
    if lineage is not None and not isinstance(lineage, dict):
        parser.error("--lineage must contain a JSON object")
    records = ingest_capture_bundle(
        args.telemetry,
        args.profile_manifest,
        source_kind=args.source_kind,
        capture_state=args.capture_state,
        output_path=args.output,
        ticks_per_second=args.ticks_per_second,
        metadata_path=args.metadata,
        lineage=lineage,
    )
    print(json.dumps({
        "capture_state": args.capture_state,
        "records": len(records),
        "output": args.output,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
