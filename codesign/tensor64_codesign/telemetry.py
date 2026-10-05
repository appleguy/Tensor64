"""Normalize existing Tensor64 telemetry without collapsing distinct timing semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


SOURCE_KINDS = {"ares", "physical"}


@dataclass(frozen=True)
class NormalizedTelemetry:
    tag: str
    source_kind: str
    clock_domain: str
    raw_fields: Mapping[str, str]
    values: Mapping[str, int]


def _parse_int(value: str) -> int:
    return int(value, 0)


def parse_csvish(line: str) -> tuple[str, dict[str, str]]:
    parts = [part.strip() for part in line.strip().split(",") if part.strip()]
    if not parts:
        raise ValueError("empty telemetry line")
    if len(parts) >= 2 and parts[0] == "T64BENCH" and "=" not in parts[1]:
        tag = f"{parts[0]}/{parts[1]}"
        fields = parts[2:]
    else:
        tag = parts[0]
        fields = parts[1:]
    parsed: dict[str, str] = {}
    for field in fields:
        if "=" not in field:
            continue
        key, value = field.split("=", 1)
        parsed[key] = value
    return tag, parsed


def normalize_telemetry_line(line: str, *, source_kind: str) -> NormalizedTelemetry:
    """Map current benchmark fields into non-overlapping semantic categories.

    The normalization deliberately keeps PI exposed wait distinct from PI
    issue-to-observed-completion timing. It also keeps the source clock domain
    explicit so Ares guest Count ticks cannot be mistaken for physical ticks.
    """
    if source_kind not in SOURCE_KINDS:
        raise ValueError(f"unknown telemetry source kind: {source_kind}")
    tag, raw = parse_csvish(line)
    out: dict[str, int] = {}

    if "wall_ticks" in raw:
        out["wall_ticks"] = _parse_int(raw["wall_ticks"])
    elif "total_ticks" in raw:
        out["wall_ticks"] = _parse_int(raw["total_ticks"])

    if tag == "T64BENCH/SMOL_STEP":
        if "rom_bytes" in raw:
            out["pi_bytes_issued"] = _parse_int(raw["rom_bytes"])
        if "dma_ticks" in raw:
            out["pi_exposed_wait_ticks"] = _parse_int(raw["dma_ticks"])
    elif tag == "LAYER_ARCHETYPE":
        if "streamed_bytes" in raw:
            out["pi_bytes_issued"] = _parse_int(raw["streamed_bytes"])
        if "pi_lower_ticks" in raw:
            out["pi_issue_to_observed_completion_lower_ticks"] = _parse_int(
                raw["pi_lower_ticks"]
            )
        if "pi_upper_ticks" in raw:
            out["pi_issue_to_observed_completion_upper_ticks"] = _parse_int(
                raw["pi_upper_ticks"]
            )

    if tag in {"PI_BLOCK", "PI_DECODE_SLABS"}:
        byte_key = "actual_bytes" if "actual_bytes" in raw else "bytes"
        if byte_key in raw:
            out["pi_bytes_issued"] = _parse_int(raw[byte_key])
        if "exposed_ticks" in raw:
            out["pi_exposed_wait_ticks"] = _parse_int(raw["exposed_ticks"])

    if "sum_issue_to_observed_done_ticks" in raw:
        out["pi_issue_to_observed_completion_ticks"] = _parse_int(
            raw["sum_issue_to_observed_done_ticks"]
        )
    if "dma_raw" in raw:
        out["pi_issue_to_observed_completion_ticks"] = _parse_int(raw["dma_raw"])

    if "rsp_submit_to_drain_ticks" in raw:
        out["rsp_submit_to_observed_drain_ticks"] = _parse_int(
            raw["rsp_submit_to_drain_ticks"]
        )
    elif "rsp_ticks" in raw:
        out["rsp_submit_to_observed_drain_ticks"] = _parse_int(raw["rsp_ticks"])

    if "cpu_epilogue_ticks" in raw:
        out["cpu_epilogue_ticks"] = _parse_int(raw["cpu_epilogue_ticks"])
    elif "epilogue_ticks" in raw:
        out["cpu_epilogue_ticks"] = _parse_int(raw["epilogue_ticks"])

    clock_domain = (
        "ares_guest_cp0_count"
        if source_kind == "ares"
        else "physical_console_cp0_count"
    )
    return NormalizedTelemetry(
        tag=tag,
        source_kind=source_kind,
        clock_domain=clock_domain,
        raw_fields=raw,
        values=out,
    )


def pi_service_rate_decimal_mb_s(
    record: NormalizedTelemetry, *, ticks_per_second: int
) -> float:
    """Derive a PI service rate only from an observed service interval.

    CPU-visible exposed wait is intentionally rejected: bytes / exposed wait is
    not a PI service-throughput measurement when DMA overlaps computation.
    """
    if ticks_per_second <= 0:
        raise ValueError("ticks_per_second must be positive")
    values = record.values
    if "pi_issue_to_observed_completion_ticks" not in values:
        if "pi_exposed_wait_ticks" in values:
            raise ValueError(
                "PI service rate is undefined from CPU-visible exposed wait; "
                "use issue-to-observed-completion timing"
            )
        raise ValueError("record has no PI issue-to-observed-completion interval")
    if record.raw_fields.get("pi_service_rate_valid") == "0":
        raise ValueError("record explicitly marks PI service rate invalid")
    if "pi_bytes_issued" not in values:
        raw_bytes = record.raw_fields.get("bytes")
        if raw_bytes is None:
            raise ValueError("record has no issued-byte count")
        byte_count = _parse_int(raw_bytes)
    else:
        byte_count = values["pi_bytes_issued"]
    ticks = values["pi_issue_to_observed_completion_ticks"]
    if ticks <= 0:
        raise ValueError("PI service interval must be positive")
    seconds = ticks / ticks_per_second
    return byte_count / seconds / 1_000_000.0


def normalize_positional_record(
    line: str, *, field_header_line: str, source_kind: str
) -> NormalizedTelemetry:
    """Normalize a positional PI record using its emitted field-definition row."""
    header = [part.strip() for part in field_header_line.strip().split(",")]
    values = [part.strip() for part in line.strip().split(",")]
    if len(header) < 2 or len(values) < 2:
        raise ValueError("malformed positional telemetry record")
    expected = {
        "PI_FIELDS": "PI_BLOCK",
        "PI_DECODE_FIELDS": "PI_DECODE_SLABS",
    }
    expected_tag = expected.get(header[0])
    if expected_tag is None or values[0] != expected_tag:
        raise ValueError(
            f"field header {header[0]!r} does not describe record {values[0]!r}"
        )
    names = header[1:]
    payload = values[1:]
    if len(names) != len(payload):
        raise ValueError(
            f"{values[0]} field count {len(payload)} does not match header {len(names)}"
        )
    kv_line = ",".join(
        [values[0], *(f"{name}={value}" for name, value in zip(names, payload))]
    )
    return normalize_telemetry_line(kv_line, source_kind=source_kind)
