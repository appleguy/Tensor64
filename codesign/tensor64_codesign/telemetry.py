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
    if tag == "CPU_RSP_OVERLAP" and len(fields) == 6 and all(
        "=" not in field for field in fields
    ):
        names = (
            "sample",
            "cpu_only_ticks",
            "rsp_only_ticks",
            "cpu_overlap_ticks",
            "rsp_tail_wait_ticks",
            "wall_ticks",
        )
        return tag, dict(zip(names, fields, strict=True))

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

    if tag in {"T64BENCH/SMOL_STEP", "T64BENCH/SMOL_PREFILL"}:
        if "rom_bytes" in raw:
            out["pi_bytes_issued"] = _parse_int(raw["rom_bytes"])
        if "dma_ticks" in raw:
            out["pi_exposed_wait_ticks"] = _parse_int(raw["dma_ticks"])
    elif tag == "T64BENCH/SMOL_PREFILL_HEAD":
        if "head_ticks" in raw:
            out["reported_head_ticks"] = _parse_int(raw["head_ticks"])
    elif tag == "T64BENCH/SMOL_STEP_SPLIT":
        if "fwd" in raw:
            out["reported_forward_ticks"] = _parse_int(raw["fwd"])
        if "head" in raw:
            out["reported_head_ticks"] = _parse_int(raw["head"])
    elif tag == "T64BENCH/FINE_EPI":
        for source, target in {
            "inval": "reported_epi_invalidation_ticks",
            "dots": "reported_epi_dot_product_ticks",
            "meta": "reported_epi_metadata_ticks",
            "fma": "reported_epi_fma_ticks",
            "store": "reported_epi_store_ticks",
        }.items():
            if source in raw:
                out[target] = _parse_int(raw[source])
    elif tag == "T64BENCH/FINE_MAMBA":
        for source in ("prep", "scan", "gate"):
            if source in raw:
                out[f"reported_mamba_{source}_ticks"] = _parse_int(raw[source])
    elif tag == "T64BENCH/FINE_ATTN":
        for source in ("rope", "dots", "softmax", "reduce"):
            if source in raw:
                out[f"reported_attention_{source}_ticks"] = _parse_int(raw[source])
    elif tag == "T64BENCH/FINE_PI":
        if "wait" in raw:
            out["pi_exposed_wait_ticks"] = _parse_int(raw["wait"])
        if "dma_raw" in raw:
            # This is a sum of per-transfer issue-to-IRQ intervals. It can
            # overlap CPU/RSP work and is not an exposed-wait or wall interval.
            out["pi_dma_init_to_irq_sum_ticks"] = _parse_int(raw["dma_raw"])
    elif tag == "LAYER_ARCHETYPE":
        for byte_key in ("streamed_bytes", "issued_bytes"):
            if byte_key in raw:
                out["pi_bytes_issued"] = _parse_int(raw[byte_key])
                break
        if "pi_lower_ticks" in raw:
            out["pi_issue_to_observed_completion_lower_ticks"] = _parse_int(
                raw["pi_lower_ticks"]
            )
        if "pi_upper_ticks" in raw:
            out["pi_issue_to_observed_completion_upper_ticks"] = _parse_int(
                raw["pi_upper_ticks"]
            )
    elif tag == "PI_SOURCE_DECODE64K":
        for source, target in {
            "bytes": "pi_bytes_issued",
            "source_off": "pi_source_offset",
            "source_cart_addr": "pi_source_cart_address",
            "source_start_upper16": "pi_source_start_upper16",
            "source_end_upper16": "pi_source_end_upper16",
            "crosses_64k": "pi_source_crosses_64k",
            "reference_chunks": "reference_chunks",
            "mismatch_bytes": "data_mismatch_bytes",
            "pre_guard_changes": "pre_guard_changes",
            "post_guard_changes": "post_guard_changes",
            "dma_ok": "dma_ok",
            "match": "correctness_match",
        }.items():
            if source in raw:
                out[target] = _parse_int(raw[source])
    elif tag == "PI_SOURCE_ROW":
        for source, target in {
            "bytes": "pi_bytes_issued",
            "source_mod_2k": "pi_source_mod_2k",
            "source_end_mod_2k": "pi_source_end_mod_2k",
            "source_rows_touched": "pi_source_rows_touched",
            "dst_mod_2k": "rdram_destination_mod_2k",
            "mismatch_bytes": "data_mismatch_bytes",
            "pre_guard_changes": "pre_guard_changes",
            "post_guard_changes": "post_guard_changes",
            "match": "correctness_match",
        }.items():
            if source in raw:
                out[target] = _parse_int(raw[source])
    elif tag in {"PI_TRANSACTION_SCALE", "PI_TRANSACTION_ALIGNMENT"}:
        for source, target in {
            "bytes": "pi_bytes_issued",
            "source_mod_2k": "pi_source_mod_2k",
            "source_mod_8": "pi_source_mod_8",
            "dst_mod_2k": "rdram_destination_mod_2k",
            "dst_mod_16": "rdram_destination_mod_16",
            "mismatch_bytes": "data_mismatch_bytes",
            "pre_guard_changes": "pre_guard_changes",
            "post_guard_changes": "post_guard_changes",
            "match": "correctness_match",
        }.items():
            if source in raw:
                out[target] = _parse_int(raw[source])
    elif tag == "PI_RDRAM_EDGE":
        for source, target in {
            "bytes": "pi_bytes_issued",
            "source_mod_2k": "pi_source_mod_2k",
            "dst_mod_2k": "rdram_destination_mod_2k",
            "dst_end_mod_2k": "rdram_destination_end_mod_2k",
            "mismatch_bytes": "data_mismatch_bytes",
            "pre_guard_changes": "pre_guard_changes",
            "post_guard_changes": "post_guard_changes",
            "dma_ok": "dma_ok",
            "match": "correctness_match",
        }.items():
            if source in raw:
                out[target] = _parse_int(raw[source])
    elif tag == "PI_FRONTIER":
        if "bytes" in raw:
            out["pi_bytes_issued"] = _parse_int(raw["bytes"])
        if "service_min_ticks" in raw:
            out["pi_issue_to_observed_completion_lower_ticks"] = _parse_int(
                raw["service_min_ticks"]
            )
        if "service_max_ticks" in raw:
            out["pi_issue_to_observed_completion_upper_ticks"] = _parse_int(
                raw["service_max_ticks"]
            )
    elif tag == "PI_FRONTIER_BURNIN":
        if "total_bytes" in raw:
            out["pi_bytes_issued"] = _parse_int(raw["total_bytes"])
        if "service_max_ticks" in raw:
            out["pi_issue_to_observed_completion_upper_ticks"] = _parse_int(
                raw["service_max_ticks"]
            )
    elif tag == "SP_DMA":
        if "bytes" in raw:
            out["sp_bytes"] = _parse_int(raw["bytes"])
        if "sp_ticks" in raw:
            out["sp_observed_ticks"] = _parse_int(raw["sp_ticks"])
    elif tag == "RSP_COMPUTE":
        if "rsp_ticks" in raw:
            out["rsp_submit_to_observed_drain_ticks"] = _parse_int(raw["rsp_ticks"])
    elif tag == "RSP_SYNC_BASELINE":
        if "sync_ticks" in raw:
            out["rsp_sync_observed_ticks"] = _parse_int(raw["sync_ticks"])
    elif tag == "CPU_RSP_OVERLAP":
        for source, target in {
            "cpu_only_ticks": "cpu_compute_isolated_ticks",
            "rsp_only_ticks": "rsp_compute_isolated_ticks",
            "cpu_overlap_ticks": "cpu_compute_during_rsp_ticks",
            "rsp_tail_wait_ticks": "rsp_exposed_tail_after_cpu_ticks",
        }.items():
            if source in raw:
                out[target] = _parse_int(raw[source])
    elif tag == "RDRAM_CONTENTION":
        if "working_set_bytes" in raw:
            out["rdram_working_set_bytes"] = _parse_int(raw["working_set_bytes"])
        if "rsp_repeats" in raw:
            out["sp_dma_repeats"] = _parse_int(raw["rsp_repeats"])
        if "cpu_bytes" in raw:
            out["cpu_rdram_bytes"] = _parse_int(raw["cpu_bytes"])
        if "cpu_ticks" in raw:
            out["cpu_rdram_observed_ticks"] = _parse_int(raw["cpu_ticks"])
        if "sp_bytes" in raw:
            out["sp_bytes"] = _parse_int(raw["sp_bytes"])
        if "sp_ticks" in raw:
            out["sp_observed_ticks"] = _parse_int(raw["sp_ticks"])
    elif tag == "CACHE_CURVE":
        if "working_set_bytes" in raw:
            out["cache_working_set_bytes"] = _parse_int(raw["working_set_bytes"])
        if "stride_bytes" in raw:
            out["cache_stride_bytes"] = _parse_int(raw["stride_bytes"])
        if "repetitions" in raw:
            out["cache_repetitions"] = _parse_int(raw["repetitions"])
        if "cached_ticks" in raw:
            out["cache_cached_ticks"] = _parse_int(raw["cached_ticks"])
        if "uncached_ticks" in raw:
            out["cache_uncached_ticks"] = _parse_int(raw["uncached_ticks"])
    elif tag == "PI_SP_CONTENTION":
        mode = raw.get("mode")
        if "pi_bytes" in raw:
            pi_bytes = _parse_int(raw["pi_bytes"])
            out["pi_transfer_bytes_configured"] = pi_bytes
            if mode != "sp_dma_only":
                out["pi_bytes_issued"] = pi_bytes
        if "sp_bytes" in raw:
            sp_bytes = _parse_int(raw["sp_bytes"])
            out["sp_transfer_bytes_configured"] = sp_bytes
            if mode != "pi_only":
                out["sp_bytes"] = sp_bytes
        if "rsp_repeats" in raw:
            out["sp_dma_repeats"] = _parse_int(raw["rsp_repeats"])
        if "pi_ticks" in raw and mode == "pi_only":
            out["pi_issue_to_observed_completion_ticks"] = _parse_int(
                raw["pi_ticks"]
            )
        if "sp_ticks" in raw and mode == "sp_dma_only":
            out["sp_observed_ticks"] = _parse_int(raw["sp_ticks"])
        if "sp_drain_ticks" in raw:
            out["overlap_start_to_sp_drain_ticks"] = _parse_int(
                raw["sp_drain_ticks"]
            )
        if "pi_tail_wait_ticks" in raw:
            out["pi_exposed_wait_after_sp_drain_ticks"] = _parse_int(
                raw["pi_tail_wait_ticks"]
            )
    elif tag == "CPU_PI_CONTENTION":
        mode = raw.get("mode")
        if "cpu_feature_value" in raw:
            out["cpu_feature_value_configured"] = _parse_int(
                raw["cpu_feature_value"]
            )
        if "pi_bytes" in raw:
            pi_bytes = _parse_int(raw["pi_bytes"])
            out["pi_transfer_bytes_configured"] = pi_bytes
            if mode != "cpu_only":
                out["pi_bytes_issued"] = pi_bytes
        if "cpu_ticks" in raw and mode != "pi_only":
            out["cpu_compute_observed_ticks"] = _parse_int(raw["cpu_ticks"])
        if "pi_ticks" in raw and mode != "cpu_only":
            out["pi_issue_to_observed_completion_ticks"] = _parse_int(
                raw["pi_ticks"]
            )
        if "pi_tail_wait_ticks" in raw:
            out["pi_exposed_wait_after_cpu_ticks"] = _parse_int(
                raw["pi_tail_wait_ticks"]
            )
    elif tag == "T64BENCH/COST_PRIMITIVE":
        for source, target in {
            "feature_value": "cost_feature_value",
            "duration_lower_ticks": "cost_duration_lower_ticks",
            "duration_upper_ticks": "cost_duration_upper_ticks",
        }.items():
            if source in raw:
                out[target] = _parse_int(raw[source])
    elif tag in {
        "T64BENCH/PI_ROOFLINE_STEP",
        "T64BENCH/PI_ROOFLINE",
        "T64BENCH/PI_ROOFLINE_TOTAL",
    }:
        for source, target in {
            "desc_issued": "pi_descriptors_issued",
            "bytes_issued": "pi_bytes_issued",
            "desc_completed": "pi_descriptors_completed",
            "bytes_completed": "pi_bytes_completed",
            "desc_consumed": "pi_descriptors_consumed",
            "bytes_consumed": "pi_bytes_consumed",
            "desc_discarded": "pi_descriptors_discarded",
            "bytes_discarded": "pi_bytes_discarded",
            "resets": "pi_ring_resets",
            "idle_ticks": "pi_no_dma_active_gap_before_issue_ticks",
            "dma_ticks": "pi_dma_init_to_irq_sum_ticks",
        }.items():
            if source in raw:
                out[target] = _parse_int(raw[source])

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

    if "rsp_submit_to_drain_ticks" in raw:
        out["rsp_submit_to_observed_drain_ticks"] = _parse_int(
            raw["rsp_submit_to_drain_ticks"]
        )
    else:
        for rsp_key in ("rsp_ticks", "gemv_rsp_ticks", "projection_rsp_ticks"):
            if rsp_key in raw:
                out["rsp_submit_to_observed_drain_ticks"] = _parse_int(raw[rsp_key])
                break

    if "cpu_epilogue_ticks" in raw:
        out["cpu_epilogue_ticks"] = _parse_int(raw["cpu_epilogue_ticks"])
    elif "epilogue_ticks" in raw:
        out["cpu_epilogue_ticks"] = _parse_int(raw["epilogue_ticks"])
    if "sp_ticks" in raw:
        out["sp_observed_ticks"] = _parse_int(raw["sp_ticks"])
    if "overlap_ticks" in raw:
        out["overlap_observed_ticks"] = _parse_int(raw["overlap_ticks"])
    if "overlap_efficiency_milli" in raw:
        out["overlap_efficiency_milli"] = _parse_int(
            raw["overlap_efficiency_milli"]
        )
    for trace_field in (
        "trace_start_ticks", "trace_end_ticks", "trace_uncertainty_ticks"
    ):
        if trace_field in raw:
            out[trace_field] = _parse_int(raw[trace_field])
    # Keep other source-reported timers and byte counts visible without
    # assigning them additive meaning. They may overlap the wall interval or
    # another component. raw_fields remains the lossless source record.
    normalized_aliases = {
        "total_ticks", "wall_ticks", "dma_ticks", "dma_raw", "wait",
        "rsp_ticks", "gemv_rsp_ticks", "projection_rsp_ticks",
        "cpu_epilogue_ticks", "epilogue_ticks", "sp_ticks", "overlap_ticks",
        "overlap_efficiency_milli", "pi_lower_ticks", "pi_upper_ticks",
        "rsp_submit_to_drain_ticks", "rsp_submit_to_observed_drain_ticks",
        "streamed_bytes", "issued_bytes", "rom_bytes", "actual_bytes",
        "bytes", "sum_issue_to_observed_done_ticks", "service_min_ticks",
        "service_max_ticks", "total_bytes", "head_ticks", "fwd",
        "desc_issued", "bytes_issued", "desc_completed", "bytes_completed",
        "desc_consumed", "bytes_consumed", "desc_discarded", "bytes_discarded",
        "resets", "idle_ticks",
        "trace_start_ticks", "trace_end_ticks", "trace_uncertainty_ticks",
    }
    if tag == "T64BENCH/FINE_EPI":
        normalized_aliases.update({"inval", "dots", "meta", "fma", "store"})
    elif tag == "T64BENCH/FINE_MAMBA":
        normalized_aliases.update({"prep", "scan", "gate"})
    elif tag == "T64BENCH/FINE_ATTN":
        normalized_aliases.update({"rope", "dots", "softmax", "reduce"})
    for key, value in raw.items():
        if key in normalized_aliases or key in out:
            continue
        if key.endswith("_ticks"):
            out[f"reported_{key}"] = _parse_int(value)
        elif key.endswith("_bytes"):
            out[f"reported_{key}"] = _parse_int(value)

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


def pi_service_rate_interval_decimal_mb_s(
    record: NormalizedTelemetry, *, ticks_per_second: int
) -> tuple[float, float]:
    """Return a PI service-rate interval from explicit issue/completion bounds."""
    if ticks_per_second <= 0:
        raise ValueError("ticks_per_second must be positive")
    values = record.values
    lower_ticks = values.get("pi_issue_to_observed_completion_lower_ticks")
    upper_ticks = values.get("pi_issue_to_observed_completion_upper_ticks")
    if lower_ticks is None or upper_ticks is None:
        if "pi_exposed_wait_ticks" in values:
            raise ValueError(
                "PI service rate is undefined from CPU-visible exposed wait; "
                "use issue-to-observed-completion bounds"
            )
        raise ValueError("record has no explicit PI issue/completion interval")
    if lower_ticks <= 0 or upper_ticks < lower_ticks:
        raise ValueError("PI service interval bounds are invalid")
    if record.raw_fields.get("pi_service_rate_valid") == "0":
        raise ValueError("record explicitly marks PI service rate invalid")
    byte_count = values.get("pi_bytes_issued")
    if byte_count is None:
        raise ValueError("record has no PI issued-byte count")
    slow_rate = byte_count / (upper_ticks / ticks_per_second) / 1_000_000.0
    fast_rate = byte_count / (lower_ticks / ticks_per_second) / 1_000_000.0
    return slow_rate, fast_rate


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
