#!/usr/bin/env python3
"""Validate a 32 KiB T64HW02 SRAM image and extract its CSV-like payload."""

import argparse
import pathlib
import struct
import sys
import zlib


HEADER_SIZE = 32
IMAGE_SIZE = 32768
LIVE_SIZE = 64
CRASH2_SIZE = 608
RECOVERY_SIZE = 64
JOURNAL_SIZE = 64
LIVE_OFFSET = IMAGE_SIZE - LIVE_SIZE
CRASH2_OFFSET = LIVE_OFFSET - CRASH2_SIZE
RECOVERY_OFFSET = CRASH2_OFFSET - RECOVERY_SIZE
JOURNAL_OFFSET = RECOVERY_OFFSET - JOURNAL_SIZE
MAGIC = b"T64HW02\0"
LIVE_MAGIC = b"T64LIVE1"
CRASH1_MAGIC = b"T64CRSH1"
CRASH2_MAGIC = b"T64CRSH2"
RECOVERY_MAGIC = b"T64RCV1"
JOURNAL_MAGIC = b"T6RJ"
DONE = 0x444F4E45
RUN = 0x52554E21
PART = 0x50415254

LIVE_STAGES = {
    0: "none",
    1: "startup",
    10: "prefill",
    20: "decode_step",
    21: "decode_layer",
    22: "decode_head",
    23: "decode_done",
    30: "benchmark_case",
    31: "rsp_probe",
    255: "error",
}

U05_RSP_PROBE_STEPS = {
    1: "before_vec_init",
    2: "after_vec_init",
    3: "after_alloc",
    4: "before_production_overlay_init",
    5: "after_production_overlay_init",
    6: "before_probe_overlay_init",
    7: "after_probe_overlay_init",
    8: "before_reference_submit",
    9: "after_reference_submit",
    10: "after_reference_wait",
    11: "before_preload_submit",
    12: "after_preload_submit",
    13: "after_preload_wait",
    14: "before_compute_submit",
    15: "after_compute_submit",
    16: "after_compute_wait",
    17: "before_store_submit",
    18: "after_store_submit",
    19: "after_store_wait",
    20: "after_row_log",
}


RECORD_TAGS = {
    "T64BENCH", "T64HW", "META", "NOTE", "CPU_FIELDS", "MEM_FIELDS",
    "PI_ALIGN_FIELDS", "CPU", "MEM", "CACHE", "CACHE_CURVE", "PI_ALIGN", "PI_OVERLAP", "OVERLAP",
    "PI_FIELDS", "PI_DECODE_FIELDS", "PI_CONFIG", "PI_BLOCK", "PI_DECODE_SLABS", "MODEL_PI",
    "UI_STATUS", "UI_STATUS_SUMMARY", "STATUS", "ERROR", "RECURRENT", "PACKED", "MOE", "ATTENTION", "FOOTPRINT",
    "FFN_TOPOLOGY", "LOOPED_DEPTH", "VOCAB_HEAD", "LOCAL_MIXER", "LINEAR_STATE", "MTP_VERIFY", "ARCH_MOTIF", "LAYER_ARCHETYPE", "RDRAM_TUNING", "RDRAM_TUNING_CANDIDATE", "RDRAM_TUNING_RESULT", "RDRAM_TUNING_FINAL", "RDRAM_TUNE_RAM", "RDRAM_TUNE_PI", "RDRAM_TUNE_OVERLAP", "RDRAM_TUNE_MODEL",
    "PI_RAW_SIZE", "PI_RAW_ALIGN_SUMMARY", "PI_RAW_ALIGN_SERIES", "PI_RAW_PATTERN",
    "PI_RDRAM_EDGE", "PI_RDRAM_EDGE_REFERENCE",
    "PI_TRANSACTION_SCALE", "PI_TRANSACTION_ALIGNMENT", "PI_SOURCE_ROW",
    "PI_SOURCE_DECODE64K",
    "PI_OVERFETCH", "PI_POSTSTATE", "PI_WATCHDOG", "PI_FRONTIER", "PI_FRONTIER_BURNIN", "PI_FRONTIER_BEST",
    "PI_FRONTIER_REFERENCE", "PI_FRONTIER_REFERENCE_FAIL", "PI_FRONTIER_CONSTRAINT_REFERENCE", "PI_FRONTIER_CONSTRAINT_FAIL", "PI_FRONTIER_COMBO_START", "PI_FRONTIER_NO_BENEFIT", "PI_FRONTIER_HEARTBEAT", "PI_FRONTIER_NEIGHBORHOOD", "PI_WATCHDOG",
    "SP_DMA", "TERNARY_RSP", "RSP_COMPUTE", "RSP_SYNC_BASELINE", "CPU_RSP_OVERLAP_FIELDS", "CPU_RSP_OVERLAP", "RDRAM_CONTENTION", "PI_SP_CONTENTION_SETUP", "PI_SP_CONTENTION", "CPU_PI_CONTENTION_SETUP", "CPU_PI_CONTENTION", "MOE_DMA_ALIGNMENT", "BURNIN_BEGIN", "BURNIN_PROGRESS", "BURNIN_RECURRENCE",
    "PA_SUMMARY", "PB_PILOT", "PB_STAGE", "PB_STAGE_ATTEMPT", "PB_STAGE_FINAL", "PB_STAGE_SUMMARY", "PB_RSP_CAL", "PB_PILOT_VERIFY", "PC_SAMPLE", "PC_PI_BASE", "PC_PI_ONLY",
}

COST_PRIMITIVE_SEMANTICS = {
    "PI_SLAB_FETCH": ("bytes", "pi_issue_to_observed_completion"),
    "CPU_ACTIVATION_QUANTIZATION": ("bytes_rw", "cpu_elapsed"),
    "SP_DMA_ACTIVATION_TO_DMEM": ("bytes", "sp_dma_issue_to_completion"),
    "SP_DMA_WEIGHT_TO_DMEM": ("bytes", "sp_dma_issue_to_completion"),
    "RSP_GEMV_CHUNK": ("macs", "rsp_submit_to_observed_drain"),
    "SP_DMA_GROUP_DOT_TO_RDRAM": ("bytes", "sp_dma_issue_to_completion"),
    "CPU_RSP_WAIT_AND_INVALIDATE": ("bytes", "cpu_elapsed"),
    "CPU_AFFINE_EPILOGUE": ("bytes_rw", "cpu_elapsed"),
}
COST_PRIMITIVE_REVISION2_SEMANTICS = {
    "PI_SLAB_FETCH": "pi_chunk_sequence_issue_to_observed_completion",
}
COST_PRIMITIVE_WORK_BOUNDARIES = {
    "PI_SLAB_FETCH": {"pi_dma_to_rdram"},
    "CPU_ACTIVATION_QUANTIZATION": {"cpu_quantize_and_group_sum"},
    "SP_DMA_ACTIVATION_TO_DMEM": {"sp_dma_transfer"},
    "SP_DMA_WEIGHT_TO_DMEM": {"sp_dma_transfer"},
    "RSP_GEMV_CHUNK": {
        "gemv_command_including_internal_sp_dma",
        "rsp_vector_dot_compute_only",
    },
    "SP_DMA_GROUP_DOT_TO_RDRAM": {"sp_dma_transfer"},
    "CPU_RSP_WAIT_AND_INVALIDATE": {"drained_rsp_wait_plus_invalidate"},
    "CPU_AFFINE_EPILOGUE": {"cpu_affine_epilogue"},
}
SP_DMA_COST_EVENTS = {
    "SP_DMA_ACTIVATION_TO_DMEM",
    "SP_DMA_WEIGHT_TO_DMEM",
    "SP_DMA_GROUP_DOT_TO_RDRAM",
}


def _cost_row_attributes(fields, line_number):
    attributes = {}
    for field in fields:
        key, separator, value = field.partition("=")
        if not separator or not key or key in attributes:
            raise ValueError(
                f"invalid COST_PRIMITIVE field at line {line_number}: {field!r}"
            )
        attributes[key] = value
    return attributes


def _uint32_field(attributes, key, line_number, *, positive=False):
    try:
        value = int(attributes[key], 0)
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"COST_PRIMITIVE line {line_number} has invalid {key}"
        ) from exc
    if value < (1 if positive else 0) or value > 0xFFFFFFFF:
        raise ValueError(f"COST_PRIMITIVE line {line_number} has invalid {key}")
    return value


def _validate_cost_primitive(attributes, line_number, revision=1):
    event_kind = attributes.get("event_kind")
    semantics = COST_PRIMITIVE_SEMANTICS.get(event_kind)
    if semantics is None:
        raise ValueError(
            f"COST_PRIMITIVE line {line_number} has unsupported event_kind {event_kind!r}"
        )
    feature_kind, duration_semantics = semantics
    if revision >= 2:
        duration_semantics = COST_PRIMITIVE_REVISION2_SEMANTICS.get(
            event_kind, duration_semantics
        )
    if attributes.get("feature_kind") != feature_kind:
        raise ValueError(
            f"COST_PRIMITIVE line {line_number} has invalid feature_kind for {event_kind}"
        )
    if attributes.get("duration_semantics") != duration_semantics:
        raise ValueError(
            f"COST_PRIMITIVE line {line_number} has invalid duration semantics for {event_kind}"
        )
    if revision >= 4:
        work_boundary = attributes.get("work_boundary")
        if work_boundary not in COST_PRIMITIVE_WORK_BOUNDARIES[event_kind]:
            raise ValueError(
                f"COST_PRIMITIVE line {line_number} has invalid work_boundary for {event_kind}"
            )
    feature_value = _uint32_field(attributes, "feature_value", line_number, positive=True)
    lower = _uint32_field(attributes, "duration_lower_ticks", line_number, positive=True)
    upper = _uint32_field(attributes, "duration_upper_ticks", line_number, positive=True)
    start = _uint32_field(attributes, "raw_start_counter", line_number)
    issue = _uint32_field(attributes, "raw_issue_counter", line_number)
    end = _uint32_field(attributes, "raw_end_counter", line_number)
    _uint32_field(attributes, "sample", line_number)
    if upper < lower:
        raise ValueError(f"COST_PRIMITIVE line {line_number} has inverted duration bounds")
    if upper != ((end - start) & 0xFFFFFFFF):
        raise ValueError(
            f"COST_PRIMITIVE line {line_number} duration upper bound disagrees with raw counters"
        )
    if lower != ((end - issue) & 0xFFFFFFFF):
        raise ValueError(
            f"COST_PRIMITIVE line {line_number} duration lower bound disagrees with raw counters"
        )
    if revision >= 4 and (event_kind == "PI_SLAB_FETCH" or event_kind in SP_DMA_COST_EVENTS):
        rdram_mod16 = _uint32_field(attributes, "rdram_mod_16", line_number)
        if rdram_mod16 not in {0, 8}:
            raise ValueError(
                f"COST_PRIMITIVE line {line_number} has unsupported RDRAM alignment"
            )
        if event_kind in SP_DMA_COST_EVENTS:
            rsp_dmem_mod16 = _uint32_field(
                attributes, "rsp_dmem_mod_16", line_number
            )
            if rsp_dmem_mod16 != 0:
                raise ValueError(
                    f"COST_PRIMITIVE line {line_number} has unsupported RSP DMEM alignment"
                )
    if event_kind == "RSP_GEMV_CHUNK":
        kernel_id = attributes.get("kernel_id", "")
        prefix = "t64:kernel:v1:"
        if (
            not kernel_id.startswith(prefix)
            or len(kernel_id) != len(prefix) + 24
            or any(char not in "0123456789abcdef" for char in kernel_id[len(prefix):])
        ):
            raise ValueError(
                f"COST_PRIMITIVE line {line_number} lacks the exact stable RSP kernel_id"
            )
    return event_kind, feature_value


def parse_payload(payload: bytes, marker: int):
    if not payload:
        raise ValueError("empty telemetry payload")
    try:
        text = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"payload is not valid UTF-8: {exc}") from exc
    if "\0" in text:
        raise ValueError("payload contains an embedded NUL byte")
    if not text.endswith("\n"):
        raise ValueError("payload does not end at a complete newline-delimited record")

    rows = text.splitlines()
    record_count = 0
    statuses = set()
    schema = None
    block_cases = 0
    slab_replays = 0
    recurrent_cases = 0
    packed_cases = 0
    moe_cases = 0
    attention_cases = 0
    ffn_topology_cases = 0
    looped_depth_cases = 0
    vocab_head_cases = 0
    local_mixer_cases = 0
    linear_state_cases = 0
    mtp_verify_cases = 0
    layer_archetype_cases = 0
    rdram_tuning_results = 0
    watchdog_cases = 0
    cpu_rsp_overlap_cases = 0
    rdram_contention_cases = 0
    pi_sp_contention_cases = 0
    pi_sp_guard_rows = 0
    pi_sp_guard_failures = 0
    pi_sp_sources = set()
    pi_sp_setup_rows = []
    cpu_pi_contention_cases = 0
    cpu_pi_guard_rows = 0
    cpu_pi_guard_failures = 0
    cpu_pi_sources = set()
    cpu_pi_setup_rows = []
    overlap_revision = 1
    cost_primitive_samples = {kind: [] for kind in COST_PRIMITIVE_SEMANTICS}
    cost_primitive_revision = None
    cost_primitive_scope = "all"
    cost_primitive_verifications = []
    pi_rdram_edge_cases = 0
    pi_rdram_edge_failures = 0
    pi_transaction_scale_cases = 0
    pi_transaction_alignment_cases = 0
    pi_transaction_failures = 0
    pi_source_row_cases = 0
    pi_source_row_failures = 0
    pi_source_decode64k_cases = 0
    pi_source_decode64k_failures = 0
    pi_source_decode64k_crossing_cases = 0
    pi_research_revision = None
    falcon_verify_results = []
    falcon_model_outputs = []
    falcon_text_done = []
    bench_events = set()
    resource_overlap_included = False
    runtime_profile_fields = {}
    runtime_profile_capture = None
    for line_number, row in enumerate(rows, start=1):
        if not row:
            raise ValueError(f"blank record at line {line_number}")
        fields = row.split(",")
        tag = fields[0]
        if tag not in RECORD_TAGS:
            raise ValueError(f"unknown record tag {tag!r} at line {line_number}")
        record_count += 1
        if tag == "T64HW" and len(fields) >= 2 and fields[1] == "TRUNCATED":
            raise ValueError("payload contains a T64HW,TRUNCATED row")
        if tag == "META":
            for field in fields[1:]:
                key, separator, value = field.partition("=")
                if separator and key == "resource_overlap":
                    if value not in {"0", "1"}:
                        raise ValueError(
                            f"invalid META resource_overlap at line {line_number}"
                        )
                    resource_overlap_included = value == "1"
                elif separator and key == "hardware_profile_capture":
                    if value not in {"runtime_registers_v1", "runtime_registers_v2"}:
                        raise ValueError(
                            f"unsupported runtime profile capture at line {line_number}"
                        )
                    if runtime_profile_capture not in {None, value}:
                        raise ValueError("conflicting runtime profile capture versions")
                    runtime_profile_capture = value
                elif separator and key == "overlap_revision":
                    try:
                        overlap_revision = int(value, 0)
                    except ValueError as exc:
                        raise ValueError(
                            f"invalid META overlap_revision at line {line_number}"
                        ) from exc
                    if overlap_revision not in {1, 2, 3}:
                        raise ValueError(
                            f"unsupported schema-16 overlap revision {overlap_revision}"
                        )
                elif separator and key == "research_revision":
                    try:
                        revision = int(value, 0)
                    except ValueError as exc:
                        raise ValueError(
                            f"invalid research_revision at line {line_number}"
                        ) from exc
                    if pi_research_revision not in {None, revision}:
                        raise ValueError("conflicting PI research revisions")
                    pi_research_revision = revision
                elif separator and key == "cost_primitive_revision":
                    try:
                        revision = int(value, 0)
                    except ValueError as exc:
                        raise ValueError(
                            f"invalid cost_primitive_revision at line {line_number}"
                        ) from exc
                    if revision not in {1, 2, 3, 4}:
                        raise ValueError(
                            f"unsupported schema-17 cost primitive revision {revision}"
                        )
                    if cost_primitive_revision not in {None, revision}:
                        raise ValueError("conflicting cost primitive revisions")
                    cost_primitive_revision = revision
                elif separator and key == "cost_primitive_scope":
                    allowed_scopes = {
                        "all", "pi_small", "pi_large", "sp_in", "sp_out",
                        "cpu_rsp", "rsp_compute",
                    }
                    if value not in allowed_scopes:
                        raise ValueError(
                            f"unsupported cost primitive scope {value!r} "
                            f"at line {line_number}"
                        )
                    if cost_primitive_scope not in {"all", value}:
                        raise ValueError("conflicting cost primitive scopes")
                    cost_primitive_scope = value
                elif separator and (
                    key.startswith("dom1_")
                    or key.startswith("ri_")
                    or key in {
                        "cp0_prid", "cp1_fcr0", "count_clock_domain",
                        "count_rate_source", "count_nominal_ticks_per_second",
                        "count_calibration_id",
                    }
                ):
                    previous = runtime_profile_fields.get(key)
                    if previous is not None and previous != value:
                        raise ValueError(
                            f"conflicting META runtime register {key!r}"
                        )
                    runtime_profile_fields[key] = value
                if field.startswith("schema="):
                    val = field.partition("=")[2]
                    if val == "e2e_decoder_v1":
                        continue
                    try:
                        candidate = int(val)
                    except ValueError as exc:
                        raise ValueError(f"invalid META schema at line {line_number}") from exc
                    if candidate not in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24):
                        raise ValueError(f"unsupported telemetry schema {candidate}")
                    if schema is not None and schema != candidate:
                        raise ValueError("payload contains conflicting META schemas")
                    schema = candidate
        elif tag == "T64BENCH" and len(fields) >= 2:
            if len(fields) >= 3:
                bench_events.add((fields[1], fields[2]))
            if fields[1] == "FALCON_VERIFY_RESULT":
                falcon_verify_results.append(
                    _cost_row_attributes(fields[2:], line_number)
                )
                continue
            if fields[1] == "MODEL_OUTPUT":
                falcon_model_outputs.append(
                    _cost_row_attributes(fields[2:], line_number)
                )
                continue
            if fields[1] == "SMOL_TEXT_DONE":
                falcon_text_done.append(
                    _cost_row_attributes(fields[2:], line_number)
                )
                continue
            if fields[1] == "COST_PRIMITIVE_VERIFY":
                attributes = _cost_row_attributes(fields[2:], line_number)
                if attributes.get("event_kind") != "PI_SLAB_FETCH":
                    raise ValueError(
                        f"COST_PRIMITIVE_VERIFY line {line_number} has unsupported event_kind"
                    )
                try:
                    feature_value = int(attributes["feature_value"], 0)
                    sample = int(attributes["sample"], 0)
                    expected_signature = int(attributes["expected_signature"], 16)
                    observed_signature = int(attributes["observed_signature"], 16)
                    match = int(attributes["match"], 0)
                    chunk_count = int(attributes["chunk_count"], 0)
                    guard_ok = int(attributes["guard_ok"], 0)
                    rdram_mod16 = (
                        int(attributes["rdram_mod_16"], 0)
                        if "rdram_mod_16" in attributes else None
                    )
                except (KeyError, ValueError) as exc:
                    raise ValueError(
                        f"invalid COST_PRIMITIVE_VERIFY row at line {line_number}"
                    ) from exc
                if (
                    feature_value <= 0
                    or sample < 0
                    or sample > 0xFFFFFFFF
                    or expected_signature < 0
                    or expected_signature > 0xFFFFFFFF
                    or observed_signature < 0
                    or observed_signature > 0xFFFFFFFF
                    or match not in {0, 1}
                    or chunk_count <= 0
                    or chunk_count > 0xFFFFFFFF
                    or guard_ok not in {0, 1}
                    or (rdram_mod16 is not None and rdram_mod16 not in {0, 8})
                ):
                    raise ValueError(
                        f"invalid COST_PRIMITIVE_VERIFY values at line {line_number}"
                    )
                cost_primitive_verifications.append(
                    (
                        feature_value,
                        sample,
                        expected_signature,
                        observed_signature,
                        match,
                        chunk_count,
                        guard_ok,
                        rdram_mod16,
                    )
                )
                continue
            if fields[1] != "COST_PRIMITIVE":
                continue
            attributes = _cost_row_attributes(fields[2:], line_number)
            event_kind, feature_value = _validate_cost_primitive(
                attributes, line_number, cost_primitive_revision or 1
            )
            if event_kind == "RSP_GEMV_CHUNK" and (cost_primitive_revision or 1) >= 4:
                boundary = attributes.get("work_boundary")
                if cost_primitive_scope == "rsp_compute":
                    if boundary != "rsp_vector_dot_compute_only":
                        raise ValueError(
                            "schema-17 rsp_compute scope requires compute-only RSP boundary"
                        )
                    try:
                        probe_chunk_rows = int(attributes["probe_chunk_rows"], 0)
                        probe_group_columns = int(attributes["probe_group_columns"], 0)
                        verify_match = int(attributes["verify_match"], 0)
                    except (KeyError, ValueError) as exc:
                        raise ValueError(
                            "schema-17 rsp_compute scope requires exact probe geometry and verification"
                        ) from exc
                    if (
                        probe_chunk_rows != 32
                        or probe_group_columns != 64
                        or verify_match != 1
                    ):
                        raise ValueError(
                            "schema-17 rsp_compute scope failed geometry/correctness validation"
                        )
                elif boundary != "gemv_command_including_internal_sp_dma":
                    raise ValueError(
                        "schema-17 non-rsp_compute scope requires composite RSP boundary"
                    )
            cost_primitive_samples[event_kind].append(
                (
                    feature_value,
                    int(attributes["sample"], 0),
                    (
                        int(attributes["rdram_mod_16"], 0)
                        if (event_kind == "PI_SLAB_FETCH" or event_kind in SP_DMA_COST_EVENTS)
                        and "rdram_mod_16" in attributes
                        else None
                    ),
                )
            )
        elif tag == "STATUS" and len(fields) >= 3:
            statuses.add((fields[1], fields[2]))
        elif tag == "CPU_RSP_OVERLAP":
            cpu_rsp_overlap_cases += 1
        elif tag == "RDRAM_CONTENTION" and "mode=" in row:
            rdram_contention_cases += 1
        elif tag == "PI_SP_CONTENTION_SETUP":
            attributes = {}
            for field in fields[1:]:
                key, separator, value = field.partition("=")
                if not separator or not key or key in attributes:
                    raise ValueError(
                        f"invalid PI_SP_CONTENTION_SETUP field at line {line_number}: {field!r}"
                    )
                attributes[key] = value
            pi_sp_setup_rows.append((line_number, attributes))
        elif tag == "PI_SP_CONTENTION" and "mode=" in row:
            pi_sp_contention_cases += 1
            attributes = {}
            for field in fields[1:]:
                key, separator, value = field.partition("=")
                if separator and key:
                    attributes[key] = value
            if attributes.get("mode") in {"pi_only", "pi_plus_sp_dma"}:
                if "guard_ok" in attributes:
                    pi_sp_guard_rows += 1
                    try:
                        guard_ok = int(attributes["guard_ok"], 0)
                    except ValueError as exc:
                        raise ValueError(
                            f"invalid PI/SP guard_ok at line {line_number}"
                        ) from exc
                    if guard_ok != 1:
                        pi_sp_guard_failures += 1
                if "source" in attributes:
                    try:
                        pi_sp_sources.add(int(attributes["source"], 16))
                    except ValueError as exc:
                        raise ValueError(
                            f"invalid PI/SP source at line {line_number}"
                        ) from exc
        elif tag == "CPU_PI_CONTENTION_SETUP":
            attributes = {}
            for field in fields[1:]:
                key, separator, value = field.partition("=")
                if not separator or not key or key in attributes:
                    raise ValueError(
                        f"invalid CPU_PI_CONTENTION_SETUP field at line {line_number}: {field!r}"
                    )
                attributes[key] = value
            cpu_pi_setup_rows.append((line_number, attributes))
        elif tag == "CPU_PI_CONTENTION" and "mode=" in row:
            cpu_pi_contention_cases += 1
            attributes = {}
            for field in fields[1:]:
                key, separator, value = field.partition("=")
                if separator and key:
                    attributes[key] = value
            if attributes.get("mode") in {"pi_only", "cpu_plus_pi"}:
                if "guard_ok" in attributes:
                    cpu_pi_guard_rows += 1
                    try:
                        guard_ok = int(attributes["guard_ok"], 0)
                    except ValueError as exc:
                        raise ValueError(
                            f"invalid CPU/PI guard_ok at line {line_number}"
                        ) from exc
                    if guard_ok != 1:
                        cpu_pi_guard_failures += 1
                if "source" in attributes:
                    try:
                        cpu_pi_sources.add(int(attributes["source"], 16))
                    except ValueError as exc:
                        raise ValueError(
                            f"invalid CPU/PI source at line {line_number}"
                        ) from exc
        elif tag == "PI_BLOCK" and len(fields) >= 3 and fields[1] != "ERROR":
            block_cases += 1
        elif tag == "PI_DECODE_SLABS" and len(fields) >= 3 and fields[1] != "ERROR":
            slab_replays += 1
        elif tag == "RECURRENT" and len(fields) >= 3:
            recurrent_cases += 1
        elif tag == "PACKED" and len(fields) >= 3:
            packed_cases += 1
        elif tag == "MOE" and len(fields) >= 2 and "mode=" in row:
            moe_cases += 1
        elif tag == "ATTENTION" and len(fields) >= 2 and "shape=" in row:
            attention_cases += 1
        elif tag == "FFN_TOPOLOGY" and len(fields) >= 2:
            ffn_topology_cases += 1
        elif tag == "LOOPED_DEPTH" and len(fields) >= 2:
            looped_depth_cases += 1
        elif tag == "VOCAB_HEAD" and len(fields) >= 2:
            vocab_head_cases += 1
        elif tag == "LOCAL_MIXER" and len(fields) >= 2:
            local_mixer_cases += 1
        elif tag == "LINEAR_STATE" and len(fields) >= 2:
            linear_state_cases += 1
        elif tag == "MTP_VERIFY" and len(fields) >= 2:
            mtp_verify_cases += 1
        elif tag == "LAYER_ARCHETYPE" and len(fields) >= 2 and "name=" in row:
            layer_archetype_cases += 1
        elif tag == "RDRAM_TUNING_RESULT" and len(fields) >= 2:
            rdram_tuning_results += 1
        elif tag == "PI_WATCHDOG" and len(fields) >= 2:
            watchdog_cases += 1
        elif tag == "PI_RDRAM_EDGE":
            pi_rdram_edge_cases += 1
            attributes = _cost_row_attributes(fields[1:], line_number)
            if (
                attributes.get("match") != "1"
                or attributes.get("dma_ok") != "1"
                or attributes.get("pre_guard_changes") != "0"
                or attributes.get("post_guard_changes") != "0"
                or attributes.get("mismatch_bytes") != "0"
            ):
                pi_rdram_edge_failures += 1
        elif tag == "PI_TRANSACTION_SCALE":
            pi_transaction_scale_cases += 1
            attributes = _cost_row_attributes(fields[1:], line_number)
            if (
                attributes.get("match") != "1"
                or attributes.get("pre_guard_changes") != "0"
                or attributes.get("post_guard_changes") != "0"
                or attributes.get("mismatch_bytes") != "0"
            ):
                pi_transaction_failures += 1
        elif tag == "PI_TRANSACTION_ALIGNMENT":
            pi_transaction_alignment_cases += 1
            attributes = _cost_row_attributes(fields[1:], line_number)
            if (
                attributes.get("match") != "1"
                or attributes.get("pre_guard_changes") != "0"
                or attributes.get("post_guard_changes") != "0"
                or attributes.get("mismatch_bytes") != "0"
            ):
                pi_transaction_failures += 1
        elif tag == "PI_SOURCE_ROW":
            pi_source_row_cases += 1
            attributes = _cost_row_attributes(fields[1:], line_number)
            if (
                attributes.get("match") != "1"
                or attributes.get("pre_guard_changes") != "0"
                or attributes.get("post_guard_changes") != "0"
                or attributes.get("mismatch_bytes") != "0"
            ):
                pi_source_row_failures += 1
        elif tag == "PI_SOURCE_DECODE64K":
            pi_source_decode64k_cases += 1
            attributes = _cost_row_attributes(fields[1:], line_number)
            if attributes.get("crosses_64k") == "1":
                pi_source_decode64k_crossing_cases += 1
            if (
                attributes.get("match") != "1"
                or attributes.get("dma_ok") != "1"
                or attributes.get("pre_guard_changes") != "0"
                or attributes.get("post_guard_changes") != "0"
                or attributes.get("mismatch_bytes") != "0"
            ):
                pi_source_decode64k_failures += 1

    if not record_count:
        raise ValueError("payload has no telemetry records")
    falcon_verify_payload = bool(
        falcon_verify_results or falcon_model_outputs or falcon_text_done
    )
    if marker == DONE:
        if schema is None and falcon_verify_payload:
            if not falcon_verify_results:
                raise ValueError(
                    "complete Falcon verification lacks FALCON_VERIFY_RESULT"
                )
            result_values = {
                (
                    row.get("generated"),
                    row.get("prompt_tokens"),
                    row.get("golden_match"),
                )
                for row in falcon_verify_results
            }
            if result_values != {("24", "14", "1")}:
                raise ValueError(
                    "complete Falcon verification has inconsistent or failing "
                    f"FALCON_VERIFY_RESULT rows: {sorted(result_values)}"
                )
            if not falcon_text_done:
                raise ValueError(
                    "complete Falcon verification lacks SMOL_TEXT_DONE"
                )
            text_done_values = {
                (row.get("generated"), row.get("prompt_tokens"))
                for row in falcon_text_done
            }
            if text_done_values != {("24", "14")}:
                raise ValueError(
                    "complete Falcon verification has inconsistent SMOL_TEXT_DONE "
                    f"rows: {sorted(text_done_values)}"
                )
            if not falcon_model_outputs:
                raise ValueError(
                    "complete Falcon verification lacks MODEL_OUTPUT"
                )
            output_values = {
                (row.get("token_count"), row.get("token_fnv1a32"))
                for row in falcon_model_outputs
            }
            if len(output_values) != 1:
                raise ValueError(
                    "complete Falcon verification has inconsistent MODEL_OUTPUT "
                    f"rows: {sorted(output_values)}"
                )
            token_count, token_hash = next(iter(output_values))
            if token_count != "24":
                raise ValueError(
                    "complete Falcon verification MODEL_OUTPUT token_count is not 24"
                )
            try:
                parsed_hash = int(token_hash or "", 16)
            except ValueError as exc:
                raise ValueError(
                    "complete Falcon verification has invalid token_fnv1a32"
                ) from exc
            if parsed_hash < 0 or parsed_hash > 0xFFFFFFFF:
                raise ValueError(
                    "complete Falcon verification has invalid token_fnv1a32"
                )
            required_statuses = {
                ("actual_decode", "passed"),
                ("capture", "passed"),
                ("model_pi_suite", "skipped_hardware_verification"),
            }
            missing_statuses = sorted(required_statuses - statuses)
            if missing_statuses:
                raise ValueError(
                    "complete Falcon verification lacks terminal statuses: "
                    f"{missing_statuses}"
                )
            required_events = {
                ("SMOL_RUN_DONE", "1"),
                ("FALCON_DECODER_DONE", "1"),
            }
            missing_events = sorted(required_events - bench_events)
            if missing_events:
                raise ValueError(
                    "complete Falcon verification lacks terminal events: "
                    f"{missing_events}"
                )
        elif schema is None:
            raise ValueError("complete payload has no supported META schema")
        if schema == 1:
            pass
        elif schema == 2:
            required = {
                ("overall", "passed"), ("memory_suite", "passed"),
                ("pi_overlap_suite", "passed"), ("pi_alignment_suite", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-2 capture lacks passing statuses: {missing}")
        elif schema == 3:
            required = {
                ("capture", "passed"), ("actual_decode", "passed"),
                ("model_pi_suite", "passed"), ("model_pi_overall", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-3 capture lacks passing statuses: {missing}")
            if block_cases != 60 or slab_replays != 4:
                raise ValueError(
                    "complete schema-3 capture requires 60 PI_BLOCK cases and 4 "
                    f"PI_DECODE_SLABS replays; found {block_cases} and {slab_replays}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("MODEL_PI_DONE", "1") not in bench_events:
                raise ValueError("complete schema-3 capture lacks T64BENCH,MODEL_PI_DONE,1")
            if ("SMOL_RUN_DONE", "1") not in bench_events:
                raise ValueError("complete schema-3 capture lacks T64BENCH,SMOL_RUN_DONE,1")
        elif schema == 4:
            required = {
                ("codesign_probe", "passed"), ("recurrent_i16", "passed"),
                ("recurrent_i8", "passed"), ("packed_formats", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-4 capture lacks passing statuses: {missing}")
            if recurrent_cases != 8 or packed_cases != 6:
                raise ValueError(
                    "complete schema-4 capture requires 8 recurrent cases and 6 packed-format cases; "
                    f"found {recurrent_cases} and {packed_cases}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("CODESIGN_PROBES_DONE", "1") not in bench_events:
                raise ValueError("complete schema-4 capture lacks T64BENCH,CODESIGN_PROBES_DONE,1")
        elif schema == 5:
            required = {
                ("codesign_probe", "passed"), ("recurrent_i16", "passed"),
                ("recurrent_i8", "passed"), ("packed_formats", "passed"),
                ("moe_access", "passed"), ("attention_scaling", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-5 capture lacks passing statuses: {missing}")
            if recurrent_cases != 8 or packed_cases != 6 or moe_cases != 4 or attention_cases != 8:
                raise ValueError(
                    "complete schema-5 capture requires 8 recurrent cases, 6 packed-format cases, "
                    "4 MoE cases, and 8 attention cases; found "
                    f"{recurrent_cases}, {packed_cases}, {moe_cases}, and {attention_cases}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("CODESIGN_PROBES_DONE", "1") not in bench_events:
                raise ValueError("complete schema-5 capture lacks T64BENCH,CODESIGN_PROBES_DONE,1")
        elif schema == 8:
            required = {
                ("codesign_probe", "passed"), ("recurrent_i16", "passed"),
                ("recurrent_i8", "passed"), ("packed_formats", "passed"),
                ("moe_access", "passed"), ("attention_scaling", "passed"),
                ("ffn_topology", "passed"), ("looped_depth", "passed"),
                ("vocab_head", "passed"), ("architecture_motifs", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-8 capture lacks passing statuses: {missing}")
            if (recurrent_cases != 8 or packed_cases != 6 or moe_cases != 4
                    or attention_cases != 8 or ffn_topology_cases != 2
                    or looped_depth_cases != 2 or vocab_head_cases != 6):
                raise ValueError(
                    "complete schema-8 capture requires 8 recurrent, 6 packed, 4 MoE, "
                    "8 attention, 2 FFN topology, 2 looped-depth, and 6 vocab-head cases; "
                    f"found {recurrent_cases}, {packed_cases}, {moe_cases}, "
                    f"{attention_cases}, {ffn_topology_cases}, {looped_depth_cases}, "
                    f"and {vocab_head_cases}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("CODESIGN_PROBES_DONE", "1") not in bench_events:
                raise ValueError("complete schema-8 capture lacks T64BENCH,CODESIGN_PROBES_DONE,1")
        elif schema == 9:
            required = {
                ("codesign_probe", "passed"), ("recurrent_i16", "passed"),
                ("recurrent_i8", "passed"), ("packed_formats", "passed"),
                ("moe_access", "passed"), ("attention_scaling", "passed"),
                ("ffn_topology", "passed"), ("looped_depth", "passed"),
                ("vocab_head", "passed"), ("local_mixer", "passed"),
                ("linear_state", "passed"), ("mtp_verify", "passed"),
                ("architecture_motifs", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-9 capture lacks passing statuses: {missing}")
            if (recurrent_cases != 8 or packed_cases != 6 or moe_cases != 4
                    or attention_cases != 8 or ffn_topology_cases != 2
                    or looped_depth_cases != 2 or vocab_head_cases != 6
                    or local_mixer_cases != 2 or linear_state_cases != 2
                    or mtp_verify_cases != 4):
                raise ValueError(
                    "complete schema-9 capture requires 8 recurrent, 6 packed, 4 MoE, "
                    "8 attention, 2 FFN topology, 2 looped-depth, 6 vocab-head, "
                    "2 local-mixer, 2 linear-state, and 4 MTP verification cases; "
                    f"found {recurrent_cases}, {packed_cases}, {moe_cases}, "
                    f"{attention_cases}, {ffn_topology_cases}, {looped_depth_cases}, "
                    f"{vocab_head_cases}, {local_mixer_cases}, {linear_state_cases}, "
                    f"and {mtp_verify_cases}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("CODESIGN_PROBES_DONE", "1") not in bench_events:
                raise ValueError("complete schema-9 capture lacks T64BENCH,CODESIGN_PROBES_DONE,1")
        elif schema == 10:
            required = {
                ("layer_archetype_gated_ffn", "passed"),
                ("layer_archetypes", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-10 capture lacks passing statuses: {missing}")
            if layer_archetype_cases != 1:
                raise ValueError(
                    "complete schema-10 capture requires one layer archetype case; "
                    f"found {layer_archetype_cases}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("LAYER_ARCHETYPES_DONE", "1") not in bench_events:
                raise ValueError(
                    "complete schema-10 capture lacks T64BENCH,LAYER_ARCHETYPES_DONE,1"
                )
        elif schema == 11:
            required = {
                ("rdram_tuning_baseline", "passed"),
                ("rdram_tuning", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-11 capture lacks passing statuses: {missing}")
            if rdram_tuning_results < 2:
                raise ValueError(
                    "complete schema-11 capture requires baseline plus at least one "
                    f"candidate result; found {rdram_tuning_results}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("RDRAM_TUNING_DONE", "1") not in bench_events:
                raise ValueError(
                    "complete schema-11 capture lacks T64BENCH,RDRAM_TUNING_DONE,1"
                )
        elif schema == 12:
            required = {
                ("layer_archetype_gated_ffn", "passed"),
                ("layer_archetype_recurrent", "passed"),
                ("layer_archetype_looped_depth", "passed"),
                ("layer_archetypes", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-12 capture lacks passing statuses: {missing}")
            if layer_archetype_cases != 4:
                raise ValueError(
                    "complete schema-12 capture requires four layer archetype cases; "
                    f"found {layer_archetype_cases}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("LAYER_ARCHETYPES_DONE", "1") not in bench_events:
                raise ValueError(
                    "complete schema-12 capture lacks T64BENCH,LAYER_ARCHETYPES_DONE,1"
                )
        elif schema == 13:
            required = {
                ("layer_archetype_gated_ffn", "passed"),
                ("layer_archetype_recurrent", "passed"),
                ("layer_archetype_looped_depth", "passed"),
                ("layer_archetype_hybrid", "passed"),
                ("layer_archetypes", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-13 capture lacks passing statuses: {missing}")
            if layer_archetype_cases != 5:
                raise ValueError(
                    "complete schema-13 capture requires five layer archetype cases; "
                    f"found {layer_archetype_cases}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("LAYER_ARCHETYPES_DONE", "1") not in bench_events:
                raise ValueError(
                    "complete schema-13 capture lacks T64BENCH,LAYER_ARCHETYPES_DONE,1"
                )
        elif schema == 6:
            required = {
                ("pi_calibration", "passed"),
                ("pi_size_sweep", "passed"),
                ("pi_alignment_raw", "passed"),
                ("pi_pattern_sweep", "passed"),
                ("pi_overfetch", "passed"),
                ("pi_poststate", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-6 capture lacks passing statuses: {missing}")
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("PI_CALIBRATION_DONE", "1") not in bench_events:
                raise ValueError("complete schema-6 capture lacks T64BENCH,PI_CALIBRATION_DONE,1")
        elif schema == 7:
            required = {
                ("pi_calibration", "passed"),
                ("pi_frontier_search", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-7 capture lacks passing statuses: {missing}")
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("PI_CALIBRATION_DONE", "1") not in bench_events:
                raise ValueError("complete schema-7 capture lacks T64BENCH,PI_CALIBRATION_DONE,1")
        elif schema == 15:
            burnin_enabled = any(
                row.startswith("META,") and "kind=codesign_probe" in row
                and "burnin=1" in row
                for row in rows
            )
            required = {
                ("codesign_probe", "passed"),
                ("codesign_probe_standard", "passed"),
                ("recurrent_i16", "passed"),
                ("recurrent_i8", "passed"),
                ("packed_formats", "passed"),
                ("moe_access", "passed"),
                ("attention_scaling", "passed"),
                ("ffn_topology", "passed"),
                ("looped_depth", "passed"),
                ("vocab_head", "passed"),
                ("local_mixer", "passed"),
                ("linear_state", "passed"),
                ("mtp_verify", "passed"),
                ("architecture_motifs", "passed"),
            }
            if burnin_enabled:
                required.add(("codesign_burnin", "passed"))
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(
                    f"complete schema-15 capture lacks passing statuses: {missing}"
                )
            expected_moe_cases = 8 if burnin_enabled else 4
            if (recurrent_cases != 8 or packed_cases != 6
                    or moe_cases != expected_moe_cases
                    or attention_cases != 8 or ffn_topology_cases != 2
                    or looped_depth_cases != 2 or vocab_head_cases != 6
                    or local_mixer_cases != 2 or linear_state_cases != 2
                    or mtp_verify_cases != 4):
                raise ValueError(
                    "complete schema-15 capture requires 8 recurrent, 6 packed, "
                    f"{expected_moe_cases} MoE, 8 attention, 2 FFN topology, "
                    "2 looped-depth, 6 vocab-head, 2 local-mixer, 2 linear-state, "
                    "and 4 MTP verification cases; "
                    f"found {recurrent_cases}, {packed_cases}, {moe_cases}, "
                    f"{attention_cases}, {ffn_topology_cases}, {looped_depth_cases}, "
                    f"{vocab_head_cases}, {local_mixer_cases}, {linear_state_cases}, "
                    f"and {mtp_verify_cases}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("CODESIGN_PROBES_DONE", "1") not in bench_events:
                raise ValueError(
                    "complete schema-15 capture lacks T64BENCH,CODESIGN_PROBES_DONE,1"
                )
        elif schema == 16:
            is_u23 = any(row.startswith("META,") and "kind=u23_q1_probe" in row for row in rows)
            is_t64_q1 = any(row.startswith("META,") and "kind=t64_q1_decoder" in row for row in rows)
            if is_u23:
                required = {("u23_q1_probe", "passed")}
                missing = sorted(required - statuses)
                if missing:
                    raise ValueError(
                        f"complete schema-16 u23_q1_probe capture lacks passing statuses: {missing}"
                    )
                bench_events = {
                    (fields[1], fields[2]) for fields in
                    (row.split(",") for row in rows)
                    if len(fields) >= 3 and fields[0] == "T64BENCH"
                }
                if ("U23_Q1_PROBES_DONE", "1") not in bench_events:
                    raise ValueError(
                        "complete schema-16 u23_q1_probe capture lacks "
                        "T64BENCH,U23_Q1_PROBES_DONE,1"
                    )
            elif is_t64_q1:
                required = {("t64_q1_decoder", "passed")}
                missing = sorted(required - statuses)
                if missing:
                    raise ValueError(
                        f"complete schema-16 t64_q1_decoder capture lacks passing statuses: {missing}"
                    )
                bench_events = {
                    (fields[1], fields[2]) for fields in
                    (row.split(",") for row in rows)
                    if len(fields) >= 3 and fields[0] == "T64BENCH"
                }
                if ("T64_Q1_DECODER_DONE", "1") not in bench_events:
                    raise ValueError(
                        "complete schema-16 t64_q1_decoder capture lacks "
                        "T64BENCH,T64_Q1_DECODER_DONE,1"
                    )
            else:
                required = {("resource_overlap", "passed")}
                missing = sorted(required - statuses)
                if missing:
                    raise ValueError(
                        f"complete schema-16 capture lacks passing statuses: {missing}"
                    )
                if cpu_rsp_overlap_cases != 3:
                    raise ValueError(
                        "complete schema-16 capture requires exactly three CPU/RSP "
                        f"overlap samples; found {cpu_rsp_overlap_cases}"
                    )
                if rdram_contention_cases != 45:
                    raise ValueError(
                        "complete schema-16 capture requires exactly 45 RDRAM "
                        f"contention samples; found {rdram_contention_cases}"
                    )
                if pi_sp_contention_cases != 30:
                    raise ValueError(
                        "complete schema-16 capture requires exactly 30 PI/SP "
                        f"contention samples; found {pi_sp_contention_cases}"
                    )
                if overlap_revision >= 2:
                    if len(pi_sp_setup_rows) != 1:
                        raise ValueError(
                            "complete schema-16 revision-2 capture requires exactly one "
                            f"PI_SP_CONTENTION_SETUP row; found {len(pi_sp_setup_rows)}"
                        )
                    setup_line, setup = pi_sp_setup_rows[0]
                    try:
                        setup_source = int(setup["source"], 16)
                        source_window_remaining = int(setup["source_window_remaining"], 0)
                        buffer_alignment = int(setup["buffer_alignment"], 0)
                    except (KeyError, ValueError) as exc:
                        raise ValueError(
                            f"invalid PI_SP_CONTENTION_SETUP at line {setup_line}"
                        ) from exc
                    if (setup_source & 0xFFFF) != 0 or source_window_remaining < 16384:
                        raise ValueError(
                            "schema-16 revision-2 PI/SP source is not 64 KiB-window safe"
                        )
                    if buffer_alignment != 0:
                        raise ValueError(
                            "schema-16 revision-2 PI/SP destination is not 8-byte aligned"
                        )
                    if pi_sp_guard_rows != 20:
                        raise ValueError(
                            "complete schema-16 revision-2 capture requires 20 guarded "
                            f"PI-active rows; found {pi_sp_guard_rows}"
                        )
                    if pi_sp_guard_failures:
                        raise ValueError(
                            "complete schema-16 revision-2 capture contains failing "
                            "PI/SP destination guards"
                        )
                    if pi_sp_sources != {setup_source}:
                        raise ValueError(
                            "schema-16 revision-2 PI/SP rows do not match the setup source"
                        )
                if overlap_revision >= 3:
                    if cpu_pi_contention_cases != 81:
                        raise ValueError(
                            "complete schema-16 revision-3 capture requires exactly 81 "
                            f"CPU/PI contention samples; found {cpu_pi_contention_cases}"
                        )
                    if len(cpu_pi_setup_rows) != 1:
                        raise ValueError(
                            "complete schema-16 revision-3 capture requires exactly one "
                            f"CPU_PI_CONTENTION_SETUP row; found {len(cpu_pi_setup_rows)}"
                        )
                    setup_line, setup = cpu_pi_setup_rows[0]
                    try:
                        setup_source = int(setup["source"], 16)
                        source_window_remaining = int(setup["source_window_remaining"], 0)
                        buffer_alignment = int(setup["buffer_alignment"], 0)
                    except (KeyError, ValueError) as exc:
                        raise ValueError(
                            f"invalid CPU_PI_CONTENTION_SETUP at line {setup_line}"
                        ) from exc
                    if (setup_source & 0xFFFF) != 0 or source_window_remaining < 65536:
                        raise ValueError(
                            "schema-16 revision-3 CPU/PI source is not 64 KiB-window safe"
                        )
                    if buffer_alignment != 0:
                        raise ValueError(
                            "schema-16 revision-3 CPU/PI destination is not 8-byte aligned"
                        )
                    if cpu_pi_guard_rows != 54:
                        raise ValueError(
                            "complete schema-16 revision-3 capture requires 54 guarded "
                            f"PI-active rows; found {cpu_pi_guard_rows}"
                        )
                    if cpu_pi_guard_failures:
                        raise ValueError(
                            "complete schema-16 revision-3 capture contains failing "
                            "CPU/PI destination guards"
                        )
                    if cpu_pi_sources != {setup_source}:
                        raise ValueError(
                            "schema-16 revision-3 CPU/PI rows do not match the setup source"
                        )
                bench_events = {
                    (fields[1], fields[2]) for fields in
                    (row.split(",") for row in rows)
                    if len(fields) >= 3 and fields[0] == "T64BENCH"
                }
                if ("RESOURCE_OVERLAP_DONE", "1") not in bench_events:
                    raise ValueError(
                        "complete schema-16 capture lacks "
                        "T64BENCH,RESOURCE_OVERLAP_DONE,1"
                    )
        elif schema == 17:
            required = {("cost_primitives", "passed")}
            if resource_overlap_included:
                required.add(("resource_overlap", "passed"))
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(
                    f"complete schema-17 capture lacks passing statuses: {missing}"
                )
            expected_profile_fields = {
                "dom1_lat", "dom1_pwd", "dom1_pgs", "dom1_rls",
                "ri_mode", "ri_config", "ri_select", "ri_refresh", "ri_latency",
            }
            missing_profile_fields = sorted(
                expected_profile_fields - set(runtime_profile_fields)
            )
            if missing_profile_fields:
                raise ValueError(
                    "complete schema-17 capture lacks runtime profile registers: "
                    f"{missing_profile_fields}"
                )
            if runtime_profile_capture not in {
                "runtime_registers_v1", "runtime_registers_v2"
            }:
                raise ValueError(
                    "complete schema-17 capture lacks the runtime profile capture marker"
                )
            if runtime_profile_capture == "runtime_registers_v2":
                expected_v2_fields = {
                    "cp0_prid", "cp1_fcr0", "count_clock_domain",
                    "count_rate_source", "count_nominal_ticks_per_second",
                    "count_calibration_id",
                }
                missing_v2_fields = sorted(
                    expected_v2_fields - set(runtime_profile_fields)
                )
                if missing_v2_fields:
                    raise ValueError(
                        "complete schema-17 v2 capture lacks CPU/Count provenance: "
                        f"{missing_v2_fields}"
                    )
                for register_name in ("cp0_prid", "cp1_fcr0"):
                    try:
                        register_value = int(
                            runtime_profile_fields[register_name], 0
                        )
                    except ValueError as exc:
                        raise ValueError(
                            f"complete schema-17 v2 capture has invalid {register_name}"
                        ) from exc
                    if register_value < 0 or register_value > 0xFFFFFFFF:
                        raise ValueError(
                            f"complete schema-17 v2 capture has invalid {register_name}"
                        )
                if runtime_profile_fields["count_clock_domain"] != "cp0_count":
                    raise ValueError(
                        "complete schema-17 v2 capture has invalid Count clock domain"
                    )
                if runtime_profile_fields["count_rate_source"] not in {
                    "nominal_unverified", "external_calibrated"
                }:
                    raise ValueError(
                        "complete schema-17 v2 capture has invalid Count rate source"
                    )
                try:
                    nominal_rate = int(
                        runtime_profile_fields["count_nominal_ticks_per_second"], 0
                    )
                except ValueError as exc:
                    raise ValueError(
                        "complete schema-17 v2 capture has invalid nominal Count rate"
                    ) from exc
                if nominal_rate <= 0:
                    raise ValueError(
                        "complete schema-17 v2 capture has invalid nominal Count rate"
                    )
                calibration_id = runtime_profile_fields["count_calibration_id"]
                if (
                    runtime_profile_fields["count_rate_source"] == "nominal_unverified"
                    and calibration_id != "none"
                ):
                    raise ValueError(
                        "nominal-unverified Count rate must use calibration_id=none"
                    )
                if (
                    runtime_profile_fields["count_rate_source"] == "external_calibrated"
                    and not calibration_id.startswith("t64:count_calibration:v1:")
                ):
                    raise ValueError(
                        "externally calibrated Count rate lacks stable calibration ID"
                    )
            revision = (
                1 if cost_primitive_revision is None else cost_primitive_revision
            )
            if revision not in {1, 2, 3, 4}:
                raise ValueError(
                    f"unsupported schema-17 cost primitive revision {revision}"
                )
            if revision < 4 and cost_primitive_scope != "all":
                raise ValueError(
                    "cost primitive scopes require schema-17 revision 4"
                )
            scoped_events = {
                "all": set(COST_PRIMITIVE_SEMANTICS),
                "pi_small": {"PI_SLAB_FETCH"},
                "pi_large": {"PI_SLAB_FETCH"},
                "sp_in": {
                    "SP_DMA_ACTIVATION_TO_DMEM",
                    "SP_DMA_WEIGHT_TO_DMEM",
                },
                "sp_out": {"SP_DMA_GROUP_DOT_TO_RDRAM"},
                "cpu_rsp": {
                    "CPU_ACTIVATION_QUANTIZATION",
                    "RSP_GEMV_CHUNK",
                    "CPU_RSP_WAIT_AND_INVALIDATE",
                    "CPU_AFFINE_EPILOGUE",
                },
                "rsp_compute": {"RSP_GEMV_CHUNK"},
            }
            expected_event_kinds = scoped_events[cost_primitive_scope]
            all_revision4_pi_features = {
                8, 16, 32, 64, 128, 256, 512, 1024, 2048,
                16 * 1024, 64 * 1024, 221184, 256 * 1024,
            }
            if revision >= 4 and cost_primitive_scope == "pi_small":
                expected_pi_features = {
                    value for value in all_revision4_pi_features if value <= 2048
                }
            elif revision >= 4 and cost_primitive_scope == "pi_large":
                expected_pi_features = {
                    value for value in all_revision4_pi_features if value > 2048
                }
            else:
                expected_pi_features = (
                    all_revision4_pi_features
                    if revision >= 4
                    else {
                        1024, 2048, 16 * 1024, 64 * 1024, 221184,
                        256 * 1024,
                    }
                )
            for event_kind, samples in cost_primitive_samples.items():
                if event_kind not in expected_event_kinds:
                    if samples:
                        raise ValueError(
                            f"schema-17 scope {cost_primitive_scope} contains "
                            f"unexpected {event_kind} samples"
                        )
                    continue
                feature_counts = {}
                samples_by_feature = {}
                samples_by_feature_alignment = {}
                for feature_value, sample, rdram_mod16 in samples:
                    feature_counts[feature_value] = feature_counts.get(feature_value, 0) + 1
                    samples_by_feature.setdefault(feature_value, []).append(sample)
                    if rdram_mod16 is not None:
                        samples_by_feature_alignment.setdefault(
                            (feature_value, rdram_mod16), []
                        ).append(sample)

                if revision >= 4 and event_kind in SP_DMA_COST_EVENTS:
                    expected_sp_features = {32, 64, 128, 256, 512, 1024, 2048}
                    expected_cells = {
                        (feature_value, alignment)
                        for feature_value in expected_sp_features
                        for alignment in (0, 8)
                    }
                    if set(feature_counts) != expected_sp_features:
                        raise ValueError(
                            "complete schema-17 revision-4 SP DMA feature set is "
                            f"incomplete for {event_kind}: {sorted(feature_counts)}"
                        )
                    if set(samples_by_feature_alignment) != expected_cells:
                        raise ValueError(
                            "complete schema-17 revision-4 SP DMA alignment grid is "
                            f"incomplete for {event_kind}"
                        )
                    if any(
                        sorted(observations) != [0, 1, 2]
                        for observations in samples_by_feature_alignment.values()
                    ):
                        raise ValueError(
                            "complete schema-17 revision-4 SP DMA grid has "
                            f"duplicate/missing sample IDs for {event_kind}"
                        )
                elif revision >= 2 and event_kind == "PI_SLAB_FETCH":
                    if set(feature_counts) != expected_pi_features:
                        raise ValueError(
                            f"complete schema-17 revision-{revision} PI_SLAB_FETCH "
                            f"feature set is incomplete: {sorted(feature_counts)}"
                        )
                    if revision >= 4:
                        expected_cells = {
                            (feature_value, alignment)
                            for feature_value in expected_pi_features
                            for alignment in (0, 8)
                        }
                        if set(samples_by_feature_alignment) != expected_cells:
                            raise ValueError(
                                "complete schema-17 revision-4 PI_SLAB_FETCH "
                                "alignment grid is incomplete"
                            )
                        if any(
                            sorted(observations) != [0, 1, 2]
                            for observations in samples_by_feature_alignment.values()
                        ):
                            raise ValueError(
                                "complete schema-17 revision-4 PI_SLAB_FETCH grid "
                                "has duplicate/missing sample IDs"
                            )
                    elif sorted(feature_counts.values()) != [3] * len(expected_pi_features):
                        raise ValueError(
                            f"complete schema-17 revision-{revision} requires three "
                            "observations at every PI_SLAB_FETCH feature size; "
                            f"found {feature_counts}"
                        )
                elif revision >= 3:
                    expected_rev3_features = {
                        "CPU_ACTIVATION_QUANTIZATION": {388, 1552, 3104},
                        "SP_DMA_ACTIVATION_TO_DMEM": {128, 512},
                        "SP_DMA_WEIGHT_TO_DMEM": {256, 512, 1024},
                        "SP_DMA_GROUP_DOT_TO_RDRAM": {128, 512},
                        "RSP_GEMV_CHUNK": (
                            {2048, 4096, 8192, 16384, 49152}
                            if revision >= 4 else {2048, 4096}
                        ),
                        "CPU_RSP_WAIT_AND_INVALIDATE": (
                            {128, 256, 512, 1024, 3072, 24576}
                            if revision >= 4 else {64, 128, 24576}
                        ),
                        "CPU_AFFINE_EPILOGUE": (
                            {388, 772, 52256}
                            if revision >= 4 else {392, 776, 52256}
                        ),
                    }[event_kind]
                    if set(feature_counts) != expected_rev3_features:
                        raise ValueError(
                            "complete schema-17 revision-3 feature set is incomplete for "
                            f"{event_kind}: {sorted(feature_counts)}"
                        )
                    if any(count != 3 for count in feature_counts.values()):
                        raise ValueError(
                            "complete schema-17 revision-3 requires three observations "
                            f"at every {event_kind} feature size; found {feature_counts}"
                        )
                else:
                    if len(samples) != 6:
                        raise ValueError(
                            "complete schema-17 capture requires six direct samples for "
                            f"{event_kind}; found {len(samples)}"
                        )
                    if len(feature_counts) != 2 or sorted(feature_counts.values()) != [3, 3]:
                        raise ValueError(
                            "complete schema-17 capture requires three observations at "
                            f"each of two {event_kind} feature sizes; found {feature_counts}"
                        )

                if not (
                    revision >= 4
                    and (event_kind == "PI_SLAB_FETCH" or event_kind in SP_DMA_COST_EVENTS)
                ) and any(
                    sorted(observations) != [0, 1, 2]
                    for observations in samples_by_feature.values()
                ):
                    raise ValueError(
                        f"complete schema-17 capture has duplicate/missing sample IDs for {event_kind}"
                    )

            if revision >= 2 and "PI_SLAB_FETCH" in expected_event_kinds:
                expected_verify_pairs = {
                    (feature_value, sample, alignment)
                    for feature_value in expected_pi_features
                    for sample in range(3)
                    for alignment in ((0, 8) if revision >= 4 else (None,))
                }
                observed_verify_pairs = {
                    (feature_value, sample, alignment)
                    for (
                        feature_value, sample, _expected, _observed, _match,
                        _chunks, _guards_ok, alignment
                    ) in cost_primitive_verifications
                }
                if (
                    len(cost_primitive_verifications) != len(expected_verify_pairs)
                    or observed_verify_pairs != expected_verify_pairs
                ):
                    raise ValueError(
                        f"complete schema-17 revision-{revision} capture lacks exact "
                        "PI_SLAB_FETCH verification coverage"
                    )
                failures = [
                    (feature_value, sample)
                    for (
                        feature_value, sample, expected, observed, match, _chunks,
                        guards_ok, _alignment
                    ) in cost_primitive_verifications
                    if not match or expected != observed or not guards_ok
                ]
                if failures:
                    raise ValueError(
                        f"complete schema-17 revision-{revision} capture has failing "
                        f"PI_SLAB_FETCH verification rows: {failures}"
                    )
                invalid_chunk_counts = [
                    (feature_value, sample, chunks)
                    for (
                        feature_value, sample, _expected, _observed, _match, chunks,
                        _guards_ok, _alignment
                    ) in cost_primitive_verifications
                    if not (
                        max(1, (feature_value + 0xFFFF) // 0x10000)
                        <= chunks
                        <= max(1, (feature_value + 0xFFFF) // 0x10000) + 1
                    )
                ]
                if invalid_chunk_counts:
                    raise ValueError(
                        f"complete schema-17 revision-{revision} capture has invalid "
                        "64 KiB-safe PI chunk counts: "
                        f"{invalid_chunk_counts}"
                    )
            elif revision >= 2 and cost_primitive_verifications:
                raise ValueError(
                    f"schema-17 scope {cost_primitive_scope} must not contain "
                    "PI_SLAB_FETCH verification rows"
                )
            elif cost_primitive_verifications:
                raise ValueError(
                    "schema-17 revision-1 capture must not contain revision-2 "
                    "PI_SLAB_FETCH verification rows"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("COST_PRIMITIVES_DONE", "1") not in bench_events:
                raise ValueError(
                    "complete schema-17 capture lacks "
                    "T64BENCH,COST_PRIMITIVES_DONE,1"
                )
            if resource_overlap_included:
                if cpu_rsp_overlap_cases != 3:
                    raise ValueError(
                        "complete combined schema-17 capture requires exactly three "
                        f"CPU/RSP overlap samples; found {cpu_rsp_overlap_cases}"
                    )
                if rdram_contention_cases != 45:
                    raise ValueError(
                        "complete combined schema-17 capture requires exactly 45 "
                        f"RDRAM contention samples; found {rdram_contention_cases}"
                    )
                if pi_sp_contention_cases != 30:
                    raise ValueError(
                        "complete combined schema-17 capture requires exactly 30 "
                        f"PI/SP contention samples; found {pi_sp_contention_cases}"
                    )
                if ("RESOURCE_OVERLAP_DONE", "1") not in bench_events:
                    raise ValueError(
                        "complete combined schema-17 capture lacks "
                        "T64BENCH,RESOURCE_OVERLAP_DONE,1"
                    )
        elif schema == 18:
            if pi_research_revision not in {1, 2, 3, 4, 5}:
                raise ValueError(
                    f"unsupported schema-18 research revision {pi_research_revision}"
                )
            if pi_research_revision == 5:
                required = {
                    ("pi_research_alignment_repeat", "passed"),
                    ("pi_research", "passed"),
                }
                missing = sorted(required - statuses)
                if missing:
                    raise ValueError(
                        f"complete schema-18 capture lacks passing statuses: {missing}"
                    )
                if (
                    pi_rdram_edge_cases
                    or pi_transaction_scale_cases
                    or pi_source_row_cases
                    or pi_source_decode64k_cases
                ):
                    raise ValueError(
                        "schema-18 revision 5 alignment-repeat scope must not "
                        "contain other PI research rows"
                    )
                if pi_transaction_alignment_cases != 56:
                    raise ValueError(
                        "schema-18 revision 5 requires exactly 56 "
                        "PI_TRANSACTION_ALIGNMENT rows; found "
                        f"{pi_transaction_alignment_cases}"
                    )
                if pi_transaction_failures:
                    raise ValueError(
                        "schema-18 revision 5 contains failing alignment rows: "
                        f"{pi_transaction_failures}"
                    )
            elif pi_research_revision == 4:
                required = {
                    ("pi_research_source_decode64k", "passed"),
                    ("pi_research", "passed"),
                }
                missing = sorted(required - statuses)
                if missing:
                    raise ValueError(
                        f"complete schema-18 capture lacks passing statuses: {missing}"
                    )
                if (
                    pi_rdram_edge_cases
                    or pi_transaction_scale_cases
                    or pi_transaction_alignment_cases
                    or pi_source_row_cases
                ):
                    raise ValueError(
                        "schema-18 revision 4 decode64k scope must not contain "
                        "other PI research rows"
                    )
                if pi_source_decode64k_cases != 48:
                    raise ValueError(
                        "schema-18 revision 4 requires exactly 48 "
                        f"PI_SOURCE_DECODE64K rows; found {pi_source_decode64k_cases}"
                    )
                if pi_source_decode64k_crossing_cases != 12:
                    raise ValueError(
                        "schema-18 revision 4 requires exactly 12 crossing "
                        f"rows; found {pi_source_decode64k_crossing_cases}"
                    )
                if pi_source_decode64k_failures:
                    raise ValueError(
                        "schema-18 revision 4 contains failing "
                        f"PI_SOURCE_DECODE64K cases: {pi_source_decode64k_failures}"
                    )
            elif pi_research_revision == 3:
                required = {
                    ("pi_research_source_row", "passed"),
                    ("pi_research", "passed"),
                }
                missing = sorted(required - statuses)
                if missing:
                    raise ValueError(
                        f"complete schema-18 capture lacks passing statuses: {missing}"
                    )
                if (
                    pi_rdram_edge_cases
                    or pi_transaction_scale_cases
                    or pi_transaction_alignment_cases
                    or pi_source_decode64k_cases
                ):
                    raise ValueError(
                        "schema-18 revision 3 source-row scope must not contain "
                        "edge/transaction rows"
                    )
                if pi_source_row_cases != 45:
                    raise ValueError(
                        "schema-18 revision 3 requires exactly 45 PI_SOURCE_ROW "
                        f"rows; found {pi_source_row_cases}"
                    )
                if pi_source_row_failures:
                    raise ValueError(
                        "schema-18 revision 3 contains failing PI_SOURCE_ROW "
                        f"cases: {pi_source_row_failures}"
                    )
            else:
                required = {
                    ("pi_research_destination_edge", "passed"),
                    ("pi_research", "passed"),
                }
                if pi_research_revision == 2:
                    required.update({
                        ("pi_research_transaction_scale", "passed"),
                        ("pi_research_transaction_alignment", "passed"),
                    })
                missing = sorted(required - statuses)
                if missing:
                    raise ValueError(
                        f"complete schema-18 capture lacks passing statuses: {missing}"
                    )
                if pi_source_row_cases or pi_source_decode64k_cases:
                    raise ValueError(
                        "schema-18 revisions 1/2 must not contain source-row/decode64k rows"
                    )
                if pi_rdram_edge_cases != 24:
                    raise ValueError(
                        "complete schema-18 capture requires exactly 24 "
                        f"PI_RDRAM_EDGE cases; found {pi_rdram_edge_cases}"
                    )
                if pi_rdram_edge_failures:
                    raise ValueError(
                        "complete schema-18 capture contains failing PI_RDRAM_EDGE "
                        f"cases: {pi_rdram_edge_failures}"
                    )
                if pi_research_revision == 1:
                    if pi_transaction_scale_cases or pi_transaction_alignment_cases:
                        raise ValueError(
                            "schema-18 revision 1 must not contain transaction-scale rows"
                        )
                else:
                    if pi_transaction_scale_cases != 39:
                        raise ValueError(
                            "schema-18 revision 2 requires exactly 39 "
                            f"PI_TRANSACTION_SCALE rows; found {pi_transaction_scale_cases}"
                        )
                    if pi_transaction_alignment_cases != 16:
                        raise ValueError(
                            "schema-18 revision 2 requires exactly 16 "
                            "PI_TRANSACTION_ALIGNMENT rows; found "
                            f"{pi_transaction_alignment_cases}"
                        )
                    if pi_transaction_failures:
                        raise ValueError(
                            "schema-18 revision 2 contains failing transaction rows: "
                            f"{pi_transaction_failures}"
                        )
            if ("PI_RESEARCH_DONE", "1") not in bench_events:
                raise ValueError(
                    "complete schema-18 capture lacks T64BENCH,PI_RESEARCH_DONE,1"
                )
        elif schema == 20:
            required = {("ternary_rsp", "passed")}
            if required - statuses:
                raise ValueError("complete schema-20 capture lacks passing ternary_rsp status")
            if ("TERNARY_RSP_PROBE_DONE", "1") not in bench_events:
                raise ValueError("complete schema-20 capture lacks successful terminal event")
            expected = {
                (mode, sample)
                for mode in ("base3_5trit", "bit2_4weight")
                for sample in range(5)
            }
            observed = set()
            checksums = set()
            cases = [row for row in rows if row.startswith("TERNARY_RSP,")]
            if len(cases) != 10:
                raise ValueError(f"complete schema-20 requires 10 rows, found {len(cases)}")
            for n, row in enumerate(cases, start=1):
                attrs = _cost_row_attributes(row.split(",")[1:], n)
                try:
                    mode = attrs["mode"]
                    sample = int(attrs["sample"])
                    packed_bytes = int(attrs["packed_bytes"])
                    preload = int(attrs["preload_ticks"])
                    control = int(attrs["empty_command_ticks"])
                    compute = int(attrs["compute_ticks_128"])
                    errors = int(attrs["mismatches"])
                    checksum = int(attrs["weighted_checksum"])
                    row_count = int(attrs["rows"])
                    k = int(attrs["k"])
                except (ValueError, KeyError) as exc:
                    raise ValueError("invalid schema-20 row numeric field") from exc
                key = (mode, sample)
                if key not in expected or key in observed:
                    raise ValueError(f"unexpected or repeated schema-20 row {key}")
                if packed_bytes != (64 if mode == "base3_5trit" else 80):
                    raise ValueError("schema-20 row packed-byte mismatch")
                if row_count != 8 or k != 40 or preload <= 0 or control <= 0:
                    raise ValueError("schema-20 row shape/preload/control invalid")
                if compute <= control or errors != 0:
                    raise ValueError("schema-20 row compute or oracle failed")
                checksums.add(checksum)
                observed.add(key)
            if observed != expected or checksums != {573}:
                raise ValueError("schema-20 rows incomplete or weighted checksums disagree")
        elif schema in (21, 22, 23):
            required = {("sd_engram_probe", "passed")}
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-{schema} capture lacks passing status: {missing}")
            if ("SD_ENGRAM_PROBES_DONE", "1") not in bench_events:
                raise ValueError(f"complete schema-{schema} capture lacks T64BENCH,SD_ENGRAM_PROBES_DONE,1")
            if schema in (22, 23):
                if schema == 23:
                    required_physical_safety = {
                        ("sd_geometry", "validated"),
                        ("sd_repeat_read", "passed"),
                    }
                    if not required_physical_safety <= statuses:
                        raise ValueError("schema-23 geometry/repeat-read safety statuses missing")
                    if not any(
                        row.startswith("T64BENCH,SD_GEOMETRY,")
                        for row in rows
                    ):
                        raise ValueError("schema-23 SD geometry evidence missing")
                expected = {
                    "RDRAM_RND_512B", "RDRAM_RND_1KB",
                    "RDRAM_RND_2KB", "RDRAM_RND_4KB",
                    "RDRAM_SEQ_512B", "TOP2_ENGRAM_SIM_512B",
                }
                observed = set()
                for line_number, row in enumerate(rows, start=1):
                    if not row.startswith("T64BENCH,SD_ENGRAM_STAT,"):
                        continue
                    attrs = _cost_row_attributes(row.split(",")[2:], line_number)
                    name = attrs.get("test")
                    if not name or name in observed:
                        raise ValueError("schema-22 duplicate/unnamed SD profile")
                    observed.add(name)
                    try:
                        count = int(attrs["trials"])
                        success = int(attrs["successes"])
                        failure = int(attrs["failures"])
                        bounds = [int(attrs[k]) for k in (
                            "min_ticks", "med_ticks", "p90_ticks",
                            "p95_ticks", "p99_ticks", "max_ticks")]
                    except (ValueError, KeyError) as exc:
                        raise ValueError("schema-22 invalid SD statistics") from exc
                    if count < 1000 or success != count or failure != 0:
                        raise ValueError("schema-22 incomplete or failed SD reads")
                    if bounds[0] <= 0 or bounds != sorted(bounds):
                        raise ValueError("schema-22 SD percentile ordering invalid")
                if not expected <= observed:
                    raise ValueError(f"schema-22 missing SD profiles: {sorted(expected-observed)}")
        elif schema == 24:
            required = {("engram_microbench", "completed_successfully")}
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-24 capture lacks passing status: {missing}")
            if ("ENGRAM_MICROBENCH_DONE", "1") not in bench_events:
                raise ValueError("complete schema-24 capture lacks T64BENCH,ENGRAM_MICROBENCH_DONE,1")
            expected = {
                "R4300_HASH_8HEADS",
                "PI_FETCH_UNCOALESCED_8X66B",
                "PI_FETCH_COALESCED_528B",
                "RSP_WORKLOAD_SOLO",
                "OVERLAPPED_PI_RSP",
                "ENGRAM_E2E_STEP",
            }
            observed = set()
            for line_number, row in enumerate(rows, start=1):
                if not row.startswith("T64BENCH,ENGRAM_STAT,"):
                    continue
                attrs = _cost_row_attributes(row.split(",")[2:], line_number)
                name = attrs.get("test")
                if not name or name in observed:
                    raise ValueError(f"schema-24 duplicate/unnamed engram profile: {name}")
                observed.add(name)
                try:
                    count = int(attrs["trials"])
                    success = int(attrs["successes"])
                    failure = int(attrs["failures"])
                    bounds = [int(attrs[k]) for k in (
                        "min_ticks", "med_ticks", "p90_ticks",
                        "p95_ticks", "p99_ticks", "max_ticks")]
                except (ValueError, KeyError) as exc:
                    raise ValueError("schema-24 invalid engram statistics") from exc
                if count < 50 or success != count or failure != 0:
                    raise ValueError(f"schema-24 incomplete or failed engram test {name}")
                if bounds[0] <= 0 or bounds != sorted(bounds):
                    raise ValueError(f"schema-24 percentile ordering invalid for {name}")
            if not expected <= observed:
                raise ValueError(f"schema-24 missing engram profiles: {sorted(expected - observed)}")
            if not any(row.startswith("T64BENCH,ENGRAM_OVERLAP_ANALYSIS,") for row in rows):
                raise ValueError("schema-24 missing engram overlap analysis")
        elif schema == 19:
            required = {("count_calibration_control", "ready")}
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(
                    f"complete schema-19 capture lacks ready status: {missing}"
                )
            if runtime_profile_capture != "runtime_registers_v2":
                raise ValueError(
                    "complete schema-19 capture requires runtime_registers_v2"
                )
            required_profile = {
                "dom1_lat", "dom1_pwd", "dom1_pgs", "dom1_rls",
                "ri_mode", "ri_config", "ri_select", "ri_refresh", "ri_latency",
                "cp0_prid", "cp1_fcr0", "count_clock_domain",
                "count_rate_source", "count_nominal_ticks_per_second",
                "count_calibration_id",
            }
            missing_profile = sorted(
                required_profile - set(runtime_profile_fields)
            )
            if missing_profile:
                raise ValueError(
                    "complete schema-19 capture lacks runtime profile fields: "
                    f"{missing_profile}"
                )
            if runtime_profile_fields["count_clock_domain"] != "cp0_count":
                raise ValueError(
                    "complete schema-19 capture has invalid Count clock domain"
                )
            if ("COUNT_CALIBRATION_CONTROL_DONE", "1") not in bench_events:
                raise ValueError(
                    "complete schema-19 capture lacks "
                    "T64BENCH,COUNT_CALIBRATION_CONTROL_DONE,1"
                )
        elif schema == 14:
            required = {("pi_watchdog_selftest", "passed")}
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(
                    f"complete schema-14 capture lacks passing statuses: {missing}"
                )
            if watchdog_cases != 1:
                raise ValueError(
                    "complete schema-14 capture requires exactly one PI_WATCHDOG "
                    f"record; found {watchdog_cases}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("PI_CALIBRATION_DONE", "1") not in bench_events:
                raise ValueError(
                    "complete schema-14 capture lacks T64BENCH,PI_CALIBRATION_DONE,1"
                )
    return text, schema or 0


def payload_kind(text: str, schema: int) -> str:
    if schema:
        return f"schema-{schema}"
    if "T64BENCH,FALCON_VERIFY_RESULT," in text:
        return "falcon_hardware_verify"
    return "unversioned"


def parse_crash_capsule(image: bytes):
    crash2 = image[CRASH2_OFFSET:CRASH2_OFFSET + CRASH2_SIZE]
    if crash2[:8] == CRASH2_MAGIC:
        values = struct.unpack(">13I", crash2[8:60])
        (version, exc_type, code, badvaddr, tick, live_sequence,
         log_sequence, pi_status, pi_dram_addr, pi_cart_addr,
         pi_rd_len, pi_wr_len, reg_bytes) = values
        if version != 2:
            raise ValueError(f"unsupported T64CRSH2 version {version}")
        if reg_bytes != 544:
            raise ValueError(f"unexpected T64CRSH2 register frame size {reg_bytes}")
        expected_crc = struct.unpack(">I", crash2[604:608])[0]
        actual_crc = zlib.crc32(crash2[:604]) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(
                f"crash capsule v2 CRC mismatch: expected {expected_crc:08x}, got {actual_crc:08x}"
            )
        frame = crash2[60:604]
        unpacked = struct.unpack(">32Q2Q4I32Q", frame)
        gpr = list(unpacked[:32])
        hi, lo = unpacked[32:34]
        sr, cause, epc, fc31 = unpacked[34:38]
        fpr = list(unpacked[38:70])
        return {
            "version": version, "type": exc_type, "code": code,
            "badvaddr": badvaddr, "tick": tick,
            "live_sequence": live_sequence, "log_sequence": log_sequence,
            "pi_status": pi_status, "pi_dram_addr": pi_dram_addr,
            "pi_cart_addr": pi_cart_addr, "pi_rd_len": pi_rd_len,
            "pi_wr_len": pi_wr_len, "gpr": gpr, "hi": hi, "lo": lo,
            "sr": sr, "cause": cause, "epc": epc, "fc31": fc31, "fpr": fpr,
        }

    # Legacy v1 capsules occupied the live-checkpoint slot.
    crash1 = image[LIVE_OFFSET:]
    if crash1[:8] != CRASH1_MAGIC:
        return None
    values = struct.unpack(">14I", crash1[8:64])
    (version, code, epc, cause, badvaddr, fc31, sp, ra, fp, gp,
     live_sequence, log_sequence, tick, expected_crc) = values
    actual_crc = zlib.crc32(crash1[:60]) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(
            f"crash capsule CRC mismatch: expected {expected_crc:08x}, got {actual_crc:08x}"
        )
    return {
        "version": version, "type": None, "code": code, "epc": epc,
        "cause": cause, "badvaddr": badvaddr, "fc31": fc31,
        "sp": sp, "ra": ra, "fp": fp, "gp": gp,
        "live_sequence": live_sequence, "log_sequence": log_sequence,
        "tick": tick,
    }


def parse_recovery_control(image: bytes):
    ctl = image[RECOVERY_OFFSET:RECOVERY_OFFSET + RECOVERY_SIZE]
    if ctl[:7] != RECOVERY_MAGIC:
        return None
    expected_crc = struct.unpack(">I", ctl[60:64])[0]
    actual_crc = zlib.crc32(ctl[:60]) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(
            f"recovery-control CRC mismatch: expected {expected_crc:08x}, got {actual_crc:08x}"
        )
    version, state, fingerprint, kind, tick = struct.unpack(">5I", ctl[8:28])
    return {
        "version": version, "state": state, "fingerprint": fingerprint,
        "kind": kind, "tick": tick,
    }


def parse_probe_journal(image: bytes):
    journal = image[JOURNAL_OFFSET:JOURNAL_OFFSET + JOURNAL_SIZE]
    return parse_probe_journal_record(journal)


def parse_probe_journal_record(journal: bytes):
    if len(journal) != JOURNAL_SIZE:
        raise ValueError(f"probe-journal record must be {JOURNAL_SIZE} bytes")
    if journal[:4] != JOURNAL_MAGIC:
        return None
    words = struct.unpack(">12I", journal[:48])
    expected_crc = words[11]
    actual_crc = zlib.crc32(journal[:44]) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(
            f"probe-journal CRC mismatch: expected {expected_crc:08x}, got {actual_crc:08x}"
        )
    return {
        "version": words[1], "sequence": words[2], "stage": words[3],
        "baseline_latency_reg": words[4], "candidate_latency_reg": words[5],
        "candidate_index": words[6], "candidate_count": words[7],
        "detail0": words[8], "detail1": words[9], "tick": words[10],
    }


def salvage_trailer(image: bytes) -> tuple[list[str], bool]:
    """Describe independently CRC-checked trailer evidence without validating payload."""
    lines = [
        "salvage-only: T64HW02 header missing or damaged; telemetry payload not validated"
    ]
    found = False

    if image[:4] == JOURNAL_MAGIC:
        try:
            journal = parse_probe_journal_record(image[:JOURNAL_SIZE])
        except ValueError as exc:
            lines.append(f"invalid legacy offset-zero probe journal: {exc}")
        else:
            if journal is not None:
                found = True
                lines.append(
                    "legacy offset-zero probe journal: "
                    f"version={journal['version']} sequence={journal['sequence']} "
                    f"stage={journal['stage']} candidate={journal['candidate_index']}/"
                    f"{journal['candidate_count']} "
                    f"baseline=0x{journal['baseline_latency_reg']:08x} "
                    f"candidate_latency=0x{journal['candidate_latency_reg']:08x} "
                    f"detail0=0x{journal['detail0']:08x} "
                    f"detail1=0x{journal['detail1']:08x} tick={journal['tick']}"
                )

    parsers = (
        ("crash capsule", parse_crash_capsule),
        ("live checkpoint", parse_live_checkpoint),
        ("recovery control", parse_recovery_control),
        ("probe journal", parse_probe_journal),
    )
    for label, parse in parsers:
        try:
            record = parse(image)
        except ValueError as exc:
            lines.append(f"invalid {label}: {exc}")
            continue
        if record is None:
            continue
        found = True
        if label == "crash capsule":
            if record["version"] >= 2:
                gpr = record["gpr"]
                lines.append(
                    "crash capsule: "
                    f"version={record['version']} type={record['type']} code={record['code']} "
                    f"epc=0x{record['epc']:08x} cause=0x{record['cause']:08x} "
                    f"sr=0x{record['sr']:08x} badvaddr=0x{record['badvaddr']:08x} "
                    f"fc31=0x{record['fc31']:08x} "
                    f"sp=0x{gpr[29] & 0xffffffff:08x} "
                    f"fp=0x{gpr[30] & 0xffffffff:08x} "
                    f"ra=0x{gpr[31] & 0xffffffff:08x} "
                    f"live_sequence={record['live_sequence']} "
                    f"log_sequence={record['log_sequence']} tick={record['tick']}"
                )
            else:
                lines.append(
                    "crash capsule: "
                    f"version={record['version']} code={record['code']} "
                    f"epc=0x{record['epc']:08x} cause=0x{record['cause']:08x} "
                    f"badvaddr=0x{record['badvaddr']:08x} tick={record['tick']}"
                )
        elif label == "live checkpoint":
            lines.append(
                "live checkpoint: "
                f"sequence={record['sequence']} stage={record['stage_name']}({record['stage']}) "
                f"current={record['current']} total={record['total']} detail={record['detail']} "
                f"tick={record['tick']} log_sequence={record['log_sequence']} "
                f"flags={record['flags']} phase={describe_live_checkpoint(record)}"
            )
        elif label == "recovery control":
            lines.append(
                "recovery control: "
                f"version={record['version']} state={record['state']} "
                f"kind={record['kind']} fingerprint=0x{record['fingerprint']:08x} "
                f"tick={record['tick']}"
            )
        else:
            lines.append(
                "probe journal: "
                f"version={record['version']} sequence={record['sequence']} "
                f"stage={record['stage']} candidate={record['candidate_index']}/"
                f"{record['candidate_count']} "
                f"baseline=0x{record['baseline_latency_reg']:08x} "
                f"candidate_latency=0x{record['candidate_latency_reg']:08x} "
                f"detail0=0x{record['detail0']:08x} detail1=0x{record['detail1']:08x} "
                f"tick={record['tick']}"
            )

    if not found:
        lines.append("no CRC-valid trailer records found")
    return lines, found


def parse_live_checkpoint(image: bytes):
    live = image[LIVE_OFFSET:]
    if live[:8] != LIVE_MAGIC:
        return None
    live_sequence, stage, current, total, detail, tick, log_sequence, flags, expected_crc = struct.unpack(
        ">9I", live[8:44]
    )
    actual_crc = zlib.crc32(live[:40]) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(
            f"live checkpoint CRC mismatch: expected {expected_crc:08x}, got {actual_crc:08x}"
        )
    return {
        "sequence": live_sequence,
        "stage": stage,
        "stage_name": LIVE_STAGES.get(stage, f"unknown_{stage}"),
        "current": current,
        "total": total,
        "detail": detail,
        "tick": tick,
        "log_sequence": log_sequence,
        "flags": flags,
    }


def describe_live_checkpoint(live):
    stage = live["stage"]
    current = live["current"]
    total = live["total"]
    detail = live["detail"]
    if stage == 10:
        if detail == 0:
            return "prefill embeddings"
        if detail == 1 and current < total:
            return f"prefill before layer {current + 1}/{total}"
        if detail == 2 and current == total:
            return "prefill before vocabulary head"
        if detail == 3 and current == total:
            return "prefill vocabulary head complete"
        if current == total:
            return f"prefill complete (token={detail})"
    if stage == 20:
        return f"decode step {current}/{total} before forward pass (position={detail})"
    if stage == 21:
        return f"decode before layer {current + 1}/{total} (step={detail})"
    if stage == 22:
        phase = {1: "before PI acquire", 2: "after PI acquire", 3: "after RSP GEMV"}.get(detail)
        if phase is not None and total:
            return f"decode head slab {current + 1}/{total} {phase}"
        return f"decode vocabulary head (current={current}, total={total}, detail={detail})"
    if stage == 23:
        return f"decode step complete (step={current}/{total}, position={detail})"
    if stage == 30:
        return f"benchmark case {current}/{total}"
    if stage == 31:
        step = U05_RSP_PROBE_STEPS.get(current, f"unknown_step_{current}")
        repeat_index = (detail >> 16) & 0xFFFF
        sample = detail & 0xFFFF
        return (
            f"u05 rsp probe {step} "
            f"(step={current}/{total}, repeat_index={repeat_index}, sample={sample})"
        )
    if stage == 255:
        return f"error checkpoint (current={current}, detail={detail})"
    return f"{live['stage_name']} current={current} total={total} detail={detail}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sram_image", type=pathlib.Path)
    parser.add_argument("-o", "--output", type=pathlib.Path,
                        help="write extracted telemetry text here (default: stdout)")
    parser.add_argument("--allow-partial", action="store_true",
                        help="also accept a CRC-valid PART or RUN! checkpoint without a DONE marker")
    args = parser.parse_args()

    image = args.sram_image.read_bytes()
    if len(image) != IMAGE_SIZE:
        parser.error(f"SRAM image must be exactly {IMAGE_SIZE} bytes; got {len(image)}")
    if image[:8] != MAGIC:
        lines, _ = salvage_trailer(image)
        for line in lines:
            print(line, file=sys.stderr)
        # Exit 3 means the SRAM image was read and trailer evidence was
        # diagnosed, but its telemetry payload could not be validated.
        return 3
    length, expected_crc, marker, sequence, ticks_per_sec, reserved = struct.unpack(
        ">6I", image[8:32])
    if marker != DONE and not (args.allow_partial and marker in (RUN, PART)):
        parser.error(f"capture is incomplete (state marker 0x{marker:08x}, sequence {sequence})")
    payload_end = JOURNAL_OFFSET if reserved >= 2 else LIVE_OFFSET
    if length > payload_end - HEADER_SIZE:
        parser.error(
            f"payload length {length} overlaps the reserved telemetry trailer "
            f"(layout={reserved}, payload_end={payload_end})"
        )
    payload = image[HEADER_SIZE:HEADER_SIZE + length]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        parser.error(f"payload CRC mismatch: expected {expected_crc:08x}, got {actual_crc:08x}")
    if ticks_per_sec == 0:
        parser.error("invalid zero tick rate")

    try:
        text, schema = parse_payload(payload, marker)
        kind = payload_kind(text, schema)
        crash = parse_crash_capsule(image)
        live = parse_live_checkpoint(image)
        recovery = parse_recovery_control(image) if reserved >= 2 else None
        journal = parse_probe_journal(image) if reserved >= 2 else None
    except ValueError as exc:
        parser.error(str(exc))

    if crash is not None:
        if crash["version"] >= 2:
            gpr = crash["gpr"]
            print(
                "crash capsule: "
                f"version={crash['version']} type={crash['type']} code={crash['code']} "
                f"epc=0x{crash['epc']:08x} cause=0x{crash['cause']:08x} "
                f"sr=0x{crash['sr']:08x} badvaddr=0x{crash['badvaddr']:08x} "
                f"fc31=0x{crash['fc31']:08x} "
                f"sp=0x{gpr[29] & 0xffffffff:08x} fp=0x{gpr[30] & 0xffffffff:08x} "
                f"ra=0x{gpr[31] & 0xffffffff:08x} gp=0x{gpr[28] & 0xffffffff:08x} "
                f"hi=0x{crash['hi']:016x} lo=0x{crash['lo']:016x} "
                f"pi_status=0x{crash['pi_status']:08x} "
                f"pi_dram=0x{crash['pi_dram_addr']:08x} pi_cart=0x{crash['pi_cart_addr']:08x} "
                f"pi_rd_len=0x{crash['pi_rd_len']:08x} pi_wr_len=0x{crash['pi_wr_len']:08x} "
                f"live_sequence={crash['live_sequence']} "
                f"log_sequence={crash['log_sequence']} tick={crash['tick']}",
                file=sys.stderr,
            )
            names = [
                "zr","at","v0","v1","a0","a1","a2","a3",
                "t0","t1","t2","t3","t4","t5","t6","t7",
                "s0","s1","s2","s3","s4","s5","s6","s7",
                "t8","t9","k0","k1","gp","sp","fp","ra",
            ]
            print(
                "crash gpr: " + " ".join(
                    f"{name}=0x{value:016x}" for name, value in zip(names, gpr)
                ),
                file=sys.stderr,
            )
        else:
            print(
                "crash capsule: "
                f"version={crash['version']} code={crash['code']} "
                f"epc=0x{crash['epc']:08x} cause=0x{crash['cause']:08x} "
                f"badvaddr=0x{crash['badvaddr']:08x} fc31=0x{crash['fc31']:08x} "
                f"sp=0x{crash['sp']:08x} fp=0x{crash['fp']:08x} ra=0x{crash['ra']:08x} "
                f"gp=0x{crash['gp']:08x} live_sequence={crash['live_sequence']} "
                f"log_sequence={crash['log_sequence']} tick={crash['tick']}",
                file=sys.stderr,
            )

    if args.output:
        args.output.write_bytes(payload)
    else:
        sys.stdout.buffer.write(payload)
    state = "complete" if marker == DONE else (
        "partial checkpoint (PART)" if marker == PART else "partial checkpoint (RUN!)"
    )
    schema_label = schema if schema else ("n/a" if kind == "falcon_hardware_verify" else "not-yet-recorded")
    print(f"validated T64HW02 {state}: bytes={length} crc32={actual_crc:08x} "
          f"sequence={sequence} ticks_per_sec={ticks_per_sec} schema={schema_label} "
          f"kind={kind} reserved={reserved}",
          file=sys.stderr)
    if recovery is not None:
        print(
            "recovery control: "
            f"version={recovery['version']} state={recovery['state']} "
            f"kind={recovery['kind']} fingerprint=0x{recovery['fingerprint']:08x} "
            f"tick={recovery['tick']}",
            file=sys.stderr,
        )
    if journal is not None:
        print(
            "probe journal: "
            f"version={journal['version']} sequence={journal['sequence']} "
            f"stage={journal['stage']} candidate={journal['candidate_index']}/"
            f"{journal['candidate_count']} baseline=0x{journal['baseline_latency_reg']:08x} "
            f"candidate_latency=0x{journal['candidate_latency_reg']:08x} "
            f"detail0=0x{journal['detail0']:08x} detail1=0x{journal['detail1']:08x} "
            f"tick={journal['tick']}",
            file=sys.stderr,
        )
    if live is not None:
        print(
            "live checkpoint: "
            f"sequence={live['sequence']} stage={live['stage_name']}({live['stage']}) "
            f"current={live['current']} total={live['total']} detail={live['detail']} "
            f"tick={live['tick']} log_sequence={live['log_sequence']} flags={live['flags']} "
            f"phase={describe_live_checkpoint(live)}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
