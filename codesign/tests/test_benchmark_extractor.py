from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "tensor64_hardware_telemetry_extractor",
    ROOT / "benchmarks/n64/extract_hardware_telemetry.py",
)
EXTRACTOR = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(EXTRACTOR)


def schema17_payload(
    *,
    include_overlap: bool = False,
    duplicate_sample: bool = False,
    runtime_profile_v2: bool = False,
    cost_primitive_revision2: bool = False,
    cost_primitive_revision3: bool = False,
    cost_primitive_revision4: bool = False,
    cost_primitive_scope: str = "all",
    fail_pi_verification: bool = False,
    unchunked_pi_verification: bool = False,
) -> bytes:
    overlap_flag = 1 if include_overlap else 0
    revision_field = (
        ",cost_primitive_revision=4" if cost_primitive_revision4
        else (
            ",cost_primitive_revision=3" if cost_primitive_revision3
            else (",cost_primitive_revision=2" if cost_primitive_revision2 else "")
        )
    )
    scope_field = (
        f",cost_primitive_scope={cost_primitive_scope}"
        if cost_primitive_revision4 else ""
    )
    rows = [
        (
            f"META,schema=17,kind=co_design_calibration,"
            f"resource_overlap={overlap_flag}{revision_field}{scope_field}"
        ),
        (
            "META,hardware_profile_capture="
            + ("runtime_registers_v2" if runtime_profile_v2 else "runtime_registers_v1")
            + ",dom1_lat=5,dom1_pwd=12,dom1_pgs=15,dom1_rls=2,"
            "ri_mode=0x1,ri_config=0x2,ri_select=0x3,ri_refresh=0x4,"
            "ri_latency=0x5"
            + (
                ",cp0_prid=0x00000b22,cp1_fcr0=0x00000511,"
                "count_clock_domain=cp0_count,"
                "count_rate_source=nominal_unverified,"
                "count_nominal_ticks_per_second=46875000,"
                "count_calibration_id=none"
                if runtime_profile_v2
                else ""
            )
        ),
        "STATUS,cost_primitives,passed",
    ]
    scope_events = {
        "all": set(EXTRACTOR.COST_PRIMITIVE_SEMANTICS),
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
    if cost_primitive_scope not in scope_events:
        raise ValueError(f"unsupported test scope {cost_primitive_scope!r}")
    for event_kind, (feature_kind, duration_semantics) in (
        EXTRACTOR.COST_PRIMITIVE_SEMANTICS.items()
    ):
        if cost_primitive_revision4 and event_kind not in scope_events[cost_primitive_scope]:
            continue
        if cost_primitive_revision3 or cost_primitive_revision4:
            feature_values = {
                "PI_SLAB_FETCH": (
                    (8, 16, 32, 64, 128, 256, 512, 1024, 2048,
                     16 * 1024, 64 * 1024, 221184, 256 * 1024)
                    if cost_primitive_revision4
                    else (1024, 2048, 16 * 1024, 64 * 1024, 221184, 256 * 1024)
                ),
                "CPU_ACTIVATION_QUANTIZATION": (388, 1552, 3104),
                "SP_DMA_ACTIVATION_TO_DMEM": (
                    (32, 64, 128, 256, 512, 1024, 2048)
                    if cost_primitive_revision4 else (128, 512)
                ),
                "SP_DMA_WEIGHT_TO_DMEM": (
                    (32, 64, 128, 256, 512, 1024, 2048)
                    if cost_primitive_revision4 else (256, 512, 1024)
                ),
                "SP_DMA_GROUP_DOT_TO_RDRAM": (
                    (32, 64, 128, 256, 512, 1024, 2048)
                    if cost_primitive_revision4 else (128, 512)
                ),
                "RSP_GEMV_CHUNK": (
                    (2048, 4096, 8192, 16384, 49152)
                    if cost_primitive_revision4
                    else (2048, 4096)
                ),
                "CPU_RSP_WAIT_AND_INVALIDATE": (
                    (128, 256, 512, 1024, 3072, 24576)
                    if cost_primitive_revision4
                    else (64, 128, 24576)
                ),
                "CPU_AFFINE_EPILOGUE": (
                    (388, 772, 52256)
                    if cost_primitive_revision4
                    else (392, 776, 52256)
                ),
            }[event_kind]
        else:
            feature_values = (
                (1024, 2048, 16 * 1024, 64 * 1024, 221184, 256 * 1024)
                if cost_primitive_revision2 and event_kind == "PI_SLAB_FETCH"
                else (1024, 2048)
            )
        if cost_primitive_revision4 and event_kind == "PI_SLAB_FETCH":
            if cost_primitive_scope == "pi_small":
                feature_values = tuple(
                    value for value in feature_values if value <= 2048
                )
            elif cost_primitive_scope == "pi_large":
                feature_values = tuple(
                    value for value in feature_values if value > 2048
                )
        for feature_index, feature_value in enumerate(feature_values):
            alignments = (0, 8) if (
                cost_primitive_revision4
                and (event_kind == "PI_SLAB_FETCH" or event_kind in EXTRACTOR.SP_DMA_COST_EVENTS)
            ) else (None,)
            for alignment_index, alignment in enumerate(alignments):
                for sample in range(3):
                    sample_id = 0 if duplicate_sample and sample == 2 else sample
                    start = (
                        1000 + feature_index * 10000
                        + alignment_index * 1000 + sample * 200
                    )
                    issue = start if duration_semantics == "cpu_elapsed" else start + 2
                    end = issue + 100
                    lower = end - issue
                    upper = end - start
                    fields = [
                        "T64BENCH", "COST_PRIMITIVE",
                        f"event_kind={event_kind}",
                        f"feature_kind={feature_kind}",
                        f"feature_value={feature_value}",
                        "duration_semantics=" + (
                            EXTRACTOR.COST_PRIMITIVE_REVISION2_SEMANTICS[event_kind]
                            if (
                                cost_primitive_revision2
                                or cost_primitive_revision3
                                or cost_primitive_revision4
                            )
                            and event_kind in EXTRACTOR.COST_PRIMITIVE_REVISION2_SEMANTICS
                            else duration_semantics
                        ),
                        f"duration_lower_ticks={lower}",
                        f"duration_upper_ticks={upper}",
                        f"raw_start_counter={start}",
                        f"raw_issue_counter={issue}",
                        f"raw_end_counter={end}",
                        f"sample={sample_id}",
                    ]
                    if cost_primitive_revision4:
                        if (
                            event_kind == "RSP_GEMV_CHUNK"
                            and cost_primitive_scope == "rsp_compute"
                        ):
                            work_boundary = "rsp_vector_dot_compute_only"
                        else:
                            work_boundary = (
                                "gemv_command_including_internal_sp_dma"
                                if event_kind == "RSP_GEMV_CHUNK"
                                else next(iter(EXTRACTOR.COST_PRIMITIVE_WORK_BOUNDARIES[event_kind]))
                            )
                        fields.append(f"work_boundary={work_boundary}")
                    if (
                        event_kind == "RSP_GEMV_CHUNK"
                        and cost_primitive_scope == "rsp_compute"
                    ):
                        fields.extend(
                            [
                                "probe_chunk_rows=32",
                                "probe_group_columns=64",
                                "verify_match=1",
                            ]
                        )
                    if alignment is not None:
                        fields.append(f"rdram_mod_16={alignment}")
                        if event_kind in EXTRACTOR.SP_DMA_COST_EVENTS:
                            fields.append("rsp_dmem_mod_16=0")
                    if event_kind == "RSP_GEMV_CHUNK":
                        fields.append(
                            "kernel_id=t64:kernel:v1:f97ef1e85e093a5253489204"
                        )
                    rows.append(",".join(fields))
                    if (
                        cost_primitive_revision2
                        or cost_primitive_revision3
                        or cost_primitive_revision4
                    ) and event_kind == "PI_SLAB_FETCH":
                        mismatch = (
                            fail_pi_verification
                            and feature_index == 0 and sample == 0
                        )
                        rows.append(
                            "T64BENCH,COST_PRIMITIVE_VERIFY,"
                            "event_kind=PI_SLAB_FETCH,"
                            f"feature_value={feature_value},sample={sample},"
                            + (f"rdram_mod_16={alignment}," if alignment is not None else "")
                            + "expected_signature=12345678,"
                            f"observed_signature={'87654321' if mismatch else '12345678'},"
                            f"chunk_count={1 if unchunked_pi_verification and feature_value == 221184 else max(1, (feature_value + 65535) // 65536)},"
                            f"guard_ok={0 if mismatch else 1},match={0 if mismatch else 1}"
                        )
    if include_overlap:
        rows.append("STATUS,resource_overlap,passed")
        rows.extend("CPU_RSP_OVERLAP,0,1,1,1,1,2" for _ in range(3))
        rows.extend(
            "RDRAM_CONTENTION,mode=cpu_only,working_set_bytes=4096"
            for _ in range(45)
        )
        rows.extend(
            "PI_SP_CONTENTION,mode=pi_only,pi_bytes=1024" for _ in range(30)
        )
        rows.append("T64BENCH,RESOURCE_OVERLAP_DONE,1")
    rows.extend(("T64BENCH,COST_PRIMITIVES_DONE,1", "T64BENCH,DONE"))
    return ("\n".join(rows) + "\n").encode("utf-8")


def schema16_payload(
    *,
    fail_guard: bool = False,
    missing_setup: bool = False,
    bad_source: bool = False,
) -> bytes:
    source = 0x1010000 if bad_source else 0x1010000
    if bad_source:
        source += 4
    rows = [
        "META,schema=16,kind=resource_overlap,overlap_revision=2,"
        "ticks_per_second=46875000,rdram_bytes=8388608,compiler=16.2.0",
        "STATUS,resource_overlap,passed",
    ]
    if not missing_setup:
        rows.append(
            "PI_SP_CONTENTION_SETUP,"
            f"source={source:08x},source_offset=57344,"
            "source_window_remaining=65536,buffer_alignment=0"
        )
    rows.extend("CPU_RSP_OVERLAP,0,1,1,1,1,2" for _ in range(3))
    rows.extend(
        "RDRAM_CONTENTION,mode=cpu_only,working_set_bytes=4096"
        for _ in range(45)
    )
    row_index = 0
    for level, (pi_bytes, rsp_repeats) in enumerate(((4096, 8), (16384, 32))):
        sp_bytes = rsp_repeats * 16 * 32
        for sample in range(5):
            guard = 0 if fail_guard and row_index == 0 else 1
            rows.append(
                "PI_SP_CONTENTION,mode=pi_only,"
                f"level={level},pi_bytes={pi_bytes},rsp_repeats={rsp_repeats},"
                f"sp_bytes={sp_bytes},sample={sample},pi_ticks=10,wall_ticks=10,"
                f"signature=12345678,guard_ok={guard},source={source:08x}"
            )
            rows.append(
                "PI_SP_CONTENTION,mode=sp_dma_only,"
                f"level={level},pi_bytes={pi_bytes},rsp_repeats={rsp_repeats},"
                f"sp_bytes={sp_bytes},sample={sample},sp_ticks=7,wall_ticks=7"
            )
            rows.append(
                "PI_SP_CONTENTION,mode=pi_plus_sp_dma,"
                f"level={level},pi_bytes={pi_bytes},rsp_repeats={rsp_repeats},"
                f"sp_bytes={sp_bytes},sample={sample},sp_drain_ticks=6,"
                "pi_tail_wait_ticks=4,wall_ticks=10,signature=12345678,"
                f"guard_ok=1,source={source:08x}"
            )
            row_index += 1
    rows.extend(("T64BENCH,RESOURCE_OVERLAP_DONE,1", "T64BENCH,DONE"))
    return ("\n".join(rows) + "\n").encode("utf-8")


def schema16_revision3_payload(
    *,
    fail_guard: bool = False,
    missing_setup: bool = False,
    bad_source: bool = False,
    missing_samples: bool = False,
) -> bytes:
    source = 0x1010000 if not bad_source else 0x1010004
    rows = [
        "META,schema=16,kind=resource_overlap,overlap_revision=3,"
        "ticks_per_second=46875000,rdram_bytes=8388608,compiler=16.2.0",
        "STATUS,resource_overlap,passed",
    ]
    rows.append(
        "PI_SP_CONTENTION_SETUP,"
        f"source={source:08x},source_offset=57344,"
        "source_window_remaining=65536,buffer_alignment=0"
    )
    if not missing_setup:
        rows.append(
            "CPU_PI_CONTENTION_SETUP,"
            f"source={source:08x},source_offset=57344,"
            "source_window_remaining=1048576,buffer_alignment=0,levels=9,samples=3"
        )
    rows.extend("CPU_RSP_OVERLAP,0,1,1,1,1,2" for _ in range(3))
    rows.extend(
        "RDRAM_CONTENTION,mode=cpu_only,working_set_bytes=4096"
        for _ in range(45)
    )
    for level, (pi_bytes, rsp_repeats) in enumerate(((4096, 8), (16384, 32))):
        sp_bytes = rsp_repeats * 16 * 32
        for sample in range(5):
            rows.append(
                "PI_SP_CONTENTION,mode=pi_only,"
                f"level={level},pi_bytes={pi_bytes},rsp_repeats={rsp_repeats},"
                f"sp_bytes={sp_bytes},sample={sample},pi_ticks=10,wall_ticks=10,"
                f"signature=12345678,guard_ok=1,source={source:08x}"
            )
            rows.append(
                "PI_SP_CONTENTION,mode=sp_dma_only,"
                f"level={level},pi_bytes={pi_bytes},rsp_repeats={rsp_repeats},"
                f"sp_bytes={sp_bytes},sample={sample},sp_ticks=7,wall_ticks=7"
            )
            rows.append(
                "PI_SP_CONTENTION,mode=pi_plus_sp_dma,"
                f"level={level},pi_bytes={pi_bytes},rsp_repeats={rsp_repeats},"
                f"sp_bytes={sp_bytes},sample={sample},sp_drain_ticks=6,"
                "pi_tail_wait_ticks=4,wall_ticks=10,signature=12345678,"
                f"guard_ok=1,source={source:08x}"
            )
    row_index = 0
    num_levels = 8 if missing_samples else 9
    for level in range(num_levels):
        pi_bytes = (16 * 1024) if (level % 3 == 0) else ((64 * 1024) if (level % 3 == 1) else (256 * 1024))
        for sample in range(3):
            guard = 0 if fail_guard and row_index == 0 else 1
            rows.append(
                "CPU_PI_CONTENTION,mode=cpu_only,"
                f"level={level},cpu_workload=alu,cpu_feature_kind=iter,cpu_feature_value=5000,"
                f"pi_bytes={pi_bytes},sample={sample},cpu_ticks=1000,wall_ticks=1000"
            )
            rows.append(
                "CPU_PI_CONTENTION,mode=pi_only,"
                f"level={level},cpu_workload=alu,cpu_feature_kind=iter,cpu_feature_value=5000,"
                f"pi_bytes={pi_bytes},sample={sample},pi_ticks=2000,wall_ticks=2000,"
                f"signature=12345678,guard_ok={guard},source={source:08x}"
            )
            rows.append(
                "CPU_PI_CONTENTION,mode=cpu_plus_pi,"
                f"level={level},cpu_workload=alu,cpu_feature_kind=iter,cpu_feature_value=5000,"
                f"pi_bytes={pi_bytes},sample={sample},cpu_ticks=1000,pi_ticks=2000,"
                f"pi_tail_wait_ticks=1000,wall_ticks=2000,signature=12345678,"
                f"guard_ok=1,source={source:08x}"
            )
            row_index += 1
    rows.extend(("T64BENCH,RESOURCE_OVERLAP_DONE,1", "T64BENCH,DONE"))
    return ("\n".join(rows) + "\n").encode("utf-8")


def schema18_pi_research_payload(*, fail_case: bool = False) -> bytes:
    rows = [
        "META,schema=18,kind=pi_research,research_revision=1,"
        "scope=rdram_destination_edge,ticks_per_sec=46875000",
    ]
    sizes = (32, 64, 128, 256, 512, 1024)
    placements = (
        ("within_2k", 0x100, None),
        ("ends_at_0x800", None, 0),
        ("cross_8", None, 8),
        ("cross_16", None, 16),
    )
    case_index = 0
    for size in sizes:
        for placement, fixed_start, end_mod in placements:
            if fixed_start is not None:
                dst_mod = fixed_start
                dst_end = fixed_start + size
            else:
                dst_end = end_mod
                dst_mod = (0x800 + dst_end - size) & 0x7FF
            bad = fail_case and case_index == 0
            rows.append(
                "PI_RDRAM_EDGE,"
                f"placement={placement},bytes={size},source_off=16896,"
                "source_mod_2k=512,"
                f"dst_mod_2k={dst_mod},dst_end_mod_2k={dst_end},"
                "expected_crc=12345678,observed_crc=12345678,"
                f"mismatch_bytes={1 if bad else 0},"
                "first_mismatch=4294967295,"
                f"pre_guard_changes=0,post_guard_changes=0,dma_ok=1,"
                f"match={0 if bad else 1},"
                f"raw_start_counter={1000 + case_index * 100},"
                f"raw_issue_counter={1002 + case_index * 100},"
                f"raw_end_counter={1100 + case_index * 100}"
            )
            case_index += 1
    rows.extend((
        "STATUS,pi_research_destination_edge,passed",
        "STATUS,pi_research,passed",
        "T64BENCH,PI_RESEARCH_DONE,1",
        "T64BENCH,DONE",
    ))
    return ("\n".join(rows) + "\n").encode("utf-8")


def schema18_pi_research_revision2_payload(*, fail_transaction: bool = False) -> bytes:
    base = schema18_pi_research_payload().decode("utf-8").splitlines()
    base[0] = (
        "META,schema=18,kind=pi_research,research_revision=2,"
        "scope=rdram_destination_edge+transaction_scale,"
        "ticks_per_sec=46875000"
    )
    terminal = base[-4:]
    rows = base[:-4]
    sizes = (8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 256, 512, 1024)
    row_index = 0
    for size in sizes:
        for sample in range(3):
            bad = fail_transaction and row_index == 0
            rows.append(
                "PI_TRANSACTION_SCALE,"
                f"bytes={size},sample={sample},source_off=25088,"
                "source_mod_2k=512,source_mod_8=0,"
                "dst_mod_2k=256,dst_mod_16=0,"
                "expected_crc=12345678,observed_crc=12345678,"
                f"mismatch_bytes={1 if bad else 0},"
                "pre_guard_changes=0,post_guard_changes=0,"
                f"match={0 if bad else 1},"
                f"raw_start_counter={5000 + row_index * 100},"
                f"raw_issue_counter={5002 + row_index * 100},"
                f"raw_end_counter={5050 + row_index * 100}"
            )
            row_index += 1
    for size in (32, 64):
        for source_mod_8 in (0, 2, 4, 6):
            for dst_mod_16 in (0, 8):
                rows.append(
                    "PI_TRANSACTION_ALIGNMENT,"
                    f"bytes={size},source_off={25088 + source_mod_8},"
                    "source_mod_2k=512,"
                    f"source_mod_8={source_mod_8},dst_mod_2k={256 + dst_mod_16},"
                    f"dst_mod_16={dst_mod_16},"
                    "expected_crc=12345678,observed_crc=12345678,"
                    "mismatch_bytes=0,pre_guard_changes=0,"
                    "post_guard_changes=0,match=1,"
                    f"raw_start_counter={10000 + row_index * 100},"
                    f"raw_issue_counter={10002 + row_index * 100},"
                    f"raw_end_counter={10050 + row_index * 100}"
                )
                row_index += 1
    rows.extend((
        "STATUS,pi_research_transaction_scale,passed",
        "STATUS,pi_research_transaction_alignment,passed",
    ))
    rows.extend(terminal)
    return ("\n".join(rows) + "\n").encode("utf-8")


def schema18_pi_research_revision3_payload(*, fail_row: bool = False) -> bytes:
    rows = [
        "META,schema=18,kind=pi_research,research_revision=3,"
        "scope=sc64_source_row,ticks_per_sec=46875000",
    ]
    row_index = 0
    for size in (64, 256, 1024):
        starts = (
            ("within_2k", 0x100),
            ("ends_at_2k", 0x800 - size),
            ("cross_8", 0x800 - size + 8),
            ("cross_half", 0x800 - size + size // 2),
        )
        for mode, start_mod in starts:
            for sample in range(3):
                bad = fail_row and row_index == 0
                rows_touched = ((start_mod + size - 1) >> 11) + 1
                rows.append(
                    "PI_SOURCE_ROW,"
                    f"mode={mode},bytes={size},sample={sample},"
                    f"source_off={0x12000 + start_mod},"
                    f"source_mod_2k={start_mod},"
                    f"source_end_mod_2k={(start_mod + size) & 0x7ff},"
                    f"source_rows_touched={rows_touched},dst_mod_2k=256,"
                    "expected_crc=12345678,observed_crc=12345678,"
                    f"mismatch_bytes={1 if bad else 0},"
                    "pre_guard_changes=0,post_guard_changes=0,"
                    f"match={0 if bad else 1},"
                    f"raw_start_counter={20000 + row_index * 100},"
                    f"raw_issue_counter={20002 + row_index * 100},"
                    f"raw_end_counter={20050 + row_index * 100}"
                )
                row_index += 1
    for size in (2048, 4096, 8192):
        start_mod = 0x400
        for sample in range(3):
            rows_touched = ((start_mod + size - 1) >> 11) + 1
            rows.append(
                "PI_SOURCE_ROW,"
                f"mode=multirow,bytes={size},sample={sample},"
                f"source_off={0x12000 + start_mod},source_mod_2k={start_mod},"
                f"source_end_mod_2k={(start_mod + size) & 0x7ff},"
                f"source_rows_touched={rows_touched},dst_mod_2k=256,"
                "expected_crc=12345678,observed_crc=12345678,"
                "mismatch_bytes=0,pre_guard_changes=0,"
                "post_guard_changes=0,match=1,"
                f"raw_start_counter={20000 + row_index * 100},"
                f"raw_issue_counter={20002 + row_index * 100},"
                f"raw_end_counter={20050 + row_index * 100}"
            )
            row_index += 1
    rows.extend((
        "STATUS,pi_research_source_row,passed",
        "STATUS,pi_research,passed",
        "T64BENCH,PI_RESEARCH_DONE,1",
        "T64BENCH,DONE",
    ))
    return ("\n".join(rows) + "\n").encode("utf-8")


def schema18_pi_research_revision4_payload(*, fail_decode: bool = False) -> bytes:
    rows = [
        "META,schema=18,kind=pi_research,research_revision=4,"
        "scope=sc64_source_decode_64k,ticks_per_sec=46875000",
    ]
    row_index = 0
    for size in (64, 256, 1024, 4096):
        modes = (
            ("within_before", 0),
            ("ends_at_64k", 0),
            ("cross_half", 1),
            ("within_after", 0),
        )
        for mode, crosses in modes:
            for sample in range(3):
                bad = fail_decode and row_index == 0
                rows.append(
                    "PI_SOURCE_DECODE64K,"
                    f"mode={mode},bytes={size},sample={sample},"
                    f"source_off={0x18000 + row_index * 8},"
                    f"source_cart_addr=0x100{row_index:05x},"
                    f"source_start_upper16=0x1000,"
                    f"source_end_upper16=0x{1001 if crosses else 1000:04x},"
                    f"crosses_64k={crosses},reference_chunks={2 if crosses else 1},"
                    "expected_crc=12345678,observed_crc=12345678,"
                    f"mismatch_bytes={1 if bad else 0},"
                    "pre_guard_changes=0,post_guard_changes=0,dma_ok=1,"
                    f"match={0 if bad else 1},"
                    f"raw_start_counter={30000 + row_index * 100},"
                    f"raw_issue_counter={30002 + row_index * 100},"
                    f"raw_end_counter={30050 + row_index * 100}"
                )
                row_index += 1
    rows.extend((
        "STATUS,pi_research_source_decode64k,passed",
        "STATUS,pi_research,passed",
        "T64BENCH,PI_RESEARCH_DONE,1",
        "T64BENCH,DONE",
    ))
    return ("\n".join(rows) + "\n").encode("utf-8")


def schema18_pi_research_revision5_payload(*, fail_alignment: bool = False) -> bytes:
    rows = [
        "META,schema=18,kind=pi_research,research_revision=5,"
        "scope=transaction_alignment_repeat,ticks_per_sec=46875000",
    ]
    row_index = 0
    for sample in range(7):
        for order in range(8):
            cell = (order + sample * 3) & 7
            source_mod_8 = (cell >> 1) * 2
            dst_mod_16 = (cell & 1) * 8
            bad = fail_alignment and row_index == 0
            rows.append(
                "PI_TRANSACTION_ALIGNMENT,bytes=32,"
                f"sample={sample},order={order},cell={cell},"
                f"source_off={0x6200 + source_mod_8},"
                f"source_mod_2k={0x200 + source_mod_8},"
                f"source_mod_8={source_mod_8},dst_mod_2k={0x100 + dst_mod_16},"
                f"dst_mod_16={dst_mod_16},"
                "expected_crc=12345678,observed_crc=12345678,"
                f"mismatch_bytes={1 if bad else 0},"
                "pre_guard_changes=0,post_guard_changes=0,"
                f"match={0 if bad else 1},"
                f"raw_start_counter={40000 + row_index * 100},"
                f"raw_issue_counter={40002 + row_index * 100},"
                f"raw_end_counter={40050 + row_index * 100}"
            )
            row_index += 1
    rows.extend((
        "STATUS,pi_research_alignment_repeat,passed",
        "STATUS,pi_research,passed",
        "T64BENCH,PI_RESEARCH_DONE,1",
        "T64BENCH,DONE",
    ))
    return ("\n".join(rows) + "\n").encode("utf-8")


def schema19_count_calibration_control_payload() -> bytes:
    rows = [
        "META,hardware_profile_capture=runtime_registers_v2,"
        "dom1_lat=5,dom1_pwd=7,dom1_pgs=15,dom1_rls=1,"
        "ri_mode=0x0000000e,ri_config=0x00000040,"
        "ri_select=0x00000014,ri_refresh=0x007f3634,"
        "ri_latency=0x0000000f,cp0_prid=0x00000b10,"
        "cp1_fcr0=0x00000a00,count_clock_domain=cp0_count,"
        "count_rate_source=nominal_unverified,"
        "count_nominal_ticks_per_second=46875000,"
        "count_calibration_id=none",
        "META,schema=19,kind=count_calibration_control,"
        "ticks_per_sec=46875000,rdram_bytes=8388608,expansion_pak=1,"
        "aux_count_command=0xff000003",
        "STATUS,count_calibration_control,ready",
        "T64BENCH,COUNT_CALIBRATION_CONTROL_DONE,1",
        "T64BENCH,DONE",
    ]
    return ("\n".join(rows) + "\n").encode("utf-8")


def falcon_verify_payload(
    *,
    generated: int = 24,
    prompt_tokens: int = 14,
    golden_match: int = 1,
    output_tokens: int = 24,
    include_decoder_done: bool = True,
) -> bytes:
    rows = [
        "STATUS,actual_decode,passed",
        "STATUS,model_pi_suite,skipped_hardware_verification",
        (
            "T64BENCH,SMOL_TEXT_DONE,"
            f"generated={generated},prompt_tokens={prompt_tokens}"
        ),
        (
            "T64BENCH,FALCON_VERIFY_RESULT,"
            f"generated={generated},prompt_tokens={prompt_tokens},"
            f"golden_match={golden_match}"
        ),
        (
            "T64BENCH,MODEL_OUTPUT,"
            f"token_count={output_tokens},token_fnv1a32=363d3fbf"
        ),
        "T64BENCH,SMOL_RUN_DONE,1",
    ]
    if include_decoder_done:
        rows.append("T64BENCH,FALCON_DECODER_DONE,1")
    rows.extend(("STATUS,capture,passed", "T64BENCH,DONE"))
    return ("\n".join(rows) + "\n").encode("utf-8")


class CostPrimitiveExtractorTests(unittest.TestCase):
    def test_rom_build_id_meta_can_precede_schema_meta(self):
        build_id = "t64rom1:0123456789abcdef01234567"
        payload = f"META,rom_build_id={build_id}\n".encode() + schema17_payload()
        text, schema = EXTRACTOR.parse_payload(payload, EXTRACTOR.DONE)
        self.assertEqual(schema, 17)
        self.assertIn(build_id, text)


    def test_complete_falcon_hardware_verify_validates_without_component_schema(self):
        text, schema = EXTRACTOR.parse_payload(
            falcon_verify_payload(), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 0)
        self.assertEqual(
            EXTRACTOR.payload_kind(text, schema),
            "falcon_hardware_verify",
        )

    def test_falcon_hardware_verify_rejects_golden_mismatch(self):
        with self.assertRaisesRegex(ValueError, "failing FALCON_VERIFY_RESULT"):
            EXTRACTOR.parse_payload(
                falcon_verify_payload(golden_match=0), EXTRACTOR.DONE
            )

    def test_falcon_hardware_verify_rejects_missing_terminal_event(self):
        with self.assertRaisesRegex(ValueError, "terminal events"):
            EXTRACTOR.parse_payload(
                falcon_verify_payload(include_decoder_done=False),
                EXTRACTOR.DONE,
            )

    def test_falcon_hardware_verify_rejects_output_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, "token_count is not 24"):
            EXTRACTOR.parse_payload(
                falcon_verify_payload(output_tokens=23), EXTRACTOR.DONE
            )

    def test_complete_pi_research_revision1_validates(self):
        text, schema = EXTRACTOR.parse_payload(
            schema18_pi_research_payload(), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 18)
        self.assertEqual(text.count("PI_RDRAM_EDGE,"), 24)

    def test_complete_pi_research_revision2_validates(self):
        text, schema = EXTRACTOR.parse_payload(
            schema18_pi_research_revision2_payload(), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 18)
        self.assertEqual(text.count("PI_TRANSACTION_SCALE,"), 39)
        self.assertEqual(text.count("PI_TRANSACTION_ALIGNMENT,"), 16)

    def test_pi_research_revision2_rejects_failing_transaction(self):
        with self.assertRaisesRegex(ValueError, "failing transaction"):
            EXTRACTOR.parse_payload(
                schema18_pi_research_revision2_payload(fail_transaction=True),
                EXTRACTOR.DONE,
            )

    def test_complete_pi_research_revision3_source_row_validates(self):
        text, schema = EXTRACTOR.parse_payload(
            schema18_pi_research_revision3_payload(), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 18)
        self.assertEqual(text.count("PI_SOURCE_ROW,"), 45)

    def test_pi_research_revision3_rejects_failing_source_row(self):
        with self.assertRaisesRegex(ValueError, "failing PI_SOURCE_ROW"):
            EXTRACTOR.parse_payload(
                schema18_pi_research_revision3_payload(fail_row=True),
                EXTRACTOR.DONE,
            )

    def test_complete_pi_research_revision5_alignment_repeat_validates(self):
        text, schema = EXTRACTOR.parse_payload(
            schema18_pi_research_revision5_payload(), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 18)
        self.assertEqual(text.count("PI_TRANSACTION_ALIGNMENT,"), 56)

    def test_pi_research_revision5_rejects_failing_alignment(self):
        with self.assertRaisesRegex(ValueError, "failing alignment rows"):
            EXTRACTOR.parse_payload(
                schema18_pi_research_revision5_payload(fail_alignment=True),
                EXTRACTOR.DONE,
            )

    def test_complete_count_calibration_control_validates(self):
        text, schema = EXTRACTOR.parse_payload(
            schema19_count_calibration_control_payload(), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 19)
        self.assertIn("COUNT_CALIBRATION_CONTROL_DONE,1", text)

    def test_complete_pi_research_revision4_decode64k_validates(self):
        text, schema = EXTRACTOR.parse_payload(
            schema18_pi_research_revision4_payload(), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 18)
        self.assertEqual(text.count("PI_SOURCE_DECODE64K,"), 48)

    def test_pi_research_revision4_rejects_failing_decode64k(self):
        with self.assertRaisesRegex(ValueError, "failing PI_SOURCE_DECODE64K"):
            EXTRACTOR.parse_payload(
                schema18_pi_research_revision4_payload(fail_decode=True),
                EXTRACTOR.DONE,
            )

    def test_pi_research_rejects_failing_destination_edge_case(self):
        with self.assertRaisesRegex(ValueError, "failing PI_RDRAM_EDGE"):
            EXTRACTOR.parse_payload(
                schema18_pi_research_payload(fail_case=True), EXTRACTOR.DONE
            )

    def test_schema16_revision2_overlap_validates(self):
        text, schema = EXTRACTOR.parse_payload(schema16_payload(), EXTRACTOR.DONE)
        self.assertEqual(schema, 16)
        self.assertEqual(text.count("PI_SP_CONTENTION,mode="), 30)

    def test_schema16_revision2_rejects_guard_failure(self):
        with self.assertRaisesRegex(ValueError, "failing PI/SP destination guards"):
            EXTRACTOR.parse_payload(schema16_payload(fail_guard=True), EXTRACTOR.DONE)

    def test_schema16_revision2_requires_setup_row(self):
        with self.assertRaisesRegex(ValueError, "PI_SP_CONTENTION_SETUP"):
            EXTRACTOR.parse_payload(schema16_payload(missing_setup=True), EXTRACTOR.DONE)

    def test_schema16_revision2_rejects_unsafe_source(self):
        with self.assertRaisesRegex(ValueError, "64 KiB-window safe"):
            EXTRACTOR.parse_payload(schema16_payload(bad_source=True), EXTRACTOR.DONE)

    def test_schema16_revision3_overlap_validates(self):
        text, schema = EXTRACTOR.parse_payload(schema16_revision3_payload(), EXTRACTOR.DONE)
        self.assertEqual(schema, 16)
        self.assertEqual(text.count("PI_SP_CONTENTION,mode="), 30)
        self.assertEqual(text.count("CPU_PI_CONTENTION,mode="), 81)

    def test_schema16_revision3_rejects_missing_samples(self):
        with self.assertRaisesRegex(ValueError, "81 CPU/PI contention samples"):
            EXTRACTOR.parse_payload(
                schema16_revision3_payload(missing_samples=True), EXTRACTOR.DONE
            )

    def test_schema16_revision3_rejects_guard_failure(self):
        with self.assertRaisesRegex(ValueError, "failing CPU/PI destination guards"):
            EXTRACTOR.parse_payload(
                schema16_revision3_payload(fail_guard=True), EXTRACTOR.DONE
            )

    def test_schema16_revision3_requires_setup_row(self):
        with self.assertRaisesRegex(ValueError, "CPU_PI_CONTENTION_SETUP"):
            EXTRACTOR.parse_payload(
                schema16_revision3_payload(missing_setup=True), EXTRACTOR.DONE
            )

    def test_complete_cost_primitive_payload_validates(self):
        text, schema = EXTRACTOR.parse_payload(
            schema17_payload(), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 17)
        self.assertEqual(text.count("T64BENCH,COST_PRIMITIVE,"), 48)

    def test_complete_cost_primitive_revision2_extended_pi_validates(self):
        text, schema = EXTRACTOR.parse_payload(
            schema17_payload(cost_primitive_revision2=True), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 17)
        self.assertEqual(text.count("T64BENCH,COST_PRIMITIVE,"), 60)
        self.assertEqual(text.count("T64BENCH,COST_PRIMITIVE_VERIFY,"), 18)
        self.assertIn("feature_value=221184", text)

    def test_complete_cost_primitive_revision3_falcon_scale_validates(self):
        text, schema = EXTRACTOR.parse_payload(
            schema17_payload(cost_primitive_revision3=True), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 17)
        self.assertEqual(text.count("T64BENCH,COST_PRIMITIVE,"), 72)
        self.assertIn("feature_value=3104", text)
        self.assertIn("feature_value=1024", text)
        self.assertIn("feature_value=24576", text)
        self.assertIn("feature_value=52256", text)

    def test_complete_cost_primitive_revision4_work_boundaries_validate(self):
        text, schema = EXTRACTOR.parse_payload(
            schema17_payload(cost_primitive_revision4=True), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 17)
        self.assertEqual(text.count("T64BENCH,COST_PRIMITIVE,"), 255)
        self.assertIn("work_boundary=gemv_command_including_internal_sp_dma", text)
        self.assertNotIn("work_boundary=pending_rsp_wait_plus_invalidate", text)
        self.assertIn("work_boundary=drained_rsp_wait_plus_invalidate", text)
        self.assertIn("work_boundary=pi_dma_to_rdram,rdram_mod_16=0", text)
        self.assertIn("work_boundary=pi_dma_to_rdram,rdram_mod_16=8", text)
        self.assertEqual(text.count("T64BENCH,COST_PRIMITIVE_VERIFY,"), 78)
        self.assertIn("rdram_mod_16=0,rsp_dmem_mod_16=0", text)
        self.assertIn("rdram_mod_16=8,rsp_dmem_mod_16=0", text)
        self.assertIn("feature_value=388", text)
        self.assertIn("feature_value=772", text)

    def test_cost_primitive_revision4_scopes_validate_exact_partitions(self):
        expected = {
            "pi_small": (54, 54),
            "pi_large": (24, 24),
            "sp_in": (84, 0),
            "sp_out": (42, 0),
            "cpu_rsp": (51, 0),
            "rsp_compute": (15, 0),
        }
        for scope, (cost_rows, verify_rows) in expected.items():
            with self.subTest(scope=scope):
                text, schema = EXTRACTOR.parse_payload(
                    schema17_payload(
                        cost_primitive_revision4=True,
                        cost_primitive_scope=scope,
                    ),
                    EXTRACTOR.DONE,
                )
                self.assertEqual(schema, 17)
                self.assertEqual(
                    text.count("T64BENCH,COST_PRIMITIVE,"), cost_rows
                )
                self.assertEqual(
                    text.count("T64BENCH,COST_PRIMITIVE_VERIFY,"), verify_rows
                )
                self.assertIn(f"cost_primitive_scope={scope}", text)

    def test_rsp_compute_scope_rejects_failed_verification(self):
        payload = schema17_payload(
            cost_primitive_revision4=True,
            cost_primitive_scope="rsp_compute",
        ).replace(b"verify_match=1", b"verify_match=0", 1)
        with self.assertRaisesRegex(ValueError, "geometry/correctness validation"):
            EXTRACTOR.parse_payload(payload, EXTRACTOR.DONE)

    def test_rsp_compute_scope_rejects_composite_boundary(self):
        payload = schema17_payload(
            cost_primitive_revision4=True,
            cost_primitive_scope="rsp_compute",
        ).replace(
            b"work_boundary=rsp_vector_dot_compute_only",
            b"work_boundary=gemv_command_including_internal_sp_dma",
            1,
        )
        with self.assertRaisesRegex(ValueError, "requires compute-only RSP boundary"):
            EXTRACTOR.parse_payload(payload, EXTRACTOR.DONE)

    def test_cost_primitive_revision4_rejects_unknown_scope(self):
        payload = schema17_payload(cost_primitive_revision4=True).replace(
            b"cost_primitive_scope=all",
            b"cost_primitive_scope=bogus",
            1,
        )
        with self.assertRaisesRegex(ValueError, "unsupported cost primitive scope"):
            EXTRACTOR.parse_payload(payload, EXTRACTOR.DONE)

    def test_cost_primitive_revision4_rejects_invalid_pi_alignment(self):
        payload = schema17_payload(cost_primitive_revision4=True).replace(
            b"work_boundary=pi_dma_to_rdram,rdram_mod_16=8",
            b"work_boundary=pi_dma_to_rdram,rdram_mod_16=4",
            1,
        )
        with self.assertRaisesRegex(ValueError, "unsupported RDRAM alignment"):
            EXTRACTOR.parse_payload(payload, EXTRACTOR.DONE)

    def test_cost_primitive_revision4_rejects_invalid_sp_dma_alignment(self):
        payload = schema17_payload(cost_primitive_revision4=True).replace(
            b"rdram_mod_16=8,rsp_dmem_mod_16=0",
            b"rdram_mod_16=4,rsp_dmem_mod_16=0",
            1,
        )
        with self.assertRaisesRegex(ValueError, "unsupported RDRAM alignment"):
            EXTRACTOR.parse_payload(payload, EXTRACTOR.DONE)

    def test_cost_primitive_revision4_rejects_missing_sp_dma_alignment_cell(self):
        payload = schema17_payload(cost_primitive_revision4=True)
        lines = payload.decode().splitlines()
        removed = False
        kept = []
        for line in lines:
            if (
                not removed
                and "event_kind=SP_DMA_WEIGHT_TO_DMEM" in line
                and "feature_value=1024" in line
                and "sample=2" in line
                and "rdram_mod_16=8" in line
            ):
                removed = True
                continue
            kept.append(line)
        self.assertTrue(removed)
        with self.assertRaisesRegex(ValueError, "alignment grid|duplicate/missing"):
            EXTRACTOR.parse_payload(("\n".join(kept) + "\n").encode(), EXTRACTOR.DONE)

    def test_cost_primitive_revision4_requires_work_boundary(self):
        payload = schema17_payload(cost_primitive_revision4=True).replace(
            b",work_boundary=pi_dma_to_rdram",
            b"",
            1,
        )
        with self.assertRaisesRegex(ValueError, "invalid work_boundary"):
            EXTRACTOR.parse_payload(payload, EXTRACTOR.DONE)

    def test_cost_primitive_revision2_rejects_pi_verification_failure(self):
        with self.assertRaisesRegex(ValueError, "failing PI_SLAB_FETCH verification"):
            EXTRACTOR.parse_payload(
                schema17_payload(
                    cost_primitive_revision2=True,
                    fail_pi_verification=True,
                ),
                EXTRACTOR.DONE,
            )

    def test_cost_primitive_revision2_rejects_unchunked_projection_fetch(self):
        with self.assertRaisesRegex(ValueError, "invalid 64 KiB-safe PI chunk counts"):
            EXTRACTOR.parse_payload(
                schema17_payload(
                    cost_primitive_revision2=True,
                    unchunked_pi_verification=True,
                ),
                EXTRACTOR.DONE,
            )

    def test_cost_primitive_revision_rejects_zero(self):
        payload = schema17_payload(cost_primitive_revision2=True).replace(
            b"cost_primitive_revision=2",
            b"cost_primitive_revision=0",
            1,
        )
        with self.assertRaisesRegex(
            ValueError, "unsupported schema-17 cost primitive revision 0"
        ):
            EXTRACTOR.parse_payload(payload, EXTRACTOR.DONE)

    def test_complete_cost_primitive_v2_profile_validates(self):
        _text, schema = EXTRACTOR.parse_payload(
            schema17_payload(runtime_profile_v2=True), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 17)

    def test_v2_nominal_rate_rejects_non_none_calibration_id(self):
        payload = schema17_payload(runtime_profile_v2=True).decode("utf-8").replace(
            "count_calibration_id=none",
            "count_calibration_id=t64:count_calibration:v1:0123456789abcdef01234567",
            1,
        ).encode("utf-8")
        with self.assertRaisesRegex(ValueError, "calibration_id=none"):
            EXTRACTOR.parse_payload(payload, EXTRACTOR.DONE)

    def test_combined_overlap_and_cost_payload_validates(self):
        _text, schema = EXTRACTOR.parse_payload(
            schema17_payload(include_overlap=True), EXTRACTOR.DONE
        )
        self.assertEqual(schema, 17)

    def test_duplicate_sample_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate/missing sample IDs"):
            EXTRACTOR.parse_payload(
                schema17_payload(duplicate_sample=True), EXTRACTOR.DONE
            )

    def test_duration_bounds_must_match_raw_counters(self):
        payload = schema17_payload().decode("utf-8").replace(
            "duration_upper_ticks=102", "duration_upper_ticks=103", 1
        ).encode("utf-8")
        with self.assertRaisesRegex(ValueError, "disagrees with raw counters"):
            EXTRACTOR.parse_payload(payload, EXTRACTOR.DONE)


if __name__ == "__main__":
    unittest.main()
