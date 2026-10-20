from __future__ import annotations

from codesign.tools.analyze_probe_rom2_v1 import analyze_probe_rom2


def _case(case_id, family, label, settings, unit, tick_interval):
    return {
        "id": case_id,
        "family": family,
        "label": label,
        "settings": settings,
        "samples": 3,
        "prediction": {
            "unit": unit,
            "predicted_count_ticks_interval": tick_interval,
        },
    }


def _row(tag, case_id, sample, duration, *, pi=False, pi_duration=100):
    # Deliberately cross the uint32 Count wrap boundary.
    work_start = 0xFFFFFFF0
    work_end = (work_start + duration) & 0xFFFFFFFF
    issue = 0xFFFFFFF0
    pi_end = (issue + pi_duration) & 0xFFFFFFFF if pi else 0
    return (
        f"{tag},{case_id},{sample},{work_start:08x},{issue:08x},"
        f"{work_start:08x},{work_end:08x},{pi_end:08x},12345678,87654321,1,{int(pi)}"
    )


def _synthetic_capture():
    cases = [
        _case(0, "SP_DMA", "sp_32_solo", {
            "bytes": 32, "condition": "solo", "rdram_mod16": 0,
            "dmem_offset": 0, "pi_timing": None,
        }, "MB/s", [1, 200]),
        _case(1, "SP_DMA", "sp_32_pi", {
            "bytes": 32, "condition": "pi_pwd5", "rdram_mod16": 0,
            "dmem_offset": 0, "pi_timing": [5, 5, 15, 1],
        }, "MB/s", [1, 200]),
        _case(2, "SP_DMA", "sp_64_solo", {
            "bytes": 64, "condition": "solo", "rdram_mod16": 0,
            "dmem_offset": 0, "pi_timing": None,
        }, "MB/s", [1, 200]),
        _case(3, "SP_DMA", "sp_64_pi", {
            "bytes": 64, "condition": "pi_pwd5", "rdram_mod16": 0,
            "dmem_offset": 0, "pi_timing": [5, 5, 15, 1],
        }, "MB/s", [1, 200]),
        _case(4, "CACHE", "cache_warm_solo", {
            "working_set_bytes": 64, "read_passes": 2,
            "condition": "solo", "mode": "warm_4k", "pi_timing": None,
        }, "MB/s", [1, 200]),
        _case(5, "CACHE", "cache_warm_pi", {
            "working_set_bytes": 64, "read_passes": 2,
            "condition": "pi_pwd5", "mode": "warm_4k",
            "pi_timing": [5, 5, 15, 1],
        }, "MB/s", [1, 200]),
        _case(6, "CPU_GEMV", "cpu_gemv_solo", {
            "rows": 4, "columns": 4, "weight_format": "i8",
            "activation_format": "i8", "cache_mode": "warm_replay",
            "condition": "solo", "pi_timing": None,
        }, "MMAC/s", [1, 200]),
        _case(7, "CPU_GEMV", "cpu_gemv_pi", {
            "rows": 4, "columns": 4, "weight_format": "i8",
            "activation_format": "i8", "cache_mode": "warm_replay",
            "condition": "pi_pwd5", "pi_timing": [5, 5, 15, 1],
        }, "MMAC/s", [1, 200]),
    ]
    manifest = {
        "manifest_schema": "tensor64_probe_rom2_run_manifest_v1",
        "task_id": "synthetic",
        "case_count": len(cases),
        "record_count": 3 * len(cases),
        "repetitions": {"measured_per_case": 3},
        "prediction_freeze": {"nominal_ticks_per_second": 1000},
        "pi_stream": {"transfer_bytes": 128},
        "cases": cases,
    }
    lines = [
        "META,kind=probe_rom2,schema=1,ticks_per_second=1000,"
        "count_clock_domain=cp0_count,pi_timing=5/5/15/1",
    ]
    durations = {
        0: [19, 20, 21], 1: [19, 20, 21],
        2: [29, 30, 31], 3: [30, 31, 32],
        4: [63, 64, 65], 5: [64, 65, 66],
        6: [7, 8, 9], 7: [8, 9, 10],
    }
    for case in cases:
        case_id = case["id"]
        is_pi = case["settings"]["condition"] == "pi_pwd5"
        tag = {"SP_DMA": "SP_DMA", "CACHE": "CACHE", "CPU_GEMV": "CPU"}[case["family"]]
        lines.extend(
            _row(tag, case_id, sample, duration, pi=is_pi)
            for sample, duration in enumerate(durations[case_id])
        )
    return manifest, "\n".join(lines) + "\n"


def test_analyze_probe_rom2_synthetic_capture():
    manifest, telemetry = _synthetic_capture()
    result = analyze_probe_rom2(manifest, telemetry)

    assert result["record_count"] == 24
    assert result["overlap_validated_record_count"] == 12
    assert result["cases"]["0"]["work_duration_ticks"]["median"] == 20
    assert result["cases"]["0"]["work_duration_ticks"]["p10"] == 19.2
    assert result["cases"]["0"]["work_duration_ticks"]["p90"] == 20.8
    assert result["cases"]["0"]["derived_rate_median"] == 0.0016
    assert result["cases"]["3"]["solo_vs_pi_pwd5"]["delta_ticks"] == 1
    assert result["cases"]["1"]["pi_dma_during_overlap"]["duration_ticks"]["median"] == 100
    assert result["pi_dma_overlap_summary"]["derived_rate_median_decimal_MB_per_second"] == 0.00128

    solo_fit = result["sp_dma_fixed_overhead_fit"]["solo"]
    assert solo_fit["intercept_ticks"] == 10
    assert solo_fit["slope_ticks_per_byte"] == 0.3125
    assert solo_fit["rmse_ticks"] == 0


def test_analyzer_rejects_missing_sample():
    manifest, telemetry = _synthetic_capture()
    telemetry = "\n".join(telemetry.splitlines()[:-1]) + "\n"
    manifest["record_count"] -= 1

    try:
        analyze_probe_rom2(manifest, telemetry)
    except ValueError as exc:
        assert "case 7" in str(exc)
    else:
        raise AssertionError("incomplete case unexpectedly analyzed")
