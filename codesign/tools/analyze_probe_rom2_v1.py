#!/usr/bin/env python3
"""Analyze the held-out physical Probe ROM 2 capture against its frozen manifest."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


UINT32 = 1 << 32
FAMILY_TAGS = {"SP_DMA": "SP_DMA", "CACHE": "CACHE", "CPU_GEMV": "CPU"}
SUPPORTED_FAMILIES = frozenset(FAMILY_TAGS)


class ProbeAnalysisError(ValueError):
    """Raised when the capture or frozen manifest is incomplete or inconsistent."""


def _percentile(values: list[float], probability: float) -> float:
    """Return the inclusive, linearly interpolated percentile (NumPy default)."""
    if not values:
        raise ProbeAnalysisError("cannot summarize an empty sample")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median": float(statistics.median(values)),
        "p10": float(_percentile(values, 0.10)),
        "p90": float(_percentile(values, 0.90)),
        "minimum": float(min(values)),
        "maximum": float(max(values)),
    }


def _parse_meta(line: str, line_number: int) -> dict[str, str]:
    result: dict[str, str] = {}
    for field in line.strip().split(",")[1:]:
        if "=" not in field:
            continue
        key, value = field.split("=", 1)
        result[key] = value
    if result.get("kind") != "probe_rom2":
        raise ProbeAnalysisError(f"line {line_number}: unexpected META kind")
    return result


def _parse_hex(value: str, field: str, line_number: int) -> int:
    try:
        parsed = int(value, 16)
    except ValueError as exc:
        raise ProbeAnalysisError(
            f"line {line_number}: invalid {field} hex value {value!r}"
        ) from exc
    if parsed < 0 or parsed >= UINT32:
        raise ProbeAnalysisError(f"line {line_number}: {field} is not uint32")
    return parsed


def _parse_records(telemetry_text: str) -> tuple[dict[str, str], list[dict[str, Any]]]:
    meta: dict[str, str] | None = None
    records: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(telemetry_text.splitlines(), 1):
        line = raw_line.strip()
        if line.startswith("META,"):
            meta = _parse_meta(line, line_number)
            continue
        tag = line.split(",", 1)[0]
        if tag not in {"SP_DMA", "CACHE", "CPU"}:
            continue
        fields = line.split(",")
        if len(fields) != 12:
            raise ProbeAnalysisError(
                f"line {line_number}: expected 12 comma-separated telemetry fields"
            )
        try:
            case_id = int(fields[1], 10)
            sample = int(fields[2], 10)
            valid = int(fields[10], 10)
            overlap = int(fields[11], 10)
        except ValueError as exc:
            raise ProbeAnalysisError(
                f"line {line_number}: invalid integer telemetry field"
            ) from exc
        if valid not in (0, 1) or overlap not in (0, 1):
            raise ProbeAnalysisError(
                f"line {line_number}: valid/overlap fields must be 0 or 1"
            )
        records.append({
            "tag": tag,
            "case_id": case_id,
            "sample": sample,
            "start": _parse_hex(fields[3], "start", line_number),
            "issue": _parse_hex(fields[4], "issue", line_number),
            "work_start": _parse_hex(fields[5], "work_start", line_number),
            "work_end": _parse_hex(fields[6], "work_end", line_number),
            "pi_end": _parse_hex(fields[7], "pi_end", line_number),
            "result_crc32": fields[8].lower(),
            "pi_crc32": fields[9].lower(),
            "valid": valid,
            "overlap": overlap,
            "line_number": line_number,
        })
    if meta is None:
        raise ProbeAnalysisError("telemetry is missing the Probe ROM 2 META row")
    return meta, records


def _work_units(case: dict[str, Any]) -> tuple[int, str]:
    family = case["family"]
    settings = case["settings"]
    if family == "SP_DMA":
        return int(settings["bytes"]), "transferred_bytes"
    if family == "CACHE":
        return (
            int(settings["working_set_bytes"]) * int(settings["read_passes"]),
            "working_set_bytes_times_read_passes",
        )
    if family == "CPU_GEMV":
        return int(settings["rows"]) * int(settings["columns"]), "macs"
    raise ProbeAnalysisError(f"unsupported manifest family {family!r}")


def _ticks_per_second(meta: dict[str, str], manifest: dict[str, Any]) -> int:
    try:
        ticks = int(meta["ticks_per_second"], 10)
    except (KeyError, ValueError) as exc:
        raise ProbeAnalysisError("META is missing a valid ticks_per_second") from exc
    frozen_ticks = int(manifest["prediction_freeze"]["nominal_ticks_per_second"])
    if ticks != frozen_ticks:
        raise ProbeAnalysisError(
            f"META tick rate {ticks} differs from frozen manifest rate {frozen_ticks}"
        )
    if meta.get("count_clock_domain") != "cp0_count":
        raise ProbeAnalysisError("capture is not in the CP0 Count domain")
    return ticks


def _ols_fit(points: list[dict[str, Any]], ticks_per_second: int) -> dict[str, Any]:
    if len(points) < 2 or len({point["bytes"] for point in points}) < 2:
        raise ProbeAnalysisError("SP DMA affine fit needs at least two transfer sizes")
    xs = [float(point["bytes"]) for point in points]
    ys = [float(point["median_ticks"]) for point in points]
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
    intercept = y_mean - slope * x_mean
    residuals = []
    for point in points:
        predicted = intercept + slope * point["bytes"]
        residuals.append({
            "case_id": point["case_id"],
            "bytes": point["bytes"],
            "rdram_mod16": point["rdram_mod16"],
            "observed_median_ticks": point["median_ticks"],
            "predicted_ticks": predicted,
            "residual_ticks": point["median_ticks"] - predicted,
        })
    residual_sum = sum(item["residual_ticks"] ** 2 for item in residuals)
    total_sum = sum((y - y_mean) ** 2 for y in ys)
    r_squared = 1.0 if total_sum == 0 and residual_sum == 0 else (
        1.0 - residual_sum / total_sum if total_sum else 0.0
    )
    return {
        "sample_count_cases": len(points),
        "fit": "ordinary_least_squares_on_per_case_medians",
        "duration_boundary": "work_end_minus_work_start",
        "intercept_ticks": intercept,
        "slope_ticks_per_byte": slope,
        "asymptotic_decimal_MB_per_second": ticks_per_second / slope / 1_000_000
        if slope > 0 else None,
        "r_squared": r_squared,
        "rmse_ticks": math.sqrt(residual_sum / len(residuals)),
        "max_abs_residual_ticks": max(
            abs(item["residual_ticks"]) for item in residuals
        ),
        "residuals": residuals,
    }


def analyze_probe_rom2(
    manifest: dict[str, Any], telemetry_text: str
) -> dict[str, Any]:
    """Return all per-case statistics and fit diagnostics for a verified capture."""
    if manifest.get("manifest_schema") != "tensor64_probe_rom2_run_manifest_v1":
        raise ProbeAnalysisError("unexpected Probe ROM 2 manifest schema")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or len(cases) != manifest.get("case_count"):
        raise ProbeAnalysisError("manifest case list/count is inconsistent")

    meta, rows = _parse_records(telemetry_text)
    ticks_per_second = _ticks_per_second(meta, manifest)
    case_by_id = {int(case["id"]): case for case in cases}
    if len(case_by_id) != len(cases):
        raise ProbeAnalysisError("manifest case ids are duplicated")
    if len(rows) != int(manifest["record_count"]):
        raise ProbeAnalysisError(
            f"capture has {len(rows)} records; manifest expects {manifest['record_count']}"
        )

    rows_by_case: dict[int, list[dict[str, Any]]] = {case_id: [] for case_id in case_by_id}
    seen_samples: set[tuple[int, int]] = set()
    for row in rows:
        case_id = row["case_id"]
        if case_id not in case_by_id:
            raise ProbeAnalysisError(
                f"line {row['line_number']}: case id {case_id} is absent from manifest"
            )
        case = case_by_id[case_id]
        expected_tag = FAMILY_TAGS.get(case.get("family"))
        if row["tag"] != expected_tag:
            raise ProbeAnalysisError(
                f"line {row['line_number']}: {row['tag']} tag does not match case {case_id}"
            )
        sample_key = (case_id, row["sample"])
        if sample_key in seen_samples:
            raise ProbeAnalysisError(f"duplicate sample {sample_key}")
        seen_samples.add(sample_key)
        if row["valid"] != 1:
            raise ProbeAnalysisError(
                f"line {row['line_number']}: invalid work/PI CRC record"
            )
        expected_result_crc = case.get("expected_result_crc32")
        if expected_result_crc is not None and row["result_crc32"] != str(
            expected_result_crc
        ).lower():
            raise ProbeAnalysisError(
                f"line {row['line_number']}: result CRC does not match frozen manifest"
            )
        duration = (row["work_end"] - row["work_start"]) % UINT32
        if duration <= 0:
            raise ProbeAnalysisError(
                f"line {row['line_number']}: nonpositive work duration"
            )
        row["work_ticks"] = duration
        condition = case["settings"]["condition"]
        if condition == "solo" and row["overlap"]:
            raise ProbeAnalysisError(
                f"line {row['line_number']}: solo record claims PI overlap"
            )
        if condition == "pi_pwd5" and not row["overlap"]:
            raise ProbeAnalysisError(
                f"line {row['line_number']}: PI condition lacks validated overlap"
            )
        if condition == "pi_pwd5":
            expected_pi_crc = manifest["pi_stream"].get("expected_dma_crc32")
            if expected_pi_crc is not None and row["pi_crc32"] != str(
                expected_pi_crc
            ).lower():
                raise ProbeAnalysisError(
                    f"line {row['line_number']}: PI CRC does not match frozen manifest"
                )
            pi_duration = (row["pi_end"] - row["issue"]) % UINT32
            if pi_duration <= 0:
                raise ProbeAnalysisError(
                    f"line {row['line_number']}: nonpositive PI issue-to-end duration"
                )
            row["pi_duration_ticks"] = pi_duration
        rows_by_case[case_id].append(row)

    summaries: dict[str, dict[str, Any]] = {}
    for case_id, case in case_by_id.items():
        case_rows = rows_by_case[case_id]
        expected_samples = int(case.get("samples", manifest["repetitions"]["measured_per_case"]))
        sample_ids = sorted(row["sample"] for row in case_rows)
        if len(case_rows) != expected_samples or sample_ids != list(range(expected_samples)):
            raise ProbeAnalysisError(
                f"case {case_id}: sample ids/count {sample_ids} do not match "
                f"expected 0..{expected_samples - 1}"
            )
        durations = [row["work_ticks"] for row in case_rows]
        ticks = _summary(durations)
        units, units_description = _work_units(case)
        rate = units * ticks_per_second / ticks["median"] / 1_000_000
        prediction = case["prediction"]
        predicted_ticks = [int(value) for value in prediction["predicted_count_ticks_interval"]]
        if len(predicted_ticks) != 2 or predicted_ticks[0] > predicted_ticks[1]:
            raise ProbeAnalysisError(f"case {case_id}: invalid frozen tick interval")
        item: dict[str, Any] = {
            "case_id": case_id,
            "family": case["family"],
            "label": case["label"],
            "settings": case["settings"],
            "work_units": units,
            "work_units_description": units_description,
            "unit": prediction["unit"],
            "work_duration_ticks": ticks,
            "derived_rate_median": rate,
            "frozen_count_ticks_interval": predicted_ticks,
            "median_inside_frozen_interval": predicted_ticks[0] <= ticks["median"] <= predicted_ticks[1],
            "record_count": len(case_rows),
            "overlap_validated_count": sum(row["overlap"] for row in case_rows),
        }
        if case["settings"]["condition"] == "pi_pwd5":
            pi_ticks = _summary([row["pi_duration_ticks"] for row in case_rows])
            pi_bytes = int(manifest["pi_stream"]["transfer_bytes"])
            pi_rate = pi_bytes * ticks_per_second / pi_ticks["median"] / 1_000_000
            item["pi_dma_during_overlap"] = {
                "duration_ticks": pi_ticks,
                "transfer_bytes": pi_bytes,
                "duration_boundary": "pi_end_minus_issue",
                "derived_rate_median_decimal_MB_per_second": pi_rate,
                "overlap_validated_records": sum(row["overlap"] for row in case_rows),
            }
        summaries[str(case_id)] = item

    # Link each solo measurement to its matching concurrent case.
    pair_groups: dict[tuple[Any, ...], dict[str, int]] = {}
    for case_id, case in case_by_id.items():
        settings = case["settings"]
        signature = (
            case["family"],
            tuple(sorted(
                (key, json.dumps(value, sort_keys=True))
                for key, value in settings.items()
                if key not in {"condition", "pi_timing"}
            )),
        )
        pair_groups.setdefault(signature, {})[settings["condition"]] = case_id
    paired_deltas: dict[str, list[float]] = {family: [] for family in SUPPORTED_FAMILIES}
    for (family, _), pair in pair_groups.items():
        if set(pair) != {"solo", "pi_pwd5"}:
            continue
        solo_id = pair["solo"]
        pi_id = pair["pi_pwd5"]
        solo_ticks = summaries[str(solo_id)]["work_duration_ticks"]["median"]
        pi_ticks = summaries[str(pi_id)]["work_duration_ticks"]["median"]
        delta = pi_ticks - solo_ticks
        delta_pct = (delta / solo_ticks) * 100
        paired_deltas[family].append(delta_pct)
        shared = {
            "solo_case_id": solo_id,
            "pi_pwd5_case_id": pi_id,
            "solo_median_ticks": solo_ticks,
            "pi_pwd5_median_ticks": pi_ticks,
            "delta_ticks": delta,
            "delta_percent": delta_pct,
        }
        summaries[str(solo_id)]["solo_vs_pi_pwd5"] = shared
        summaries[str(pi_id)]["solo_vs_pi_pwd5"] = shared

    family_summary: dict[str, Any] = {}
    for family in sorted(SUPPORTED_FAMILIES):
        family_cases = [item for item in summaries.values() if item["family"] == family]
        in_range = [item for item in family_cases if item["median_inside_frozen_interval"]]
        deltas = paired_deltas[family]
        family_summary[family] = {
            "case_count": len(family_cases),
            "median_in_frozen_interval_count": len(in_range),
            "median_outside_frozen_interval_count": len(family_cases) - len(in_range),
            "paired_solo_vs_pi_pwd5_delta_percent": _summary(deltas) if deltas else None,
        }

    pi_rows = [row for row in rows if "pi_duration_ticks" in row]
    pi_bytes = int(manifest["pi_stream"]["transfer_bytes"])
    pi_ticks = _summary([row["pi_duration_ticks"] for row in pi_rows])
    pi_summary = {
        "overlap_record_count": len(pi_rows),
        "transfer_bytes_per_record": pi_bytes,
        "duration_boundary": "pi_end_minus_issue",
        "duration_ticks": pi_ticks,
        "derived_rate_median_decimal_MB_per_second": (
            pi_bytes * ticks_per_second / pi_ticks["median"] / 1_000_000
            if pi_rows else None
        ),
    }

    sp_fits: dict[str, Any] = {}
    for condition in ("solo", "pi_pwd5"):
        points = []
        for case in cases:
            if case["family"] != "SP_DMA" or case["settings"]["condition"] != condition:
                continue
            summary = summaries[str(case["id"])]
            points.append({
                "case_id": int(case["id"]),
                "bytes": int(case["settings"]["bytes"]),
                "rdram_mod16": int(case["settings"]["rdram_mod16"]),
                "median_ticks": summary["work_duration_ticks"]["median"],
            })
        sp_fits[condition] = _ols_fit(points, ticks_per_second)

    return {
        "analysis_kind": "tensor64_probe_rom2_physical_analysis_v1",
        "evidence_class": "MEASURED-PHYS",
        "manifest_schema": manifest["manifest_schema"],
        "task_id": manifest.get("task_id"),
        "tick_clock": {
            "domain": meta["count_clock_domain"],
            "nominal_ticks_per_second": ticks_per_second,
            "seconds_calibration": "not established by this capture",
        },
        "statistics_method": {
            "duration": "unsigned uint32 work_end - work_start",
            "percentiles": "inclusive linear interpolation of sorted five-sample series",
            "rate": "work_units * nominal_ticks_per_second / median_ticks / 1e6",
            "rate_units": "decimal MB/s or MMAC/s as named by manifest",
            "frozen_interval_check": "case median ticks against manifest predicted_count_ticks_interval",
        },
        "record_count": len(rows),
        "case_count": len(cases),
        "valid_record_count": sum(row["valid"] for row in rows),
        "overlap_validated_record_count": sum(row["overlap"] for row in rows),
        "families": family_summary,
        "pi_dma_overlap_summary": pi_summary,
        "sp_dma_fixed_overhead_fit": sp_fits,
        "cases": summaries,
    }


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProbeAnalysisError(f"cannot read manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ProbeAnalysisError("manifest root must be a JSON object")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--telemetry", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        analysis = analyze_probe_rom2(
            _load_manifest(args.manifest),
            args.telemetry.read_text(encoding="utf-8"),
        )
    except (OSError, ProbeAnalysisError) as exc:
        print(f"probe_rom2 analysis failed: {exc}", file=sys.stderr)
        return 2
    output = json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
