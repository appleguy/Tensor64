#!/usr/bin/env python3
"""Analyze schema-18 PI research telemetry without converting raw CP0 Count ticks."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


ANALYSIS_SCHEMA = "tensor64.pi_research_analysis.v1"


def parse_attrs(line: str) -> tuple[str, dict[str, str]]:
    fields = line.strip().split(",")
    tag = fields[0] if fields else ""
    attrs: dict[str, str] = {}
    for field in fields[1:]:
        if "=" in field:
            key, value = field.split("=", 1)
            attrs[key] = value
    return tag, attrs


def raw_delta(issue: int, end: int) -> int:
    return (end - issue) & 0xFFFFFFFF


def row_ticks(row: dict[str, str]) -> int:
    return raw_delta(int(row["raw_issue_counter"], 0), int(row["raw_end_counter"], 0))


def stats(values: list[int]) -> dict[str, object]:
    if not values:
        raise ValueError("cannot summarize an empty sample set")
    return {
        "n": len(values),
        "median": float(statistics.median(values)),
        "min": min(values),
        "max": max(values),
        "samples": values,
    }


def linear_fit(points: list[tuple[float, float]]) -> dict[str, float]:
    if len(points) < 2:
        raise ValueError("linear fit requires at least two points")
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 0:
        raise ValueError("linear fit x values have no span")
    slope = sum((x - mx) * (y - my) for x, y in points) / denom
    intercept = my - slope * mx
    residuals = [y - (intercept + slope * x) for x, y in points]
    sst = sum((y - my) ** 2 for y in ys)
    ssr = sum(r * r for r in residuals)
    return {
        "intercept_ticks": intercept,
        "ticks_per_byte": slope,
        "r2": 1.0 - ssr / sst if sst > 0 else 1.0,
        "max_abs_residual_ticks": max(abs(r) for r in residuals),
    }


def load_rows(path: Path) -> tuple[int, str, dict[str, list[dict[str, str]]]]:
    revision = None
    scope = None
    rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for line in path.read_text(errors="replace").splitlines():
        tag, attrs = parse_attrs(line)
        if tag == "META" and attrs.get("schema") == "18":
            if "research_revision" in attrs:
                value = int(attrs["research_revision"], 0)
                if revision not in (None, value):
                    raise ValueError("conflicting schema-18 research revisions")
                revision = value
            if "scope" in attrs:
                value = attrs["scope"]
                if scope not in (None, value):
                    raise ValueError("conflicting schema-18 research scopes")
                scope = value
        elif tag.startswith("PI_"):
            rows[tag].append(attrs)
    if revision is None or scope is None:
        raise ValueError("telemetry lacks schema-18 research revision/scope META")
    return revision, scope, rows


def correctness_summary(rows: dict[str, list[dict[str, str]]]) -> dict[str, object]:
    checked = 0
    failures: list[dict[str, object]] = []
    for tag, tag_rows in rows.items():
        for index, row in enumerate(tag_rows):
            if "match" not in row:
                continue
            checked += 1
            if row["match"] != "1":
                failures.append({"tag": tag, "index": index, "row": row})
    return {"checked_rows": checked, "failure_count": len(failures), "failures": failures}


def analyze_revision2(rows: dict[str, list[dict[str, str]]]) -> dict[str, object]:
    scale = rows.get("PI_TRANSACTION_SCALE", [])
    by_size: dict[int, list[int]] = defaultdict(list)
    for row in scale:
        by_size[int(row["bytes"], 0)].append(row_ticks(row))
    size_stats = {str(n): stats(by_size[n]) for n in sorted(by_size)}
    medians = [(float(n), float(size_stats[str(n)]["median"])) for n in sorted(by_size)]
    fit_all = linear_fit(medians) if len(medians) >= 2 else None
    fit_64 = linear_fit([(x, y) for x, y in medians if x >= 64]) if sum(x >= 64 for x, _ in medians) >= 2 else None

    alignment = rows.get("PI_TRANSACTION_ALIGNMENT", [])
    cells: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for row in alignment:
        cells[(
            int(row["bytes"], 0),
            int(row["source_mod_8"], 0),
            int(row["dst_mod_16"], 0),
        )].append(row_ticks(row))
    alignment_by_bytes: dict[str, dict[str, object]] = defaultdict(dict)
    for (byte_count, src, dst), values in sorted(cells.items()):
        alignment_by_bytes[str(byte_count)][f"src{src}_dst{dst}"] = stats(values)
    return {
        "transaction_size": {
            "by_bytes": size_stats,
            "fit_all_sizes": fit_all,
            "fit_64B_and_larger": fit_64,
        },
        "alignment": {"by_bytes": dict(alignment_by_bytes)},
        "rdram_destination_edge_rows": len(rows.get("PI_RDRAM_EDGE", [])),
    }


def analyze_revision3(rows: dict[str, list[dict[str, str]]]) -> dict[str, object]:
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for row in rows.get("PI_SOURCE_ROW", []):
        groups[(row["mode"], int(row["bytes"], 0))].append(row_ticks(row))
    by_size: dict[str, object] = {}
    for n in sorted({n for _mode, n in groups}):
        modes = {mode: stats(values) for (mode, size), values in groups.items() if size == n}
        base = modes.get("within_2k", {}).get("median")
        if base is not None:
            for mode, summary in modes.items():
                summary["delta_vs_within_2k"] = float(summary["median"]) - float(base)
        by_size[str(n)] = modes
    return {"source_row_by_bytes": by_size}


def analyze_revision4(rows: dict[str, list[dict[str, str]]]) -> dict[str, object]:
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for row in rows.get("PI_SOURCE_DECODE64K", []):
        groups[(row["mode"], int(row["bytes"], 0))].append(row_ticks(row))
    by_size: dict[str, object] = {}
    for n in sorted({n for _mode, n in groups}):
        modes = {mode: stats(values) for (mode, size), values in groups.items() if size == n}
        before = modes.get("within_before", {}).get("median")
        after = modes.get("within_after", {}).get("median")
        if before is not None and after is not None:
            control = (float(before) + float(after)) / 2.0
            for mode in ("ends_at_64k", "cross_half"):
                if mode in modes:
                    modes[mode]["delta_vs_mean_before_after"] = float(modes[mode]["median"]) - control
        by_size[str(n)] = modes
    return {"source_decode_64k_by_bytes": by_size}


def analyze_revision5(rows: dict[str, list[dict[str, str]]]) -> dict[str, object]:
    cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    for row in rows.get("PI_TRANSACTION_ALIGNMENT", []):
        cells[(int(row["source_mod_8"], 0), int(row["dst_mod_16"], 0))].append(row_ticks(row))
    cell_stats = {
        f"src{src}_dst{dst}": stats(values)
        for (src, dst), values in sorted(cells.items())
    }
    target = cell_stats.get("src6_dst0")
    peer_medians = [
        float(summary["median"])
        for name, summary in cell_stats.items()
        if name != "src6_dst0"
    ]
    target_comparison = None
    if target is not None and peer_medians:
        peer_median = float(statistics.median(peer_medians))
        target_comparison = {
            "target_cell": "src6_dst0",
            "target_median_ticks": float(target["median"]),
            "peer_cell_median_of_medians_ticks": peer_median,
            "delta_ticks": float(target["median"]) - peer_median,
        }
    return {"alignment_repeat": {"cells": cell_stats, "target_comparison": target_comparison}}


def analyze(path: Path) -> dict[str, object]:
    revision, scope, rows = load_rows(path)
    result: dict[str, object] = {
        "schema": ANALYSIS_SCHEMA,
        "source": str(path),
        "research_revision": revision,
        "scope": scope,
        "timing_domain": "raw_cp0_count",
        "seconds_conversion_applied": False,
        "correctness": correctness_summary(rows),
        "tag_counts": {tag: len(tag_rows) for tag, tag_rows in sorted(rows.items())},
    }
    if revision == 2:
        result["analysis"] = analyze_revision2(rows)
    elif revision == 3:
        result["analysis"] = analyze_revision3(rows)
    elif revision == 4:
        result["analysis"] = analyze_revision4(rows)
    elif revision == 5:
        result["analysis"] = analyze_revision5(rows)
    else:
        raise ValueError(f"unsupported PI research revision {revision}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.telemetry)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
