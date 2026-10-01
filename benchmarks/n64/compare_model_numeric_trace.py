#!/usr/bin/env python3
"""Compare bit-exact host and N64 decoder intermediate traces."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import re

import numpy as np


TRACE_RE = re.compile(
    r"T64TRACE,position=(\d+),token_id=(\d+),layer=(\d+),"
    r"stage=([^,]+),base=(\d+),count=(\d+),total=(\d+),bits=([0-9a-fA-F,]+)"
)


def read_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return stream.read()
    return path.read_text(encoding="utf-8", errors="replace")


def event_key(record: dict) -> tuple[int, int, int, str]:
    return (int(record["position"]), int(record["token_id"]),
            int(record["layer"]), str(record["stage"]))


def read_host(path: Path) -> tuple[dict, list[tuple[tuple, np.ndarray]]]:
    payload = json.loads(read_text(path))
    entries: dict[tuple, np.ndarray] = {}
    for record in payload.get("numeric_traces", []):
        key = event_key(record)
        if key in entries:
            raise ValueError(f"duplicate host trace event {key}")
        bits = np.asarray(record["bits"], dtype=np.uint32)
        if bits.size == 0:
            raise ValueError(f"empty host trace event {key}")
        entries[key] = bits
    return payload, list(entries.items())


def read_target(path: Path) -> list[tuple[tuple, np.ndarray]]:
    text = read_text(path)
    entries: dict[tuple, np.ndarray] = {}
    received: dict[tuple, np.ndarray] = {}
    for line in text.splitlines():
        match = TRACE_RE.search(line)
        if not match:
            continue
        position, token_id, layer, stage, base, count, total = match.groups()[:7]
        key = (int(position), int(token_id), int(layer), stage)
        base_i, count_i, total_i = int(base), int(count), int(total)
        bits = [int(value, 16) for value in match.group(8).split(",")]
        if len(bits) != count_i or base_i + count_i > total_i:
            raise ValueError(f"malformed target trace chunk for {key}")
        if key not in entries:
            entries[key] = np.zeros(total_i, dtype=np.uint32)
            received[key] = np.zeros(total_i, dtype=np.bool_)
        if entries[key].size != total_i or received[key][base_i:base_i + count_i].any():
            raise ValueError(f"overlapping or inconsistent target trace chunk for {key}")
        entries[key][base_i:base_i + count_i] = np.asarray(bits, dtype=np.uint32)
        received[key][base_i:base_i + count_i] = True
    for key, mask in received.items():
        if not mask.all():
            missing = int((~mask).sum())
            raise ValueError(f"target trace event {key} is missing {missing} values")
    return list(entries.items())


def compare(host_path: Path, target_path: Path) -> dict:
    host_payload, host_events = read_host(host_path)
    target_events = read_target(target_path)
    host_map = dict(host_events)
    target_map = dict(target_events)
    host_keys = set(host_map)
    target_keys = set(target_map)
    missing_target = sorted(host_keys - target_keys)
    missing_host = sorted(target_keys - host_keys)
    common_order = [key for key, _ in host_events if key in target_map]

    rows = []
    for key in common_order:
        host_bits = host_map[key]
        target_bits = target_map[key]
        if host_bits.size != target_bits.size:
            raise ValueError(
                f"trace length differs for {key}: host={host_bits.size}, target={target_bits.size}"
            )
        host_values = host_bits.view(np.float32).astype(np.float64)
        target_values = target_bits.view(np.float32).astype(np.float64)
        errors = np.abs(host_values - target_values)
        bit_mismatches = int(np.count_nonzero(host_bits != target_bits))
        differing_indices = np.flatnonzero(host_bits != target_bits)[:5]
        rows.append({
            "key": key,
            "values": int(host_bits.size),
            "bit_mismatches": bit_mismatches,
            "max_abs_error": float(np.max(errors)) if errors.size else 0.0,
            "mean_abs_error": float(np.mean(errors)) if errors.size else 0.0,
            "max_error_index": int(np.argmax(errors)) if errors.size else 0,
            "first_differing_values": [
                {
                    "index": int(index),
                    "host": float(host_values[index]),
                    "target": float(target_values[index]),
                    "abs_error": float(errors[index]),
                }
                for index in differing_indices
            ],
        })

    mismatches = [row for row in rows if row["bit_mismatches"]]
    quantized_mismatches = [
        row for row in mismatches if row["key"][3].startswith("linear_quantized.")
    ]
    quantized_rows = [
        row for row in rows if row["key"][3].startswith("linear_quantized.")
    ]
    per_position = []
    for position in sorted({row["key"][0] for row in rows}):
        position_rows = [row for row in rows if row["key"][0] == position]
        position_mismatches = [row for row in position_rows if row["bit_mismatches"]]
        first = position_mismatches[0] if position_mismatches else None
        per_position.append({
            "position": position,
            "first_mismatch_key": first["key"] if first else None,
            "first_mismatch_error": first["max_abs_error"] if first else 0.0,
            "max_abs_error": max(row["max_abs_error"] for row in position_rows),
        })
    target_keys = [key for key, _ in target_events]
    host_keys = [key for key, _ in host_events]
    first_order_difference = next(
        (
            {"index": index, "host": host_key, "target": target_key}
            for index, (host_key, target_key) in enumerate(zip(host_keys, target_keys))
            if host_key != target_key
        ),
        None,
    )
    first_mismatch = mismatches[0] if mismatches else None
    first_quantized = quantized_mismatches[0] if quantized_mismatches else None
    first_quantized_context = None
    if first_quantized:
        quant_key = first_quantized["key"]
        index = first_quantized["first_differing_values"][0]["index"]
        suffix = quant_key[3].removeprefix("linear_quantized.")
        input_key = (*quant_key[:3], f"linear_input.{suffix}")
        scale_key = (*quant_key[:3], f"linear_scale.{suffix}")
        host_input = host_map[input_key].view(np.float32)
        target_input = target_map[input_key].view(np.float32)
        host_scale = float(host_map[scale_key].view(np.float32)[0])
        target_scale = float(target_map[scale_key].view(np.float32)[0])
        first_quantized_context = {
            "key": quant_key,
            "index": index,
            "host_code": float(host_map[quant_key].view(np.float32)[index]),
            "target_code": float(target_map[quant_key].view(np.float32)[index]),
            "host_input": float(host_input[index]),
            "target_input": float(target_input[index]),
            "host_scale": host_scale,
            "target_scale": target_scale,
            "host_scaled_input": float(np.float32(host_input[index] / np.float32(host_scale))),
            "target_scaled_input": float(np.float32(target_input[index] / np.float32(target_scale))),
        }
    worst = [
        {
            "key": row["key"],
            "values": row["values"],
            "bit_mismatches": row["bit_mismatches"],
            "max_abs_error": row["max_abs_error"],
            "max_error_index": row["max_error_index"],
        }
        for row in sorted(rows, key=lambda row: row["max_abs_error"], reverse=True)[:20]
    ]
    return {
        "host_pack_sha256": host_payload["pack"]["pack_sha256"],
        "host_prompt": host_payload["prompt"],
        "host_prompt_token_ids": host_payload["prompt_token_ids"],
        "trace_positions": sorted({key[0] for key, _ in host_events}),
        "host_event_count": len(host_events),
        "target_event_count": len(target_events),
        "host_value_count": int(sum(values.size for _, values in host_events)),
        "matched_event_count": len(rows),
        "matched_value_count": int(sum(row["values"] for row in rows)),
        "quantized_event_count": len(quantized_rows),
        "quantized_code_mismatched_events": len(quantized_mismatches),
        "quantized_code_mismatched_values": int(sum(
            row["bit_mismatches"] for row in quantized_mismatches
        )),
        "missing_target_events": missing_target[:50],
        "missing_host_events": missing_host[:50],
        "events_with_bit_mismatch": len(mismatches),
        "first_mismatch": first_mismatch,
        "first_quantized_activation_mismatch": (
            first_quantized_context
        ),
        "first_event_order_difference": first_order_difference,
        "per_position": per_position,
        "largest_errors": worst,
        "host_event_order_matches_target": host_keys == target_keys,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--target-log", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.host, args.target_log)
    encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
