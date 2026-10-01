#!/usr/bin/env python3
"""Build and compare native arm64 C replays of the N64 decoder trace."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEFAULT_REFERENCE = RESULTS / (
    "tensor64-model-decoder-host-reference-dense-seed42-3word-"
    "numeric-trace-0-56-2026-10-01.json.gz"
)
DEFAULT_PACK = RESULTS / "tensor64-model-dense-seed0042-int8-pack-v2-2026-10-01.bin"
DEFAULT_ARES = RESULTS / (
    "ares-v148-native-macos-arm64-model-decoder-dense-gqa-"
    "numeric-trace-0-56-seed42-3word-4m-2026-10-01.log.gz"
)
SOURCES = [
    HERE / "model_decoder.c",
    HERE / "model_residency.c",
    HERE / "host" / "runtime.c",
    HERE / "host" / "main.c",
]

VARIANTS = {
    "strict-no-contract": ["-fno-fast-math", "-ffp-contract=off"],
    "strict-contract": ["-fno-fast-math", "-ffp-contract=on"],
    "target-fast-no-contract": [
        "-ffast-math", "-ftrapping-math", "-fno-associative-math",
        "-ffp-contract=off",
    ],
}


def read_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return stream.read()
    return path.read_text(encoding="utf-8", errors="replace")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_from_path(path: Path) -> dict:
    return json.loads(read_text(path))


def log_predictions(path: Path) -> list[dict]:
    pattern = re.compile(
        r"T64HOST,PREDICTION,ordinal=(\d+),position=(\d+),input_id=(\d+),"
        r"predicted_id=(\d+),expected_id=(\d+),"
    )
    return [
        {
            "ordinal": int(match.group(1)),
            "position": int(match.group(2)),
            "input_id": int(match.group(3)),
            "predicted_id": int(match.group(4)),
            "expected_id": int(match.group(5)),
            "matches_expected": match.group(4) == match.group(5),
        }
        for line in read_text(path).splitlines()
        if (match := pattern.search(line))
    ]


def log_marker(path: Path, prefix: str) -> str | None:
    return next(
        (line for line in read_text(path).splitlines() if line.startswith(prefix)),
        None,
    )


def math_markers(path: Path) -> list[dict]:
    pattern = re.compile(
        r"T64MATH,position=(\d+),layer=(\d+),index=(\d+),"
        r"stage=([^,]+),bits=([0-9a-fA-F]{8})"
    )
    rows = []
    for line in read_text(path).splitlines():
        match = pattern.search(line)
        if not match:
            continue
        bits = int(match.group(5), 16)
        value = np.asarray([bits], dtype=np.uint32).view(np.float32)[0]
        rows.append({
            "position": int(match.group(1)),
            "layer": int(match.group(2)),
            "index": int(match.group(3)),
            "stage": match.group(4),
            "bits": f"{bits:08x}",
            "value": float(value),
        })
    return rows


def compare_math_markers(left_path: Path, right_path: Path) -> dict:
    left, right = math_markers(left_path), math_markers(right_path)
    left_map = {(row["position"], row["layer"], row["index"], row["stage"]): row
        for row in left}
    right_map = {(row["position"], row["layer"], row["index"], row["stage"]): row
        for row in right}
    left_keys, right_keys = list(left_map), list(right_map)
    differences = [
        {
            "key": key,
            "left": left_map[key],
            "right": right_map[key],
        }
        for key in left_keys
        if key in right_map and left_map[key]["bits"] != right_map[key]["bits"]
    ]
    return {
        "left_log": str(left_path),
        "right_log": str(right_path),
        "left_marker_count": len(left),
        "right_marker_count": len(right),
        "matched_marker_count": len(left_map.keys() & right_map.keys()),
        "missing_right": sorted(left_map.keys() - right_map.keys()),
        "missing_left": sorted(right_map.keys() - left_map.keys()),
        "marker_order_matches": left_keys == right_keys,
        "bit_mismatched_markers": len(differences),
        "first_mismatch": differences[0] if differences else None,
        "native_markers": left,
        "target_markers": right,
    }


def compare_trace_logs(left_path: Path, right_path: Path) -> dict:
    sys.path.insert(0, str(HERE))
    from compare_model_numeric_trace import read_target  # pylint: disable=import-outside-toplevel

    left = read_target(left_path)
    right = read_target(right_path)
    left_map = dict(left)
    right_map = dict(right)
    left_keys = [key for key, _ in left]
    right_keys = [key for key, _ in right]
    left_set, right_set = set(left_keys), set(right_keys)
    missing_right = sorted(left_set - right_set)
    missing_left = sorted(right_set - left_set)
    rows = []
    stage_events: dict[str, int] = {}
    stage_values: dict[str, int] = {}
    quantized_event_count = 0
    quantized_value_count = 0
    quantized_mismatched_values = 0
    for key in left_keys:
        if key not in right_map:
            continue
        a, b = left_map[key], right_map[key]
        if a.size != b.size:
            raise ValueError(f"trace value count differs for {key}: {a.size} vs {b.size}")
        mismatch = np.flatnonzero(a != b)
        if key[3].startswith("linear_quantized."):
            quantized_event_count += 1
            quantized_value_count += int(a.size)
            quantized_mismatched_values += int(mismatch.size)
        if mismatch.size:
            stage_events[key[3]] = stage_events.get(key[3], 0) + 1
            stage_values[key[3]] = stage_values.get(key[3], 0) + int(mismatch.size)
            index = int(mismatch[0])
            rows.append({
                "key": key,
                "bit_mismatches": int(mismatch.size),
                "first_difference": {
                    "index": index,
                    "left_bits": f"{int(a[index]):08x}",
                    "right_bits": f"{int(b[index]):08x}",
                    "left_value": float(a[index:index + 1].view(np.float32)[0]),
                    "right_value": float(b[index:index + 1].view(np.float32)[0]),
                },
            })
    first_order_difference = next(
        (
            {"index": i, "left": left_key, "right": right_key}
            for i, (left_key, right_key) in enumerate(zip(left_keys, right_keys))
            if left_key != right_key
        ),
        None,
    )
    first_quantized = next(
        (row for row in rows if row["key"][3].startswith("linear_quantized.")), None
    )
    return {
        "left_trace_log": str(left_path),
        "right_trace_log": str(right_path),
        "left_event_count": len(left),
        "right_event_count": len(right),
        "left_value_count": int(sum(values.size for _, values in left)),
        "right_value_count": int(sum(values.size for _, values in right)),
        "matched_event_count": len(left_set & right_set),
        "matched_value_count": int(sum(
            left_map[key].size for key in left_set & right_set
        )),
        "missing_right_events": missing_right[:50],
        "missing_left_events": missing_left[:50],
        "events_with_bit_mismatch": len(rows),
        "total_bit_mismatches": int(sum(row["bit_mismatches"] for row in rows)),
        "stage_mismatch_summary": {
            stage: {
                "events_with_mismatch": stage_events[stage],
                "mismatched_values": stage_values[stage],
            }
            for stage in sorted(stage_events)
        },
        "linear_quantized_event_count": quantized_event_count,
        "linear_quantized_value_count": quantized_value_count,
        "linear_quantized_mismatched_values": quantized_mismatched_values,
        "linear_quantized_codes_match_exactly": quantized_mismatched_values == 0,
        "first_mismatch": rows[0] if rows else None,
        "first_quantized_activation_mismatch": first_quantized,
        "first_event_order_difference": first_order_difference,
        "event_order_matches": left_keys == right_keys,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default=shutil.which("clang") or "clang")
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--ares-log", type=Path, default=DEFAULT_ARES)
    parser.add_argument(
        "--math-log", type=Path,
        help="additional Ares log whose T64MATH markers should be compared",
    )
    parser.add_argument("--trace-end", type=int, default=56)
    parser.add_argument(
        "--substep-only", action="store_true",
        help="emit only the selected scalar FFN math probe, not full T64TRACE vectors",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=RESULTS / "native-c-dense-gqa-ffn-substep-trace-0-56-seed42-2026-10-01",
    )
    parser.add_argument(
        "--skip-ares", action="store_true",
        help="compare each C build to NumPy, but do not compare with an Ares log",
    )
    parser.add_argument(
        "--skip-numpy", action="store_true",
        help="skip the full-trace NumPy comparison for a bounded position slice",
    )
    args = parser.parse_args()

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("This replay must run natively on macOS/arm64.")
    for path in (args.pack, args.reference):
        if not path.is_file():
            raise SystemExit(f"missing input file: {path}")
    if not args.skip_ares and not args.ares_log.is_file():
        raise SystemExit(f"missing Ares target trace: {args.ares_log}")
    if args.math_log and not args.math_log.is_file():
        raise SystemExit(f"missing Ares math-marker log: {args.math_log}")
    if args.substep_only:
        args.skip_numpy = True
        args.skip_ares = True
    if not 0 <= args.trace_end < 128:
        raise SystemExit("trace end must be in [0, 127]")

    reference = json_from_path(args.reference)
    pack_hash = sha256(args.pack)
    if reference["pack"]["pack_sha256"] != pack_hash:
        raise SystemExit(
            "reference and model pack hashes differ: "
            f"{reference['pack']['pack_sha256']} != {pack_hash}"
        )
    if reference.get("prompt_token_ids") != [41, 78, 4362, 1405]:
        raise SystemExit("reference prompt IDs do not match compiled fixture 3")
    generated_ids = [int(value) for value in reference["generated_token_ids"]]
    prediction_count = max(0, args.trace_end + 2 - len(reference["prompt_token_ids"]))
    if prediction_count > len(generated_ids):
        raise SystemExit("reference has too few frozen generated token IDs")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated_file = args.output_dir / "forced-generated-token-ids.txt"
    generated_file.write_text("\n".join(map(str, generated_ids)) + "\n", encoding="ascii")
    cc_path = shutil.which(args.cc) or args.cc
    version = subprocess.run(
        [cc_path, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()
    common = [
        cc_path, "-std=c11", "-O2", "-D_POSIX_C_SOURCE=200112L",
        "-DT64_MODEL_NATIVE_HOST=1", "-DT64_MODEL_RSP=0",
        "-DT64_MODEL_PROMPT_FIXTURE=3",
        f"-DT64_MODEL_NUMERIC_TRACE={0 if args.substep_only else 1}",
        "-DT64_MODEL_FFN_SUBSTEP_TRACE=1",
        "-DT64_MODEL_NUMERIC_TRACE_POSITION_START=0",
        f"-DT64_MODEL_NUMERIC_TRACE_POSITION_END={args.trace_end}",
        "-I", str(HERE / "host" / "include"), "-I", str(HERE),
    ]
    base_command = common + [str(source) for source in SOURCES]
    manifest = {
        "purpose": "native arm64 C fixed-prefix replay; emitted timing values are not used",
        "machine": {"system": platform.system(), "machine": platform.machine()},
        "compiler": cc_path,
        "compiler_version": version,
        "optimization_level": "-O2",
        "pack": {"path": str(args.pack), "sha256": pack_hash},
        "reference": str(args.reference),
        "reference_prompt": reference["prompt"],
        "reference_prompt_token_ids": reference["prompt_token_ids"],
        "reference_generated_token_count": len(generated_ids),
        "substep_only": args.substep_only,
        "forced_prefix_input_semantics": (
            "Prompt IDs occupy positions 0..3; at positions 4 onward input g[position-4]. "
            "Predictions are reported separately and never fed back."
        ),
        "trace_positions": [0, args.trace_end],
        "flags_common": common[1:],
        "variants": {},
    }

    sys.path.insert(0, str(HERE))
    from compare_model_numeric_trace import compare  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory(prefix="tensor64-native-c-trace-") as temporary:
        build_dir = Path(temporary)
        for name, fp_flags in VARIANTS.items():
            binary = build_dir / f"decoder-{name}"
            assembly = build_dir / f"decoder-{name}.s"
            command = base_command + fp_flags + ["-o", str(binary)]
            built = subprocess.run(command, capture_output=True, text=True)
            if built.returncode:
                raise SystemExit(
                    f"build failed for {name}:\n{built.stdout}{built.stderr}\n"
                    f"command: {shlex.join(command)}"
                )
            asm_command = [
                cc_path, *common[1:], *fp_flags, "-S",
                "-o", str(assembly), str(HERE / "model_decoder.c"),
            ]
            asm_result = subprocess.run(asm_command, capture_output=True, text=True)
            if asm_result.returncode:
                raise SystemExit(
                    f"assembly inspection build failed for {name}:\n"
                    f"{asm_result.stdout}{asm_result.stderr}"
                )
            asm_text = assembly.read_text(encoding="utf-8", errors="replace")
            fma_lines = [
                line.strip() for line in asm_text.splitlines()
                if re.search(r"\b(?:fmadd|fmla|fmsub|fnmadd|fnmsub|fnmla|fnmls)\b",
                    line, re.IGNORECASE)
            ]

            log_path = args.output_dir / f"{name}.trace.log.gz"
            process = subprocess.Popen(
                [str(binary), str(args.pack), str(generated_file), str(args.trace_end)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            assert process.stdout is not None
            assert process.stderr is not None
            with gzip.open(log_path, "wb", compresslevel=6) as stream:
                shutil.copyfileobj(process.stdout, stream, length=1024 * 1024)
            stderr = process.stderr.read().decode("utf-8", errors="replace")
            return_code = process.wait()
            if return_code:
                raise SystemExit(
                    f"native replay failed for {name}:\n{stderr}"
                )

            reference_comparison = None
            comparison_path = None
            if not args.skip_numpy:
                reference_comparison = compare(args.reference, log_path)
                comparison_path = args.output_dir / f"{name}.vs-numpy.json"
                comparison_path.write_text(
                    json.dumps(reference_comparison, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8",
                )
            prediction_rows = log_predictions(log_path)
            variant_result = {
                "flags": fp_flags,
                "build_command": shlex.join(command),
                "assembly_command": shlex.join(asm_command),
                "compiler_diagnostics": (built.stderr + asm_result.stderr).strip(),
                "fma_instruction_line_count": len(fma_lines),
                "fma_instruction_examples": fma_lines[:12],
                "trace_log": str(log_path),
                "trace_log_sha256": sha256(log_path),
                "fp_environment": log_marker(log_path, "T64HOST,FP_ENV,"),
                "numpy_comparison": str(comparison_path) if comparison_path else None,
                "numpy_event_order_matches": (
                    reference_comparison["host_event_order_matches_target"]
                    if reference_comparison else None
                ),
                "numpy_matched_events": (
                    reference_comparison["matched_event_count"]
                    if reference_comparison else None
                ),
                "numpy_matched_values": (
                    reference_comparison["matched_value_count"]
                    if reference_comparison else None
                ),
                "numpy_bit_mismatched_events": (
                    reference_comparison["events_with_bit_mismatch"]
                    if reference_comparison else None
                ),
                "numpy_quantized_event_count": (
                    reference_comparison["quantized_event_count"]
                    if reference_comparison else None
                ),
                "numpy_quantized_code_mismatched_events": (
                    reference_comparison["quantized_code_mismatched_events"]
                    if reference_comparison else None
                ),
                "numpy_quantized_code_mismatched_values": (
                    reference_comparison["quantized_code_mismatched_values"]
                    if reference_comparison else None
                ),
                "numpy_first_mismatch": (
                    reference_comparison["first_mismatch"]
                    if reference_comparison else None
                ),
                "predictions": prediction_rows,
                "prediction_count": len(prediction_rows),
                "predictions_matching_reference": sum(
                    row["matches_expected"] for row in prediction_rows
                ),
                "prediction_first_divergence": next(
                    (row for row in prediction_rows if not row["matches_expected"]), None
                ),
            }
            if not args.skip_ares:
                ares_comparison = compare(args.reference, args.ares_log)
                # Log-to-log comparison makes the native-vs-Ares result direct.
                pairwise = compare_trace_logs(log_path, args.ares_log)
                pairwise_path = args.output_dir / f"{name}.vs-ares-direct.json"
                pairwise_path.write_text(
                    json.dumps(pairwise, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8",
                )
                ares_reference_path = args.output_dir / "ares.vs-numpy.json"
                ares_reference_path.write_text(
                    json.dumps(ares_comparison, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8",
                )
                variant_result["ares_direct_comparison"] = str(pairwise_path)
                variant_result["ares_direct_matched_events"] = pairwise[
                    "matched_event_count"
                ]
                variant_result["ares_direct_matched_values"] = pairwise[
                    "matched_value_count"
                ]
                variant_result["ares_direct_bit_mismatched_events"] = pairwise[
                    "events_with_bit_mismatch"
                ]
                variant_result["ares_quantized_codes_match_exactly"] = pairwise[
                    "linear_quantized_codes_match_exactly"
                ]
                variant_result["ares_quantized_code_mismatched_values"] = pairwise[
                    "linear_quantized_mismatched_values"
                ]
                variant_result["ares_direct_first_mismatch"] = pairwise[
                    "first_mismatch"
                ]
                variant_result["ares_event_order_matches"] = pairwise[
                    "event_order_matches"
                ]
                math_comparison = compare_math_markers(log_path, args.ares_log)
                math_path = args.output_dir / f"{name}.vs-ares-math.json"
                math_path.write_text(
                    json.dumps(math_comparison, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8",
                )
                variant_result["ares_math_comparison"] = str(math_path)
                variant_result["ares_math_bit_mismatched_markers"] = math_comparison[
                    "bit_mismatched_markers"
                ]
                variant_result["ares_math_first_mismatch"] = math_comparison[
                    "first_mismatch"
                ]
            if args.math_log:
                math_comparison = compare_math_markers(log_path, args.math_log)
                math_path = args.output_dir / f"{name}.vs-math-log.json"
                math_path.write_text(
                    json.dumps(math_comparison, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8",
                )
                variant_result["math_log_comparison"] = str(math_path)
                variant_result["math_log_bit_mismatched_markers"] = math_comparison[
                    "bit_mismatched_markers"
                ]
                variant_result["math_log_first_mismatch"] = math_comparison[
                    "first_mismatch"
                ]
            manifest["variants"][name] = variant_result

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "manifest": str(manifest_path),
        "pack_sha256": pack_hash,
        "variants": {
            name: {
                "numpy_mismatched_events": data["numpy_bit_mismatched_events"],
                "numpy_quantized_code_mismatched_values": data[
                    "numpy_quantized_code_mismatched_values"
                ],
                "numpy_first_mismatch": data["numpy_first_mismatch"],
                "ares_direct_mismatched_events": data.get(
                    "ares_direct_bit_mismatched_events"
                ),
                "ares_quantized_codes_match_exactly": data.get(
                    "ares_quantized_codes_match_exactly"
                ),
                "ares_math_bit_mismatched_markers": data.get(
                    "ares_math_bit_mismatched_markers"
                ),
                "ares_math_first_mismatch": data.get("ares_math_first_mismatch"),
                "math_log_bit_mismatched_markers": data.get(
                    "math_log_bit_mismatched_markers"
                ),
                "math_log_first_mismatch": data.get("math_log_first_mismatch"),
                "fma_instruction_line_count": data["fma_instruction_line_count"],
                "predictions_matching_reference": sum(
                    row["matches_expected"] for row in data["predictions"]
                ),
                "prediction_count": data["prediction_count"],
            }
            for name, data in manifest["variants"].items()
        },
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
