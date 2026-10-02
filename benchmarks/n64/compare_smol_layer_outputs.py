#!/usr/bin/env python3
"""Compare N64 and host Smol block outputs for local and propagated error."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read(path: Path, shape: tuple[int, int]) -> np.ndarray:
    values = np.fromfile(path, dtype="<f4")
    if values.size != shape[0] * shape[1]:
        raise ValueError(f"{path}: expected {shape[0] * shape[1]} FP32 values")
    values = values.reshape(shape)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{path}: contains non-finite values")
    return values


def metrics(name: str, lhs: np.ndarray, rhs: np.ndarray) -> dict:
    difference = np.abs(lhs.astype(np.float32) - rhs.astype(np.float32))
    per_position = np.max(difference, axis=1)
    max_coordinate = np.unravel_index(int(np.argmax(difference)), difference.shape)
    over_threshold = np.argwhere(difference > 0.01)
    return {
        "name": name,
        "shape": list(lhs.shape),
        "max_abs": float(np.max(difference)),
        "max_abs_coordinate": [int(index) for index in max_coordinate],
        "rmse": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
        "over_0p01": int(np.count_nonzero(difference > 0.01)),
        "over_0p01_coordinates": over_threshold.astype(int).tolist(),
        "max_abs_at_final_position": float(per_position[-1]),
        "max_abs_by_position": per_position.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n64-layer0", type=Path, required=True)
    parser.add_argument("--host-layer0", type=Path, required=True)
    parser.add_argument("--n64-layer1", type=Path, required=True)
    parser.add_argument("--host-layer1-from-n64", type=Path, required=True)
    parser.add_argument("--host-layer1-from-host", type=Path, required=True)
    parser.add_argument("--n64-layer2", type=Path)
    parser.add_argument("--host-layer2-from-n64", type=Path)
    parser.add_argument("--host-layer2-from-host", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=37)
    parser.add_argument("--hidden", type=int, default=576)
    args = parser.parse_args()
    shape = (args.seq_len, args.hidden)
    n64_0 = read(args.n64_layer0, shape)
    host_0 = read(args.host_layer0, shape)
    n64_1 = read(args.n64_layer1, shape)
    host_1_from_n64 = read(args.host_layer1_from_n64, shape)
    host_1_from_host = read(args.host_layer1_from_host, shape)

    layer2_paths = (args.n64_layer2, args.host_layer2_from_n64, args.host_layer2_from_host)
    if any(path is not None for path in layer2_paths) and not all(path is not None for path in layer2_paths):
        parser.error("provide all three layer-2 paths together")

    comparisons = [
        metrics("layer0_n64_vs_host", n64_0, host_0),
        metrics("layer1_n64_vs_host_from_same_n64_input", n64_1, host_1_from_n64),
        metrics("layer1_host_from_n64_vs_host_from_host_chain", host_1_from_n64, host_1_from_host),
        metrics("layer1_n64_vs_host_two_layer_chain", n64_1, host_1_from_host),
    ]
    if all(path is not None for path in layer2_paths):
        n64_2 = read(args.n64_layer2, shape)
        host_2_from_n64 = read(args.host_layer2_from_n64, shape)
        host_2_from_host = read(args.host_layer2_from_host, shape)
        comparisons.extend([
            metrics("layer2_n64_vs_host_from_same_n64_input", n64_2, host_2_from_n64),
            metrics("layer2_host_from_n64_vs_host_from_host_chain", host_2_from_n64, host_2_from_host),
            metrics("layer2_n64_vs_host_three_layer_chain", n64_2, host_2_from_host),
        ])

    result = {
        "shape": list(shape),
        "comparisons": comparisons,
        "interpretation": {
            "same_input_layer1": "isolates target-side layer-1 arithmetic from inherited layer-0 input differences",
            "host_input_path_difference": "measures the effect of layer-0 N64-versus-host output differences after host layer 1",
            "two_layer_chain": "combines layer-0 input differences and N64 layer-1 arithmetic differences",
            "layer2_same_input": "isolates target-side layer-2 arithmetic from inherited layer-0/layer-1 input differences",
            "three_layer_chain": "combines differences across layers 0 through 2",
            "metric_warning": "pairwise maxima and RMSE values are descriptive and must not be subtracted to infer per-layer error",
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
