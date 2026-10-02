#!/usr/bin/env python3
"""Compare one captured N64 Smol layer with same-input and host-chain runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path, shape: tuple[int, int]) -> np.ndarray:
    values = np.fromfile(path, dtype="<f4")
    if values.size != shape[0] * shape[1]:
        raise ValueError(f"{path}: expected {shape[0] * shape[1]} FP32 values")
    values = values.reshape(shape)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{path}: contains non-finite values")
    return values


def compare(name: str, lhs: np.ndarray, rhs: np.ndarray) -> dict:
    difference = lhs.astype(np.float32) - rhs.astype(np.float32)
    absolute = np.abs(difference)
    position_max = np.max(absolute, axis=1)
    maximum = np.unravel_index(int(np.argmax(absolute)), absolute.shape)
    return {
        "name": name,
        "max_abs": float(np.max(absolute)),
        "max_abs_coordinate": [int(maximum[0]), int(maximum[1])],
        "rmse": float(np.sqrt(np.mean(absolute.astype(np.float64) ** 2))),
        "over_0p01": int(np.count_nonzero(absolute > 0.01)),
        "max_abs_at_target_position": float(position_max[-1]),
        "signed_differences": {
            f"p{position}_c{channel}": float(difference[position, channel])
            for position, channel in ((25, 260), (25, 507))
            if position < len(difference) and channel < difference.shape[1]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer-index", type=int, required=True)
    parser.add_argument("--n64-output", type=Path, required=True)
    parser.add_argument("--host-from-same-input", type=Path, required=True)
    parser.add_argument("--host-from-hostchain", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=37)
    parser.add_argument("--hidden", type=int, default=576)
    args = parser.parse_args()
    shape = (args.seq_len, args.hidden)
    n64 = read(args.n64_output, shape)
    host_same = read(args.host_from_same_input, shape)
    host_chain = read(args.host_from_hostchain, shape)
    result = {
        "layer_index": args.layer_index,
        "shape": list(shape),
        "target_position": args.seq_len - 1,
        "inputs": {
            "n64_output": {"path": str(args.n64_output.resolve()), "sha256": sha256(args.n64_output)},
            "host_from_same_input": {"path": str(args.host_from_same_input.resolve()), "sha256": sha256(args.host_from_same_input)},
            "host_from_hostchain": {"path": str(args.host_from_hostchain.resolve()), "sha256": sha256(args.host_from_hostchain)},
        },
        "comparisons": [
            compare("n64_vs_host_from_identical_input", n64, host_same),
            compare("host_from_n64_input_vs_host_from_hostchain_input", host_same, host_chain),
            compare("n64_vs_host_from_hostchain_input_combined_path", n64, host_chain),
        ],
        "interpretation": "The first comparison isolates N64-versus-host layer arithmetic from upstream input differences. The second measures the output-path difference after this host layer. The third combines both paths; pairwise maxima/RMSE values must not be subtracted to allocate error.",
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
