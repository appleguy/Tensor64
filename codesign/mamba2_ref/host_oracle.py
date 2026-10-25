#!/usr/bin/env python3
"""Compile and compare the fixed-point C scan with its NumPy float64 oracle."""
import argparse
import json
import pathlib
import subprocess
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
VECTORS = ROOT / "test_vectors.json"


def oracle_row(row):
    state = np.asarray(row["state"], dtype=np.int64).astype(np.float64)
    b = np.asarray(row["B_q15"], dtype=np.int64).astype(np.float64)
    c = np.asarray(row["C_q14"], dtype=np.int64).astype(np.float64)
    # Float64 exactly represents these products and sums. The rounding rule is
    # floor((x + 0.5) / 2^15), the same signed accumulator extraction as RSP.
    acc = state * float(row["r_q15"]) + b * float(row["c_q15"])
    updated = np.floor((acc + 16384.0) / 32768.0)
    updated = np.clip(updated, -32768, 32767).astype(np.int16)
    dot = int(np.sum(updated.astype(np.int64) * c.astype(np.int64), dtype=np.int64))
    return updated, dot


def compile_ref(cc, output):
    subprocess.run([cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(ROOT / "mamba2_scan_ref.c"), str(ROOT / "host_cli.c"),
                    "-o", str(output)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default="cc")
    ap.add_argument("--vectors", type=pathlib.Path, default=VECTORS)
    args = ap.parse_args()
    cases = json.loads(args.vectors.read_text())
    with tempfile.TemporaryDirectory(prefix="mamba2-ref-") as td:
        exe = pathlib.Path(td) / "mamba2_scan_ref"
        compile_ref(args.cc, exe)
        for case in cases["cases"]:
            stdin = []
            expected = []
            for row in case["rows"]:
                expected_state, expected_dot = oracle_row(row)
                stdin.append(f'{row["r_q15"]} {row["c_q15"]}')
                for vals in zip(row["state"], row["B_q15"], row["C_q14"]):
                    stdin.append("%d %d %d" % vals)
                expected.append((expected_state, expected_dot))
            proc = subprocess.run([str(exe), str(len(case["rows"]))],
                                  input="\n".join(stdin) + "\n", text=True,
                                  capture_output=True, check=True)
            lines = iter(proc.stdout.splitlines())
            for ri, (want_state, want_dot) in enumerate(expected):
                got_dot = int(next(lines))
                got_state = np.fromstring(next(lines), sep=" ", dtype=np.int16)
                if got_dot != want_dot or not np.array_equal(got_state, want_state):
                    raise SystemExit(f'{case["name"]} row {ri}: C/NumPy mismatch')
        print(f'PASS: {len(cases["cases"])} cases, '
              f'{sum(len(c["rows"]) for c in cases["cases"])} rows')


if __name__ == "__main__":
    main()
