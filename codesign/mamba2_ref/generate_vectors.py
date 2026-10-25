#!/usr/bin/env python3
"""Generate deterministic row vectors for the fixed-point Mamba2 scan probe."""
import json
import pathlib

import numpy as np

OUT = pathlib.Path(__file__).resolve().parent / "test_vectors.json"
N = 64


def row(name, state, b, c, r, mix):
    arrays = [np.asarray(a, dtype=np.int64) for a in (state, b, c)]
    if any(a.shape != (N,) for a in arrays):
        raise ValueError(f"{name}: expected {N} elements per vector")
    return {"name": name, "state": arrays[0].tolist(), "B_q15": arrays[1].tolist(),
            "C_q14": arrays[2].tolist(), "r_q15": int(r), "c_q15": int(mix)}


def main():
    cases = []
    zero = np.zeros(N, dtype=np.int64)
    cases.append({"name": "zero-input", "rows": [row("zero", zero, zero, zero, 0, 0)]})

    # Signed half-way cases pin the +0x4000 then arithmetic-floor rule.
    half_state, half_b, half_c = zero.copy(), zero.copy(), np.ones(N, dtype=np.int64)
    half_b[:8] = [1, -1, 3, -3, 0, 0, 0, 0]
    cases.append({"name": "positive-and-negative-half-ties", "rows": [
        row("ties", half_state, half_b, half_c, 0, 16384)]})

    sat_state, sat_b, sat_c = zero.copy(), zero.copy(), np.ones(N, dtype=np.int64)
    sat_state[:8] = [32767, -32768, 30000, -30000, 32767, -32768, 1, -1]
    sat_b[:8] = [32767, -32768, 30000, -30000, -32768, 32767, -1, 1]
    cases.append({"name": "state-saturation-boundaries", "rows": [
        row("saturated", sat_state, sat_b, sat_c, 32767, 32767)]})

    rng = np.random.default_rng(0x4D414D32)
    random_rows = []
    for i, bound in enumerate((64, 1024, 8192, 32768)):
        state = rng.integers(-bound, bound, size=N, dtype=np.int64)
        b = rng.integers(-bound, bound, size=N, dtype=np.int64)
        c = rng.integers(-16384, 16384, size=N, dtype=np.int64)
        random_rows.append(row(f"seeded-random-{i}", state, b, c,
                               int(rng.integers(-32768, 32768)),
                               int(rng.integers(-32768, 32768))))
    cases.append({"name": "seeded-random-range-sweep", "rows": random_rows})

    OUT.write_text(json.dumps({"format": "t64-mamba2-scan-v1", "state_dim": N,
                               "rounding": "floor((x + 16384) / 32768)",
                               "cases": cases}, indent=2) + "\n")


if __name__ == "__main__":
    main()
