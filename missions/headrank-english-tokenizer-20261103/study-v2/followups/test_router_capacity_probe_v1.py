#!/usr/bin/env python3
"""Tests for router_capacity_probe_v1 (SCO-635). CPU-only, no GPU, no training.

Pytest-compatible (plain assert test functions) with a standalone __main__
runner so it also works without pytest installed:

    python -B test_router_capacity_probe_v1.py

Acceptance: the whole suite runs on CPU in under 5 minutes.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import router_capacity_probe_v1 as p  # noqa: E402

torch.set_num_threads(4)


def test_capacity_formula_and_zeroed_router_drop():
    """Zeroed routers force every position to expert 0 (top-1 tie -> 0), so
    the model's reported drop must equal (n - C)/n to float32 accuracy.
    End-to-end check of t64cs_hybrid.py:573 (capacity) and :313 (counting)."""
    for n, f in ((192, 2.0), (64, 1.0), (64, 1.25), (512, 2.0)):
        C = max(1, math.ceil(f * n * p.K / p.E))
        assert p.capacity(n, f) == C
        for mode in ("full", "padded"):
            z = p.zeroed_router_cell(n, f, mode)
            assert z["parity"], (n, f, mode, z)


def test_uniform_analytic_matches_exact_sum():
    for n, f in ((12, 1.5), (40, 1.0)):
        C = p.capacity(n, f)
        exact = 0.0
        for j in range(C + 1, n + 1):
            exact += (j - C) * math.comb(n, j) * (0.1 ** j) * (0.9 ** (n - j))
        exact = p.E * exact / n
        got = p.uniform_expected_drop(n, f)
        assert abs(got - exact) <= max(1e-12, 1e-9 * exact), (n, f, got, exact)


def test_pads_are_routed_and_counted():
    """Zeroed router: drop is (n-C)/n regardless of how many positions are
    pads -> padded positions are routed, consume capacity and enter the drop
    numerator/denominator. Recomputing capacity on valid tokens only
    (masking) changes the metric, so padding materially affects it."""
    n, f = 192, 1.0
    zf = p.zeroed_router_cell(n, f, "full")
    zp = p.zeroed_router_cell(n, f, "padded")
    assert zf["model_drop"] == zp["model_drop"]
    assert abs(zf["model_drop"] - (n - p.capacity(n, f)) / n) < 1e-6
    m = 64  # 1/3 of 192
    masked = (m - p.capacity(m, f)) / m
    assert abs(masked - zf["model_drop"]) > 1e-3, "masking should change the metric"


def test_telemetry_reconciles_with_model():
    model = p.build_model(0)
    cell = p.run_cell(model, 192, 2.0, "full", 0)
    assert cell["reconcile_abs_diff"] < 1e-6
    assert 0.0 <= cell["model_reported_drop"] <= 1.0
    cell = p.run_cell(model, 192, 2.0, "padded", 0)
    assert cell["reconcile_abs_diff"] < 1e-6
    assert 0.0 <= cell["pad_share_of_dropped_mean"] <= 1.0


def test_readiness_shape_uniform_is_tiny_and_observed_not_explained():
    assert p.capacity(192, 2.0) == 39
    u = p.uniform_expected_drop(192, 2.0)
    assert 0.0 < u < 1e-4
    for o in p.OBSERVED_R128 + p.OBSERVED_R192:
        assert abs(o - u) > 0.05, "observed readiness drop is far outside the uniform band"
    # concentrated single-expert share that reproduces the observed range
    for o in p.OBSERVED_R128:
        q = p.q_for_observed(192, 2.0, o)
        assert q is not None and 0.60 <= q <= 0.85, (o, q)


def test_pad_scenario_analytic_sane():
    v = p.pads_to_one_expert_drop(192, 2.0, 64)
    assert 0.40 < v < 0.60


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    t0 = time.monotonic()
    for t in tests:
        ts = time.monotonic()
        try:
            t()
            print("PASS", t.__name__, "%.2fs" % (time.monotonic() - ts), flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("FAIL", t.__name__, repr(exc), flush=True)
    total = time.monotonic() - t0
    print("TOTAL %.2fs (%d tests, %d failed)" % (total, len(tests), failed), flush=True)
    assert total < 300, "suite exceeded the 5-minute acceptance budget"
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
