import numpy as np
import pytest

import bakeoff_compare as bc


def _res(bits, nbytes, hashes=None):
    hashes = hashes or [f"h{i:02d}" for i in range(len(bits))]
    return {"per_window": [{"sha16": h, "bytes": b, "tokens": 1, "bits": x, "top32_mean": 0.5}
                           for h, b, x in zip(hashes, nbytes, bits)]}


def test_clear_gap_resolved_and_identical_pair_zero():
    rng = np.random.default_rng(1)
    nbytes = np.full(48, 1000.0)
    base = rng.normal(900, 80, 48)
    a, b = _res(base, nbytes), _res(base + 120, nbytes)       # b is uniformly worse by 0.12 bpb
    rows = {r["teacher"]: r for r in bc.compare({"a": a, "b": b, "a2": _res(base, nbytes)}, ref="a", boots=2000)}
    assert rows["b"]["gap_vs_ref"] == pytest.approx(0.12, abs=1e-9)
    assert rows["b"]["gap_ci95"][0] > 0.11 and rows["b"]["p_beats_ref"] == 0.0     # paired: window noise cancels
    assert rows["a2"]["gap_ci95"] == [0.0, 0.0] and rows["a2"]["gap_vs_ref"] == 0.0


def test_unresolved_gap_has_ci_containing_zero():
    rng = np.random.default_rng(2)
    nbytes = np.full(48, 1000.0)
    a = rng.normal(900, 80, 48)
    b = a + rng.normal(0, 60, 48)                              # same mean, independent per-window wobble
    rows = {r["teacher"]: r for r in bc.compare({"a": _res(a, nbytes), "b": _res(b, nbytes)}, ref="a", boots=4000)}
    lo, hi = rows["b"]["gap_ci95"]
    assert lo < 0 < hi


def test_window_mismatch_refuses():
    nbytes = np.full(3, 10.0)
    with pytest.raises(SystemExit):
        bc.compare({"a": _res([1, 2, 3], nbytes), "b": _res([1, 2, 3], nbytes, ["x", "y", "z"])})
