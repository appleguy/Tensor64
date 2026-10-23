import math

import numpy as np
import pytest

import marginalization_fixture as mf

# Toy teacher vocabulary over student pieces a=0, b=1, c=2 (teacher token -> student decomposition).
D = {0: (0,), 1: (0, 1), 2: (0, 1, 2), 3: (1,), 4: (1, 2), 5: (2,)}
P = np.array([0.10, 0.20, 0.30, 0.05, 0.15, 0.20])


def _index():
    return mf.build_prefix_index(D)


def test_boundary_marginal_is_the_sum_over_teacher_tokens_starting_with_each_piece():
    mass, end, tot = mf.marginal_next(P, D, _index(), ())
    assert mass == pytest.approx({0: 0.6, 1: 0.2, 2: 0.2}) and end == 0.0 and tot == pytest.approx(1.0)


def test_inside_a_teacher_token_conditions_on_emitted_pieces_and_reports_end_mass():
    idx = _index()
    mass, end, tot = mf.marginal_next(P, D, idx, (0,))       # tokens a, ab, abc match; "a" itself ends here
    assert mass == pytest.approx({1: 0.5}) and end == pytest.approx(0.10) and tot == pytest.approx(0.60)
    mass, end, tot = mf.marginal_next(P, D, idx, (0, 1))     # ab ends (0.2), abc continues with c (0.3)
    assert mass == pytest.approx({2: 0.3}) and end == pytest.approx(0.20)
    assert mf.marginal_next(P, D, idx, (2, 2)) == ({}, 0.0, 0.0)   # no teacher token starts with c,c


def test_renormalisation_drops_end_mass_as_documented():
    # The formula renormalises over continuing tokens only, so the chain a -> b -> c gives 0.6 * 1.0 * 1.0, not p(abc) = 0.3:
    # END mass (tokens that stop at the emitted prefix) needs another teacher step. This pins that documented behaviour.
    idx = _index()
    pa = mf._normalise(mf.marginal_next(P, D, idx, ())[0])[0]
    pb = mf._normalise(mf.marginal_next(P, D, idx, (0,))[0])[1]
    pc = mf._normalise(mf.marginal_next(P, D, idx, (0, 1))[0])[2]
    assert pa == pytest.approx(0.6) and pb == pytest.approx(1.0) and pc == pytest.approx(1.0)


def test_top_k_truncation_metrics():
    idx = _index()
    keep = np.zeros(len(P), bool)
    keep[[1, 2, 5]] = True                                    # K=3 by probability among {ab, abc, c}
    m = mf.position_metrics(P, D, idx, (), actual=1, keeps={3: keep})   # actual next piece is b (only reachable via dropped tokens)
    assert m["E"] == 0.0 and m["nll_exact"] == pytest.approx(-math.log(0.2))
    assert m["hit3"] == 0.0 and m["nll3"] == float("inf")
    assert m["cap3"] == pytest.approx(0.7)
    assert m["tv3"] == pytest.approx(0.5 * (abs(0.6 - 0.5 / 0.7) + 0.2 + abs(0.2 - 0.2 / 0.7)))
    m2 = mf.position_metrics(P, D, idx, (), actual=0, keeps={3: keep})
    assert m2["hit3"] == 1.0 and m2["nll3"] == pytest.approx(-math.log(0.5 / 0.7))


def test_decompositions_skip_invalid_utf8_and_empty():
    vb = {0: b"a", 1: b"\xff\xfe", 2: b"", 3: b"bc"}
    d = mf.build_decompositions(vb, lambda s: [ord(ch) - 97 for ch in s])
    assert d == {0: (0,), 3: (1, 2)}
