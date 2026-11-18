import numpy as np
import pytest

from experiments.g2b_sft_design.posttrain.audit_lfm3_k_rest import analyze, fp16_bounds


def case(p):
    labels = np.array([65, 66, 66, 65, 257-1])
    counts = np.bincount(labels, minlength=257)
    top = np.array([[0]])
    lp = np.log([[p]]).astype(np.float16)
    return analyze(top, lp, np.array([65]), labels, counts, counts > 0, 1)


def test_top_native_token_does_not_pin_byte_winner():
    # Same saved p(A1)=.4; possible completions:
    # (.4,.245,.245,.10,.01) => A, (.4,.29,.29,.01,.01) => B.
    r = case(.4)
    assert r['listed_argmax_correct_count'] == 1 and r['robust_argmax_count'] == 0
    assert r['possible_tail_overlap_upper_mean'] == pytest.approx(.4, abs=.001)


def test_dominant_event_is_certified_even_with_unknown_suffix():
    r = case(.7)
    assert r['robust_argmax_count'] == r['robust_argmax_correct_count'] == 1
    assert r['possible_tail_overlap_upper_mean'] == pytest.approx(.3, abs=.001)


def test_fp16_bounds_enclose_values_before_rounding():
    logp = np.array([-.0000117, -0.69323, -3.110737, -10.910737])
    lo, hi = fp16_bounds(logp.astype(np.float16))
    assert np.all(lo <= np.exp(logp)) and np.all(np.exp(logp) <= hi)
