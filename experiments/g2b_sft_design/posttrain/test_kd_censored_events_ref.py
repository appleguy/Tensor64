import itertools

import numpy as np
import pytest

from kd_censored_events_ref import lower_bound_kl


def test_tail_can_return_to_listed_event_not_compelled_into_rest():
    fit = lower_bound_kl([.8, .2], [0, 1, 0, 0, 0], [0, 1], [.4, .2])
    assert fit.teacher_witness == pytest.approx([.8, .2])
    assert fit.value == pytest.approx(0)
    assert list(fit.tail_can_enter) == [True, False]
    assert fit.tail == pytest.approx(.4)


def test_certified_complement_reduces_to_bucket_kl():
    fit = lower_bound_kl([.7, .1, .2], [0, 0, 1, 2, 2, 2, 2, 2], [0, 1, 2], [.3, .2, .1])
    assert fit.teacher_witness == pytest.approx([.5, .1, .4])
    assert fit.value == pytest.approx(.5 * np.log(.5 / .7) + .4 * np.log(2))


def test_waterfill_matches_independent_discrete_exhaustive_simplex():
    student = np.array([.15, .35, .25, .25])
    fit = lower_bound_kl(student, [0, 1, 2, 3, 0, 1, 2], [0, 1, 2, 3], [.3, .1, .05, .15])
    best = float('inf')
    for a, b in itertools.product(range(101), repeat=2):
        if a + b <= 100:
            teacher = np.array([.3, .1, .05, .15]) + .004 * np.array([a, b, 100 - a - b, 0])
            best = min(best, sum(teacher * np.log(teacher / student)))
    assert fit.teacher_witness == pytest.approx([.3, .55 * .35/.6, .55 * .25/.6, .15])
    assert fit.value <= best + 1e-12
    assert best - fit.value < 1e-5


def test_complete_many_to_one_and_bad_inputs():
    fit = lower_bound_kl([.5, .5], [1, 0, 1], [0, 1, 2], [.2, .5, .3])
    assert fit.value == pytest.approx(0)
    assert not fit.tail_can_enter.any()
    for mapping, ids, probs in [([0, 1], [0, 1], [.4, .4]), ([0, 1], [0, 0], [.4, .4]),
                                ([0, -1], [0], [.4]), ([0, 1, 1], [0, 1], [.7, .4])]:
        with pytest.raises(ValueError):
            lower_bound_kl([.5, .5], mapping, ids, probs)


def test_rank_caps_can_identify_nonzero_disagreement_not_seen_by_relaxation():
    # Four listed chunks .30/.25/.10/.05 and six omitted IDs; event A has
    # only one omitted ID, whereas every other omitted ID belongs to B.
    p = [.85, .15]
    args = (p, [0, 0, 1, 0, 0, 1, 1, 1, 1, 1], [0, 1, 2, 3], [.30, .25, .10, .05])
    loose = lower_bound_kl(*args)
    sharp = lower_bound_kl(*args, exact_topk_ranks=True)
    assert loose.value == pytest.approx(0)
    assert sharp.event_upper == pytest.approx([.65, .35])
    assert sharp.teacher_witness == pytest.approx([.65, .35])
    assert sharp.value == pytest.approx(.65 * np.log(.65 / .85) + .35 * np.log(.35 / .15))


def test_rank_caps_match_independent_exhaustive_tail_allocations():
    student = np.array([.70, .20, .10])
    args = (student, [0, 1, 2, 0, 1, 1, 2, 2], [0, 1, 2], [.30, .20, .10])
    fit = lower_bound_kl(*args, exact_topk_ranks=True)
    best = float('inf')
    for a, b in itertools.product(range(11), range(21)):
        c = 40 - a - b
        if 0 <= c <= 20:
            q = np.array([.30, .20, .10]) + np.array([a, b, c]) / 100
            best = min(best, sum(q * np.log(q / student)))
    assert fit.teacher_witness == pytest.approx([.40, .40, .20])
    assert fit.value == pytest.approx(best)


def test_rank_caps_reject_an_impossible_true_topk_claim():
    args = ([.5, .5], [0, 1, 0], [0, 1], [.45, .05])
    assert lower_bound_kl(*args).tail == pytest.approx(.5)
    with pytest.raises(ValueError, match='rank caps'):
        lower_bound_kl(*args, exact_topk_ranks=True)


def test_rank_caps_handle_full_head_and_tiny_student_mass():
    full = lower_bound_kl([.5, .5], [0, 1], [0, 1], [.4, .6], exact_topk_ranks=True)
    assert full.teacher_witness == pytest.approx([.4, .6])
    assert full.event_upper == pytest.approx([.4, .6])
    tiny = lower_bound_kl([1, np.nextafter(0., 1.)], [0, 0, 1, 1, 1], [0, 1],
                          [.4, .2], exact_topk_ranks=True)
    assert tiny.teacher_witness == pytest.approx([.6, .4])
    assert np.isfinite(tiny.value)


@pytest.mark.parametrize('delta', [-5e-9, 5e-9])
def test_exact_full_head_does_not_absorb_cache_rounding(delta):
    args = ([.5, .5], [0, 1], [0, 1], [.5 + delta, .5])
    assert lower_bound_kl(*args).tail == 0
    with pytest.raises(ValueError, match='teacher mass exceeds|complete head'):
        lower_bound_kl(*args, exact_topk_ranks=True)
