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
