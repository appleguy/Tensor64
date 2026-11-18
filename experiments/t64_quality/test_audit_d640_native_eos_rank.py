import numpy as np
import pytest

from experiments.t64_quality.audit_d640_native_eos_rank import EOS, VOCAB, metrics, rank, summarize


def frame(eos, other):
    q = np.full(VOCAB, -100, dtype=">i4")
    q[EOS] = eos
    q[8] = other
    return q


def test_t75_can_promote_unseen_eos_over_seen_winner_at_same_state():
    positive = frame(80, 100)
    negative = frame(-100, -80)
    negative[2:] = -500
    negative[8] = -80
    negative[0] = -500
    for q in (positive, negative):
        t75 = metrics([q], [8], [EOS], 2, "t75")
        greedy = metrics([q], [8], [8], 1, "greedy")
        assert t75["ranked_eos_promoted_frames"] == 1
        assert t75["before_cap_actual_eos_winner"]
        assert not t75["before_cap_raw_eos_winner"]
        assert greedy["cap_last_actual_rank"] == 2


def test_ties_and_cap_eos_do_not_count_as_before_cap():
    q = frame(100, 100)
    assert rank(q, EOS) == 1 and rank(q, 8) == 2
    m = metrics([q], [8], [EOS], 1, "t75")
    assert m["raw_eos_winner_frames"] == 1
    assert not m["before_cap_actual_eos_winner"]
    cap = metrics([frame(10, 100)], [8], [8], 1, "t75")
    assert summarize([("eos", m), ("cap", cap)])["cap_only_final_median_raw_eos_rank"] == 2
    with pytest.raises(ValueError, match="native rule"):
        metrics([q], [8], [8], 1, "t75")
    with pytest.raises(ValueError, match="incomplete trajectory"):
        metrics([q], [EOS], [EOS], 1, "t75")
