import math

from experiments.t64_quality.eval_strategy_v1 import item_floors as f


def test_mdd_hand_value():
    # n=1000, disagree 0.2: 2.8016 * sqrt(0.0002) = 0.039622
    assert math.isclose(f.mdd(1000, 0.2), 0.039622, rel_tol=1e-3)


def test_items_needed_inverts_mdd():
    n = f.items_needed(1.0, 0.2)
    assert 100 * f.mdd(n, 0.2) <= 1.0 < 100 * f.mdd(n - 1, 0.2)
