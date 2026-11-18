#!/usr/bin/env python3
"""Allocation must account for tied head and identify infeasible total budgets."""
import tempfile
from pathlib import Path
import falcon_report as R
import tick_falcon as T


def test_total_budget_and_incomplete_grid():
    assert R.allocate(Path('.'), 4, {}) is None
    sens = {}
    for f, kl in [('w4_g64', 1), ('w3_g32', 2), ('w2o_g16', 3)]:
        sens[f] = {'base': {'kl': 0}, **{f'block{i}': {'kl': kl} for i in range(T.LAYERS)}}
    with tempfile.TemporaryDirectory() as d:
        result = R.allocate(Path(d), 3, sens)
        assert result['within_budget'] is False
        assert result['tick']['bpw'] > 3
        result = R.allocate(Path(d), 5, sens)
        assert result['within_budget'] is True
        assert result['tick']['bpw'] <= 5


if __name__ == '__main__':
    test_total_budget_and_incomplete_grid()
    print('ok test_total_budget_and_incomplete_grid')
