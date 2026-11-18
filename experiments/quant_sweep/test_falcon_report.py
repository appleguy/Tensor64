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


def test_variant_table_outlier_and_missing_price(tmp_path):
    import json
    row = {'spec': {'fmt': 'w4_g64', 'q': 'gptq', 'ol': 8.0, 'kv': 'fp32', 'ssm': 'fp32'},
           'bpb': 1.3, 'kl': 0.4, 'tick': {'bytes': 10, 'token_ms': 2, 'fits': 'resident'}}
    (tmp_path / 'summary.A.json').write_text(json.dumps({'fp32': {'bpb': 1.2}, 'outlier': row}))
    table = '\n'.join(R.variant_table(tmp_path))
    assert 'gptq+ol8.0' in table
    assert 'unpriced | unpriced | unpriced | unknown' in table


def test_grid_marks_partial_formats_on_same_tied_head():
    grid = R.tick_grid()[2:]
    assert len(grid) == 27
    for fmt in T.UNPRICED_DECODE:
        row, = (line for line in grid if line.startswith(f'| {fmt} |'))
        r = T.plan_cost({'default': fmt}, head='w8_lpv_row')
        assert f"| {r['bytes']:,} |" in row
        assert row.count('partial ') == 2
    w8, = (line for line in grid if line.startswith('| w8_g32 |'))
    assert '5,693' in w8 and 'partial ' not in w8
