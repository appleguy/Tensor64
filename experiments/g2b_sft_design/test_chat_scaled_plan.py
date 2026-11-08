import pytest
from experiments.g2b_sft_design.chat_scaled_plan import plan


def test_scaled_zero_small_normal_and_four_use_caps():
    assert plan([], {})['status'] == 'skipped'
    assert plan([{'record_id': 'a', 'n_labels': 3}], {})['status'] == 'skipped'
    records = [{'record_id': f'{i:05}', 'n_labels': (i % 7) + 1} for i in range(2200)]
    prior = {'00000': 3, '00001': 4}
    p = plan(records, prior)
    assert p['updates'] == 17 and p['warmup'] == 2
    assert p['selected_windows'] == 17 * 512
    assert p['valid_targets'] == sum(records[int(i)]['n_labels'] for i in p['window_record_ids'])
    assert all(prior.get(i, 0) + n <= 4 for i, n in p['reservation'].items())
    assert p == plan(records, prior)
    assert p['dropped_windows'] < 512


def test_scaled_pairs_balance_and_refuse_split_update():
    paired = [{'record_id': f'{i}-{v}', 'n_labels': 3, 'pair_id': str(i), 'voice': v}
              for i in range(1100) for v in ('neutral', 'ultra')]
    p = plan(paired, {'0-neutral': 1})
    assert p['reservation']['0-neutral'] == p['reservation']['0-ultra']
    assert all(p['reservation'][f'{i}-neutral'] == p['reservation'][f'{i}-ultra'] for i in range(1100))
    with pytest.raises(ValueError, match='incomplete SFT voice pair'):
        plan(paired[:-1], {})
    with pytest.raises(ValueError, match='invalid prior'):
        plan([], {'x': 5})


def test_scaled_records_a_full_batch_prefix_that_splits_voice_pair():
    rows = [
        {'record_id': 'n', 'n_labels': 1, 'pair_id': 'p', 'voice': 'neutral'},
        {'record_id': 'u', 'n_labels': 1, 'pair_id': 'p', 'voice': 'ultra'},
        {'record_id': 's', 'n_labels': 1},
    ]
    result = plan(rows, {'s': 1}, windows_per_update=2, minimum_updates=1)
    assert result['updates'] == 5
    assert result['split_pair'] == {'first': 'n', 'dropped_mate': 'u', 'first_uses': 4, 'mate_uses': 3}
    assert result['reservation']['u'] == 4
