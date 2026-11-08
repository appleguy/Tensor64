import pytest
from experiments.g2b_sft_design.capacity_projection import general_capacity, scenario, conservative_plan, chat_scaled_candidate


def test_projection_is_bounded_and_explicitly_illustrative():
    windows, labels = general_capacity([257, 257, 256, 5], 256)
    assert (windows, labels) == (3, 767)
    report = scenario(250000, 851765788)
    assert report['phases']['stable']['chat_targets'] == 0
    assert report['phases']['decay']['chat_targets'] == 1000000
    assert report['phases']['sft']['chat_targets'] == 0
    assert report['chat_label_uses'] == 1000000
    assert report['scenario_exceeds_general_four_epoch_cap'] is False
    assert scenario(0, 1)['scenario_exceeds_general_four_epoch_cap'] is True
    assert 'unknown' in report['per_record_exposures']
    with pytest.raises(ValueError):
        scenario(-1, labels)


def test_conservative_trim_and_bounds():
    p = conservative_plan(2969499, 759954488, 5000000)
    assert (p['main_updates'], p['branch_step']) == (21900, 18615)
    assert p['phases']['decay']['updates'] == 3285
    assert p['general_epoch_bounds'][1] <= 4
    assert p['general_window_draw_bounds'][1] <= 4 * 2969499
    assert p['phases']['sft']['valid_chat_targets'] == [0, 20000000]
    assert p['phases']['sft']['chat_record_exposures'] == [0, 4]
    assert p['phases']['sft']['chat_share_bounds_given_valid_targets'] == [0, 1]
    assert conservative_plan(10000000, 2560000000)['main_updates'] == 22900
    with pytest.raises(ValueError, match='four-use'):
        conservative_plan(1, 1)


def test_chat_scaled_candidate_is_not_a_launch_contract():
    c = chat_scaled_candidate(250000, 131072)
    assert c['sft_updates'] == 8 and c['sft_warmup'] == 0
    assert c['status'] == 'arithmetic-only-not-launchable'
    assert chat_scaled_candidate(5000000, 131072)['sft_updates'] == 153
    with pytest.raises(ValueError):
        chat_scaled_candidate(10, 0)


def test_stable_record_bounds_use_actual_store_and_detect_metadata_errors():
    from experiments.g2b_sft_design.capacity_projection import bind_stable_record_bounds
    class Store:
        def get(self, rid):
            return {'source_id': 'source', 'labels': [22, 1, -100], 'n_labels': 2}
    manifest = {'records': [{'record_id': 'a', 'source_id': 'source'}]}
    bound = bind_stable_record_bounds(conservative_plan(4000000, 1024000000), manifest, Store())
    assert bound['stable_records'] == [{'record_id': 'a', 'unique_valid_targets': 2,
                                        'exposures': [0, 4], 'valid_target_uses': [0, 8]}]
    assert bound['phases']['stable']['valid_chat_targets'][1] == 8
    with pytest.raises(ValueError, match='label metadata mismatch'):
        bind_stable_record_bounds(conservative_plan(4000000, 1024000000),
                                  {'records': [{'record_id': 'a', 'source_id': 'wrong'}]}, Store())
