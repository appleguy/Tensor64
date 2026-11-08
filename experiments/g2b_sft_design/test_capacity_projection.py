import pytest
from experiments.g2b_sft_design.capacity_projection import general_capacity, scenario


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
