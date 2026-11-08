import pytest
from experiments.g2b_sft_design.chat_scaled_plan import checkpoint_selection


def test_boundaries():
    assert checkpoint_selection(0)=={'kind':'final_main','sft_updates':[]}
    assert checkpoint_selection(1280)['sft_updates']==[320,640,960,1280]
    assert checkpoint_selection(17)['sft_updates']==[5,9,13,17]
    assert checkpoint_selection(1)['sft_updates']==[1]
    with pytest.raises(ValueError): checkpoint_selection(-1)
