import pytest

from experiments.g2b_sft_design.posttrain.audit_d640_bucket_schedule import Row, audit


def test_matching_preserves_order_and_regrouping_preserves_update_totals():
    rows = [Row(i, n, n-1, y, int(y > 2)) for i, (n, y) in
            enumerate(zip((64, 512, 64, 512), (0, 4, 0, 2), strict=True))]
    out = audit([rows], batch=4, micro=2)
    assert out["denominators"] == dict(labels=6, eos=1, real_positions=1148)
    assert out["regrouping"] == dict(changed_ordered_micros=2, changed_micro_row_sets=2)
    arms = out["arms"]
    assert arms["fixed"] == arms["same_micro_order"]
    assert arms["regrouped_within_update"]["positions"] == 1152
    assert arms["regrouped_within_update"]["zero_label_micros"] == 1


def test_matching_saves_without_regrouping():
    rows = [Row(i, n, n-1, 2, 1) for i, n in enumerate((64, 64, 512, 512))]
    out = audit([rows], batch=4, micro=2)
    assert out["arms"]["same_micro_order"] == out["arms"]["regrouped_within_update"]
    assert not any(out["regrouping"].values())


def test_reject_bad_budget_or_zero_label_update():
    with pytest.raises(ValueError, match="divide"):
        audit([], batch=4, micro=3)
    a = Row(0, 64, 63, 0, 0)
    with pytest.raises(ValueError, match="distinct"):
        audit([[a, a]], batch=2, micro=1)
    with pytest.raises(ValueError, match="no CE targets"):
        audit([[a]], batch=1, micro=1)
