import pytest

from compare_fixed95_stops import compare


def test_paired_cohorts_and_fail_closed():
    left = [dict(id=i, question=f"q{i}", reference="ref", cap=64, stop="cap") for i in range(95)]
    right = [dict(r) for r in left]
    for i in (1, 20, 26):
        right[i]["stop"] = "eos"
    gate = set(range(20))
    result = compare(left, right, gate)
    assert result["gate_labelled"]["stops_reference_to_candidate"] == {"cap->cap": 19, "cap->eos": 1}
    assert result["other"]["candidate_eos"] == 2
    with pytest.raises(ValueError):
        compare(left, right[::-1], gate)
    with pytest.raises(ValueError):
        compare(left, [*right[:-1], right[-2]], gate)
