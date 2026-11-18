import hashlib
import json

import pytest

from audit_dedicated_eos import classify, read


def fixture():
    question = {"question": "A?", "neutral_reference": "Yes."}
    other = {"question": "B?", "neutral_reference": "No."}
    return (
        {"gate1": {**question, "answer_cap_tokens": 96}},
        {"eos1": {**other, "should_terminate": True, "expected_eos": True}},
        {
            "gate1": {"set": "gate", "question": "A?", "reference": "Yes.",
                      "cap": 96, "n_tokens": 3, "stop": "eos"},
            "eos1": {"set": "fixed95", "question": "B?", "reference": "No.",
                     "cap": 64, "n_tokens": 64, "stop": "cap"},
        },
    )


def test_gate_eos_does_not_count_on_dedicated_panel():
    result = classify(*fixture())
    assert result["gate_labelled_eos"] == 1
    assert result["dedicated_eos_stops"] == {"cap": 1}
    assert result["dedicated_non_eos_ids"] == ["eos1"]


@pytest.mark.parametrize("field,value", [
    ("question", "changed"), ("reference", "changed"), ("cap", 95),
    ("n_tokens", 20), ("set", "gate"),
])
def test_rejects_changed_inputs_or_invalid_stop(field, value):
    gate, eos, rows = fixture()
    rows["eos1"][field] = value
    with pytest.raises(ValueError):
        classify(gate, eos, rows)


def test_rejects_duplicate_even_if_hash_matches(tmp_path):
    row = json.dumps({"id": "same"}) + "\n"
    data = (row * 2).encode()
    path = tmp_path / "data.jsonl"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="duplicate"):
        read(path, hashlib.sha256(data).hexdigest(), 2)


def test_equal_question_cannot_be_in_both_panels():
    gate, eos, rows = fixture()
    eos["eos1"]["question"] = gate["gate1"]["question"]
    with pytest.raises(ValueError, match="disjoint"):
        classify(gate, eos, rows)
