from copy import deepcopy
import json

import pytest

from audit_recipe_a_answers import ARMS, PANELS, audit


def panels():
    fixed = [{"id": str(i), "set": "gate" if i < 20 else "fixed95",
              "question": "Q", "reference": "R", "cap": 10,
              "answer": "A", "stop": "cap", "n_tokens": 10} for i in range(200)]
    data = {(arm, panel): deepcopy(fixed[:n])
            for arm in ARMS for panel, n in PANELS.items()}
    for panel in PANELS:
        data["sft", panel][0].update(stop="eos", n_tokens=3)
    data["sft", "answers_heldout200"][99].update(stop="eos", n_tokens=3)
    return data


def write(root, data):
    for (arm, panel), rows in data.items():
        directory = root / arm / panel
        directory.mkdir(parents=True)
        (directory / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        eos = sum(r["stop"] == "eos" for r in rows)
        (directory / "summary.json").write_text(json.dumps(
            dict(items=len(rows), eos=eos, cap=len(rows) - eos)))


def test_count_only_incremental_rows(tmp_path):
    write(tmp_path, panels())
    result = audit(tmp_path)
    assert result["identically_nested_rows_per_arm"] == 95
    assert result["heldout200"]["sft_eos"] == 2
    assert result["fixed95_gate_labelled"] == dict(items=20, base_eos=0, sft_eos=1)
    assert result["heldout200_minus_fixed95"] == dict(items=105, base_eos=0, sft_eos=1)


@pytest.mark.parametrize("idx, field, value, message", [
    (1, "id", "0", "duplicate ID"),
    (0, "question", "different", "mismatched paired inputs"),
    (0, "answer", "different", "not identically nested"),
    (1, "n_tokens", 9, "invalid stop row"),
])
def test_fail_closed(tmp_path, idx, field, value, message):
    data = panels()
    data["sft", "answers"][idx][field] = value
    write(tmp_path, data)
    with pytest.raises(ValueError, match=message):
        audit(tmp_path)


def test_reject_stale_summary(tmp_path):
    write(tmp_path, panels())
    (tmp_path / "sft" / "answers" / "summary.json").write_text(
        json.dumps(dict(items=95, eos=0, cap=95)))
    with pytest.raises(ValueError, match="inconsistent summary"):
        audit(tmp_path)
