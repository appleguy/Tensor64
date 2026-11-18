import json

import pytest

from audit_d640_sft_overlap import overlap, pinned, retained_turns


def jsonl(*rows):
    return ("\n".join(json.dumps(row) for row in rows) + "\n").encode()


def train_row(**updates):
    return {"record_id": "row", "source_family": "example",
            "turns": [["user", "short prompt"],
                      ["assistant", {"text": "Café ANSWER",
                                     "think": " reasoning reused whole question suffix text " }]],
            "completion_finished": False} | updates


def test_retained_text_includes_supervised_think_and_answer():
    skipped = train_row(record_id="skip", accepted_for_training=False,
                        turns=[["user", "not in training"]])
    counts, fields = retained_turns(jsonl(train_row(), skipped))
    assert counts == {"rows": 2, "eligible_rows": 1, "incomplete_completions": 1,
                      "blank_user_turns": 0, "nonempty_text_fields": 3, "source_family_labels": {"example": 1}}
    assert [x[0] for x in fields] == ["user", "assistant_text", "assistant_think"]
    r = overlap(["short prompt", "Cafe\u0301 answer", "reused whole question suffix text", "not in training"], fields)
    assert r == {"fields": 4, "exact_equal_fields": 1, "normalized_equal_fields": 2,
                 "checked_containment_fields": 1, "raw_contained_fields": 1, "normalized_contained_fields": 1}


def test_short_fragments_are_not_promoted_to_whole_panel_reuse():
    _, fields = retained_turns(jsonl(train_row()))
    assert not overlap(["whole"], fields)["normalized_contained_fields"]


@pytest.mark.parametrize("rows", [
    [train_row(), train_row()],
    [train_row(turns=[["user", "prompt"], ["user", "answer"]])],
    [train_row(turns=[["user", "prompt"], ["assistant", {"text": "answer", "think": " "} ]])],
    [train_row(accepted_for_training=1)],
    [train_row(completion_finished="false")],
])
def test_malformed_training_inputs_stop(rows):
    with pytest.raises(ValueError):
        retained_turns(jsonl(*rows))


def test_wrong_bytes_do_not_run(tmp_path):
    p = tmp_path / "panel.jsonl"
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="unexpected digest"):
        pinned(p, "0" * 64)
