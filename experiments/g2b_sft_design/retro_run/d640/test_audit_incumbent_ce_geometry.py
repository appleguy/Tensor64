import pytest

from experiments.g2b_sft_design.retro_run.d640 import audit_incumbent_ce_geometry as m


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return type("Encoding", (), {"ids": [11] * len(text.split())})()


def test_packed_counts_masks_and_eos():
    result = m.packed_counts(b"\1\0\2\0\0\0\0", seq=3)
    assert result == {"windows": 1, "nonpadding_positions": 3, "labels": 2,
                      "eos_labels": 1, "full_updates_per_epoch": 0}


def test_replay_preserves_user_mask_and_dropped_eos():
    rows = [
        {"turns": [("user", "two words"), ("assistant", "answer")],
         "record_id": "foo", "source_family": "example"},
        {"turns": [("user", "\u200b"), ("assistant", "unfinished answer")],
         "record_id": "bar", "source_family": "example", "completion_finished": False},
    ]
    result = m.replay(rows, Tokenizer())["splits"]
    assert sum(x["labels"] for x in result.values()) == 4
    assert sum(x["eos_labels"] for x in result.values()) == 1
    assert sum(x["records_with_empty_user"] for x in result.values()) == 1
    assert sum(x["records_with_masked_final_eos"] for x in result.values()) == 1
    assert sum(x["nonpadding_positions"] for x in result.values()) > 4


def test_input_pin_fails_before_parse(tmp_path):
    bad = tmp_path / "records.jsonl"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="input SHA mismatch"):
        m.audit(bad, tmp_path / "tokenizer")
