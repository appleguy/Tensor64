import json

import pytest

from audit import FILES, audit, read_rows


def prepared(path):
    def generation(i, answer, finish):
        return {"id": i, "prompt": "question-" + i, "answer": answer, "finish": finish,
                "answer_mode": "direct", "n": 1, "ids": [1], "think": {"ids": [2]}}
    rows = [
        [generation("1", "foo", "limit"), generation("2", "bar", "eos")],
        [generation("1", "one", "eos"), generation("2", "two", "eos"),
         generation("3", "extra", "limit")],
        [{"id": "1", "question": "question-1", "reference": "x", "answer_A": "one", "answer_B": "foo"},
         {"id": "2", "question": "question-2", "reference": None, "answer_A": "bar", "answer_B": "two"}],
        [{"id": "1", "A": "ling", "B": "nemotron"}, {"id": "2", "A": "nemotron", "B": "ling"}],
    ]
    for file, data in zip(FILES, rows):
        (path / file).write_text("".join(json.dumps(row) + "\n" for row in data))


def test_audit_pairs_before_computing_stops(tmp_path):
    prepared(tmp_path)
    r = audit(tmp_path)
    assert r["unmatched_input_rows"] == {"nemotron": 0, "ling": 1}
    assert r["all_matched"]["ling_minus_nemotron_eos_rate"] == .5
    assert r["has_reference"]["finish_pairs_nemotron_then_ling"] == {"limit/eos": 1}
    assert r["no_reference"]["arms"]["nemotron"]["reported_eos"] == 1


def test_packet_wrong_answer_rejected(tmp_path):
    prepared(tmp_path)
    p = tmp_path / FILES[2]
    p.write_text(p.read_text().replace('"one"', '"wrong"'))
    with pytest.raises(ValueError, match="does not match source"):
        audit(tmp_path)


def test_duplicate_rejected(tmp_path):
    path = tmp_path / "example.jsonl"
    path.write_text('{"id": "x"}\n{"id": "x"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        read_rows(path)
