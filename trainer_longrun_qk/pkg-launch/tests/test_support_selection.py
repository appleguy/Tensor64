"""Evaluate coverage and complete switches without training or real answers."""
import pytest

from experiments.support_selection import evaluate, ranked


def sample():
    ref = dict(step=8, run_id="abc", export_sha256="saved", tokenizer_sha256="tok")
    rows, scores = [], []
    for index in range(4):
        same = dict(id=f"example-{index}", prompt_tokens=5)
        rows.append(dict(same, base=0, role=0, subject=0, order=index // 2, assignment=index % 2,
                         answer="yes" if index % 2 == 0 else None, text="yes", stop=0, length=2))
        scores.append(dict(same, panel="units128", support_score=(-1)**index, confidence=index / 4))
    return (dict(ref, records=scores, streams_sha256={"units128": "stream"}),
            dict(ref, records=rows, panel_sha256="stream", cap=5),
            dict(good=[0], attempts=[0, 2], claims=[1, 3]))


def test_answerability_and_answer_correctness_differ():
    probe, replies, grades = sample()
    stats = evaluate(probe, replies, "units128", grades)
    selected = stats["support_score"]["substantive"]["50"]
    assert selected["correct"] == 1 and selected["claims"] == 0
    assert selected["questions"] == 1 and selected["useful_questions"] == 0
    assert stats["confidence"]["substantive"]["50"]["claims"] == 1
    assert stats["ceiling"]["useful_questions"] == 0
    grades["good"].append(2)
    assert evaluate(probe, replies, "units128", grades)["ceiling"]["useful_questions"] == 1


def test_stopped_vs_attempts_and_ties():
    probe, replies, grades = sample()
    for r in probe["records"]:
        r["confidence"] = 0.25
    grades["claims"] = []
    replies["records"][3]["length"] = 5
    replies["records"][1]["text"] = "echo"
    stats = evaluate(probe, replies, "units128", grades)
    assert stats["confidence"]["ties"] == 2
    assert stats["confidence"]["stopped"]["50"]["tied"]
    assert stats["confidence"]["stopped"]["75"]["slots"] == 3
    assert stats["confidence"]["substantive"]["75"]["slots"] == 2
    ids = ["red", "green", "blue", "yellow"]
    def keys(order):
        return [order[i] for i in ranked(range(4), [1]*4, order)]
    assert keys(ids) == keys(ids[::-1])


def test_bad_export_answer_order_or_label():
    for key in ("export_sha256", "step", "run_id", "tokenizer_sha256", "panel_sha256"):
        probe, replies, grades = sample()
        replies[key] = "different"
        with pytest.raises(ValueError):
            evaluate(probe, replies, "units128", grades)
    probe, replies, grades = sample()
    with pytest.raises(ValueError):
        evaluate(probe, replies, "units128", dict(grades, claims=[0]))
    replies["records"][0]["assignment"] = 1
    with pytest.raises(ValueError):
        evaluate(probe, replies, "units128", grades)


# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
