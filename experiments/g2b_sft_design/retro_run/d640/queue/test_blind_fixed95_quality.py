import pytest

from blind_fixed95_quality import blind, score


def answer(text, stop, rid="g"):
    return {"id": rid, "question": "Q", "reference": "R", "cap": 32,
            "answer": text, "stop": stop}


def flags(*, ok, complete, repeat=False):
    return {"correct": ok, "complete": complete, "no_runaway_repetition": not repeat}


def test_quality_blinded_and_stops_not_given_to_reviewer():
    questions, keys = blind([answer("old", "eos")], [answer("new", "cap")],
                            {"g": {"must_include": ["R"]}}, b"fixture")
    q, = questions
    k, = keys
    assert set(q) == {"id", "question", "reference", "must_include", "A", "B"}
    assert q[k["continued_side"]] == "new" and q["must_include"] == ["R"]
    a = {side: flags(ok=(text == "new"), complete=(text == "new"), repeat=(text == "old"))
         for side, text in (("A", q["A"]), ("B", q["B"]))}
    r = score(keys, [{"id": q["id"], **a}])["gate_labelled"]
    assert r["parent_premature_eos"] == r["parent_runaway_repetition"] == 1
    assert r["continued_stop_cap"] == r["continued_correct_complete"] == 1
    assert r["correct_complete_improved"] == 1 and r["correct_complete_regressed"] == 0


def test_fail_on_misalignment_and_partial_rating():
    with pytest.raises(ValueError, match="match"):
        blind([answer("a", "cap")], [answer("b", "eos", rid="unknown")], {}, b"fixture")
    _, k = blind([answer("a", "cap")], [answer("b", "eos")], {}, b"fixture")
    with pytest.raises(ValueError, match="exactly"):
        score(k, [])
    with pytest.raises(ValueError, match="Boolean"):
        score(k, [{"id": k[0]["id"], "A": {"correct": 1}, "B": {}}])


def test_non_eos_incomplete_is_not_premature_eos():
    _, k = blind([answer("a", "eot")], [answer("b", "cap")], {}, b"fixture")
    no = flags(ok=False, complete=False)
    r = score(k, [{"id": k[0]["id"], "A": no, "B": no}])["other"]
    assert r["parent_premature_eos"] == r["continued_premature_eos"] == 0
    assert r["parent_stop_eot"] == r["continued_stop_cap"] == 1
