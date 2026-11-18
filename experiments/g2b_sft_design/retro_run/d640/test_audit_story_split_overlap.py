import pytest

from experiments.g2b_sft_design.retro_run.d640.audit_story_split_overlap import audit, words

OPENING = "A brass key fell from the library cart into an empty bucket before lunch"


def doc(identity, text, work="train:id"):
    return dict(id=identity, work_id=work, text=text)


def panel(work="panel:own"):
    return [dict(id="e1", work_id=work, parts={"prompt": OPENING, "answer": "Keep it safe"})]


def test_both_arms_and_case_punctuation_normalization():
    rows = [doc("d1", "During a storm, A BRASS key—fell FROM the library cart. End.")]
    result = audit(rows, rows, panel())
    assert [hit["arm"] for hit in result["hits"]] == ["story", "control"]
    assert all("normalized_8_word_span" in hit["reasons"] for hit in result["hits"])
    assert words("Ａ＿B") == ("a", "b")


def test_near_copy_without_an_eight_word_span():
    short = "I always carry tools around safely when visiting friends who take care of their gardens before coming home to my old house alone"
    tokens = short.split()
    tokens[7], tokens[15] = "seeing", "after"
    close = " ".join(tokens)
    eval_rows = [dict(id="e1", work_id="panel:own", parts={"prompt": short})]
    [hit] = audit([doc("d1", close)], [other()], eval_rows)["hits"]
    assert hit["reasons"] == ["panel_part_4gram_containment_at_least_half"]


def other():
    return doc("d2", "Rain and wind gave way to sunshine beside a quiet seaside inn")


def test_work_id_flags_even_when_text_disjoint():
    [hit] = audit([doc("d1", OPENING.replace(" ", "_"))], [other()], panel("train:id"))["hits"][1:]
    assert hit["reasons"] == ["same_declared_work"]


def test_clean_and_missing_or_duplicate_inputs():
    assert audit([other()], [other()], panel())["clean"]
    with pytest.raises(ValueError, match="nonempty"):
        audit([], [other()], panel())
    with pytest.raises(ValueError, match="duplicate"):
        audit([other(), doc("alt", other()["text"].upper())], [other()], panel())
    with pytest.raises(ValueError, match="work_id"):
        audit([{"id": "x", "text": OPENING}], [other()], panel())


def test_boundary_leak_detected_without_eight_words_in_either_part():
    parts = {"prompt": "The orange kettle was hidden", "reference": "behind the old wooden bench"}
    evaluation = [dict(id="e1", work_id="test:1", parts=parts)]
    leaked = doc("d1", "A child said orange kettle was hidden behind the old wooden object.")
    [hit] = audit([other()], [leaked], evaluation)["hits"]
    assert hit["reasons"] == ["normalized_8_word_prompt_reference_boundary"]


def test_exact_normalized_doc_matches_combined_evaluation():
    parts = {"prompt": "He asked where the boat had gone", "reference": "over to the far bank"}
    evaluation = [dict(id="e1", work_id="test:1", parts=parts)]
    leaked = doc("d1", "HE ASKED WHERE THE BOAT HAD GONE. Over to the far bank!")
    [hit] = audit([leaked], [other()], evaluation)["hits"]
    assert "exact_normalized_eval_text" in hit["reasons"]
