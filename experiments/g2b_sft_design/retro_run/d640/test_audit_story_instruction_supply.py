from collections import Counter

from experiments.g2b_sft_design.retro_run.d640 import audit_story_instruction_supply as m


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return type("Encoding", (), {"ids": [11] * len(text.split())})()


def test_shape_separates_prompt_and_answer():
    tok = Tokenizer()
    assert m.shape(tok, "two words", "one answer here") == (5, 3)


def test_matching_does_not_reuse_controls_or_create_rest_of_story():
    tok = Tokenizer()
    opening = "one two three four five six seven eight"
    answer = " ".join(["story"] * 26)
    dims = m.shape(tok, m.INSTRUCTION + opening, answer)
    rows = [("first", opening + "\n\n" + answer), ("second", opening + "\n\n" + answer + "."),
            ("duplicates", opening + "\n\n" + answer), ("no opening", f"{opening} {answer}")]
    out = m.size_openings(tok, rows, {dims: Counter({"control": 1})})
    assert out["story_matching_upper_bound_by_edition"] == {"first": 1}
    assert out["excluded"] == {"exact_duplicate_body": 1, "no_paragraph_boundary": 1}
    g = out["packed_geometry_at_cardinality_upper_bound"]
    assert (g["labels"], g["eos_labels"], g["nonpadding_positions"]) == (27, 1, sum(dims) + 2)


def test_control_excludes_unfinished_empty_and_validation():
    tok = Tokenizer()
    val = next(str(i) for i in range(1000) if int(m.sha(str(i).encode()), 16) % 1000 < 50)
    train = next(str(i) for i in range(1000) if int(m.sha(str(i).encode()), 16) % 1000 >= 50)
    row = dict(record_id=train, source_family="source", turns=[("user", "question"), ("assistant", "a " * 28)])
    pool, counts = m.add_control(tok, [row, dict(row, pair_id=val), dict(row, completion_finished=False),
                                       dict(row, turns=[("user", " "), ("assistant", "a " * 28)])])
    assert counts == {"source": 1}
    assert pool == {(4, 28): Counter({"source": 1})}
