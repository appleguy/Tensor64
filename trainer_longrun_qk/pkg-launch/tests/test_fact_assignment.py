import pytest

from experiments.fact_assignment import PAIRS, measure, read_statements, statement_likelihoods


class Example:
    max_length = 32

    def __init__(self, logp):
        self.logp = logp
        self.tokenizer = self

    def tok_encode(self, s):
        return list(s.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()

    def _loglikelihood_tokens(self, requests):
        assert [(self.decode(x), self.decode(y)) for _, x, y in requests] == [
            (q, a) for q in ("first?", "last?") for a in (" x", " many")
        ]
        return [(s, False) for s in self.logp]


def trial(lm):
    return measure(lm, ["first?", "last?"], ["x", "many"], [(0, 1)])[0]


def test_span_choice_compares_both_questions_and_rejects_overflow():
    import json
    from experiments.stream_klm import span_choice

    class Paired(Example):
        def _loglikelihood_tokens(self, requests):
            assert len(requests) == 4
            assert [self.decode(q[2]) for q in requests] == [" x", " many"] * 2
            return [(s, False) for s in self.logp]

    rows = [dict(id=i, base=0, assignment=1, order=0, prompt="Facts\nQuestion: " + q,
                 answer=a, foil=b, position=pos)
            for i, (q, a, b, pos) in enumerate([("X?", "x", "many", "far"), ("Y?", "many", "x", "near")])]
    lm = Paired([-1, -4, -2, -7])
    def run():
        return span_choice(lm, "\n".join(map(json.dumps, rows)), "test", measure)
    result = run()
    assert (result["scored"], result["continuations"]) == (2, 4)
    rows[0]["position"], rows[1]["position"] = "earlier", "later"
    front = run()
    assert [r["position"] for r in front["records"]] == ["earlier", "later"]
    assert [r["own"] for r in front["records"]] == [r["own"] for r in result["records"]]
    rows[0]["position"], rows[1]["position"] = "far", "near"
    assert [(r["own"], r["competing"]) for r in result["records"]] == [(-1, -4), (-7, -2)]
    rows[0]["prompt"] += "x" * 120
    with pytest.raises(ValueError, match="128-position"):
        run()


def test_balanced_assignment():
    ids = [i for pair in PAIRS for i in pair]
    assert len(ids) == len(set(ids)) == 86 and set(ids) <= set(range(219)) - {7}
    base = trial(Example([-1, -3, -2, -1]))
    bias = trial(Example([-1, -8, -2, -6]))
    assert base["logp"] == [[-1, -3], [-2, -1]]
    assert base["margin_nats"] == bias["margin_nats"] == 3
    assert base["both_prefer_own"] and not bias["both_prefer_own"]
    assert trial(Example([-1, -2, -1, -2]))["margin_nats"] == 0
    assert trial(Example([-3, -1, -1, -2]))["margin_nats"] == -3


def test_no_incomplete_assignments():
    for scores in ([-1, -2, -3], [-1, -2, -3, float("nan")]):
        with pytest.raises(ValueError, match="likelihood"):
            trial(Example(scores))
    small = Example([])
    small.max_length = 6
    with pytest.raises(ValueError, match="untruncated"):
        trial(small)


def test_reader_balances_order_with_identical_evidence():
    class Reader:
        def first_line(self, prompts, cap):
            assert cap == 40
            assert prompts == ["A.\nX?", "B.\nY?",
                               "A.\nB.\nX?", "A.\nB.\nY?",
                               "B.\nA.\nX?", "B.\nA.\nY?"]
            return [dict(tokens=[i], stop=2 if i else None) for i in range(6)]

    facts = [{"statement": "A."}, {"statement": "B."}]
    rows = read_statements(Reader(), ["X?", "Y?"], facts, [(0, 1)])
    assert [r["id"] for r in rows] == [0, 1] * 3
    assert [r["evidence"] for r in rows] == [(0,), (1,), (0, 1), (0, 1), (1, 0), (1, 0)]
    assert [r["length"] for r in rows] == [1, 2, 2, 2, 2, 2]


def test_statement_scores_keep_reader_questions_and_fixed_answer_columns():
    class Ranker(Example):
        def _loglikelihood_tokens(self, requests):
            assert [(self.decode(x), self.decode(y)) for _, x, y in requests] == [
                (q, a) for q in ("B.\nY?", "A.\nX?", "B.\nA.\nY?", "B.\nA.\nX?",
                                 "A.\nB.\nY?", "A.\nB.\nX?") for a in (" many", " x")
            ]
            return [(s, False) for s in self.logp]

    facts = [dict(statement="A.", answer="x"), {}, dict(statement="B.", answer="many")]
    scores = [-1, -2, -2, -1, -3, -1, -3, -1, -1, -3, -1, -3]
    rows = statement_likelihoods(Ranker(scores), ["X?", "", "Y?"], facts, [(2, 0)])
    assert [r["logp"] for r in rows] == [[-1, -2], [-2, -1], [-3, -1], [-3, -1], [-1, -3], [-1, -3]]
    assert [r["id"] for r in rows] == [2, 0] * 3
    assert [r["evidence"] for r in rows] == [(2,), (0,), (2, 0), (2, 0), (0, 2), (0, 2)]
    assert all(r["pair"] == (2, 0) for r in rows)
