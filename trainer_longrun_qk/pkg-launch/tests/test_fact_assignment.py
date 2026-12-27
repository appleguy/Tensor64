import pytest

from experiments.fact_assignment import PAIRS, measure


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
