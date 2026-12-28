"""Preserve all scored IDs, including the first LF and the terminal decision."""
import pytest

from experiments.stream_klm import resume_initial_lf


class Lines:
    def tok_encode(self, text):
        return [55] + [201] * text.count("\n")

    def first_line(self, prompts, cap):
        assert prompts == ["one\n", "two\n", "three\n", "four\n"]
        assert cap == 39
        return [
            dict(text="Good.", tokens=[45], stop=917, reason="lf"),
            dict(text="", tokens=[], stop=2, reason="eos"),
            dict(text="x" * cap, tokens=[44] * cap, stop=None, reason="cap"),
            dict(text="", tokens=[], stop=201, reason="lf"),
        ]


def empty(name):
    return dict(prompt=name, prompt_tokens=1, tokens=[], length=1, reason="lf", stop=201, text="")


def test_resume_charge_and_reuse():
    done = dict(empty("done"), length=2, tokens=[44], text="x")
    rows = [empty(name) for name in ("one", "two", "three", "four")]
    rows.insert(2, dict(done))
    assert resume_initial_lf(Lines(), rows, check_only=True) == 4
    assert rows[0] == empty("one")
    assert resume_initial_lf(Lines(), rows) == 4
    assert [r["length"] for r in rows] == [3, 2, 2, 40, 2]
    assert [r["stop"] for r in rows] == [917, 2, 201, None, 201]
    assert rows[0]["text"] == "\nGood." and rows[0]["tokens"] == [201, 45]
    assert rows[1]["tokens"] == [201] and rows[4]["text"] == "\n"
    assert rows[2] == done
    assert rows[3]["tokens"] == [201] + [44] * 39


def test_lf_merged_with_prompt_is_rejected():
    lm = Lines()
    lm.tok_encode = lambda s: [919] if s.endswith("\n") else [60]
    with pytest.raises(ValueError, match="exactly extend"):
        resume_initial_lf(lm, [empty("one")])
