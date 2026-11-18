import pytest

from experiments.g2b_sft_design.retro_run.d640 import replay_retention_choice_development as c


@pytest.mark.parametrize(("ab", "ba", "expected"), [
    (4, -2, "both_correct"), (-9, 5, "both_wrong"),
    (6, 7, "always_A"), (-1, -1, "always_B"),
    (0, 1, "label_tie"), (42, 0, "label_tie"),
])
def test_ordered_outcome(ab, ba, expected):
    assert c.pair_outcome(ab, ba) == expected


def test_only_swaps_choices(monkeypatch):
    monkeypatch.setattr(c, "text_ids", lambda _, text: list(text.encode()))
    row = dict(prompt="source request", allowed=["4", "four"])
    a, b = c.prompts(None, row, "5")
    aa, bb = bytes(a[2:-2]).decode(), bytes(b[2:-2]).decode()
    assert aa.removesuffix("A. 4\nB. 5") == bb.removesuffix("A. 5\nB. 4")
    for foil in ("four", "4\nB.", ""):
        with pytest.raises(ValueError):
            c.prompts(None, row, foil)
