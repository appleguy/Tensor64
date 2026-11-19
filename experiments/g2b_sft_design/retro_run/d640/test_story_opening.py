from types import SimpleNamespace

import pytest

from experiments.g2b_sft_design.retro_run.d640.story_opening import split_opening


class Words:
    encode_special_tokens = True

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=text.split())


def test_first_eligible_sentence_preserves_every_character():
    text = 'One two. Three four five! Six seven eight.'
    opening, rest = split_opening(Words(), text, minimum=3, cap=8)
    assert opening == 'One two. Three four five!'
    assert opening + rest == text


def test_word_boundary_at_cap():
    text = 'one two three four five six seven eight nine ten'
    opening, rest = split_opening(Words(), text, minimum=3, cap=5)
    assert opening == 'one two three four five'
    assert opening + rest == text


def test_no_remainder_fails():
    with pytest.raises(ValueError):
        split_opening(Words(), 'one two', minimum=2, cap=4)
