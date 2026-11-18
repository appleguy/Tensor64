import pytest

from experiments.g2b_sft_design.retro_run.d640 import match_story_position_geometry as m


def doc(key, n):
    return dict(id=key, work_id="source/" + key, text=f"{key} {n}")


@pytest.fixture
def tokenizer(monkeypatch):
    def tokenize(_, text):
        n = int(text.split()[-1])
        return [1] + [10] * (n - 1), [10] * (n - 1) + [2]
    monkeypatch.setattr(m, "document", tokenize)


def test_exact_maximal_and_reorder_invariant(tokenizer):
    story = [doc("a", 90), doc("b", 90), doc("c", 100)]
    control = [doc("x", 90), doc("y", 101), doc("z", 100)]
    pairs, result = m.match(story, control, tokenizer)
    assert sorted(n for n, _, _ in pairs) == [90, 100]
    assert result["supervised_before_batch_drop"] == 190
    assert result["positions_before_window_exclusions"] == 192
    assert result["document_starts_inside_a_window"] == 1
    assert m.match(story[::-1], control[::-1], tokenizer) == (pairs, result)


def test_unsupervised_tail_is_not_counted_as_window(tokenizer):
    _, result = m.match([doc("a", 512)], [doc("b", 512)], tokenizer)
    assert result["nominal_windows"] == 1


def test_refuses_overlap_length_and_bad_digest(tokenizer):
    with pytest.raises(ValueError, match="both arms"):
        m.match([doc("a", 90)], [doc("A", 90)], tokenizer)
    with pytest.raises(ValueError, match="outside"):
        m.match([doc("a", 49)], [doc("b", 90)], tokenizer)
    with pytest.raises(ValueError, match="digest"):
        m.match([dict(doc("a", 100), record_id="bad")], [doc("b", 100)], tokenizer)
