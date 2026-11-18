import pytest

from experiments.t64_quality.replay_d640_engram_story_panel import validate_pair


def line(before="aaaa0000", key="bbbb0000", value="cccc0000", after="dddd0000"):
    return f"0 1 2 00000000 {before} {key} {value} {after} 0\n"


def test_same_prefix_and_different_residual_are_accepted():
    validate_pair(line(), line(after="aaaa0000"))


@pytest.mark.parametrize("on,bypass", [
    (line(), line()),
    (line(after="aaaa0000"), line(after="aaaa0000")),
    (line(), line(key="eeee0000", after="aaaa0000")),
    (line(), line(value="eeee0000", after="aaaa0000")),
])
def test_compare_rejects_missing_or_confounded_intervention(on, bypass):
    with pytest.raises(ValueError, match="Engram"):
        validate_pair(on, bypass)
