import pytest

from experiments.g2b_sft_design.retro_run.d640.inventory_story_editions import stories


def xml(body):
    return (f'<html xmlns="http://www.w3.org/1999/xhtml" '
            f'xmlns:epub="http://www.idpf.org/2007/ops"><body>{body}</body></html>').encode()


def test_uses_explicit_story_boundary_and_excludes_reference_calls():
    raw = xml('<section><p>preface</p></section>'
              '<article id="one" epub:type="se:short-story"><h2>title</h2>'
              '<p>One <em>child</em><a epub:type="noteref">2</a> left.</p>'
              '<p>Then café.</p></article>'
              '<article id="two"><p>not a tagged story</p></article>')
    assert list(stories(raw)) == [("one", "One child left.\n\nThen café.", False)]


def test_structured_story_is_flagged_not_mistaken_for_a_short_fragment():
    raw = xml('<article id="one" epub:type="se:short-story">'
              '<div><p>Body.</p></div></article>')
    assert list(stories(raw)) == [("one", "", True)]


def test_story_without_id_fails_closed():
    with pytest.raises(ValueError, match="without ID"):
        list(stories(xml('<article epub:type="se:short-story"><p>Body.</p></article>')))
