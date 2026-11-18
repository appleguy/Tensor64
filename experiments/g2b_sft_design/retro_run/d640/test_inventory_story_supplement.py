import pytest

from experiments.g2b_sft_design.retro_run.d640.inventory_story_supplement import (
    ADE_STOP, BIERCE_FIRST, BIERCE_STOP, pg_stories, potter_stories,
)


def test_bierce_limits_and_refuses_excerpt():
    raw = f"""<html><body><h2>TOC</h2><p>ignore</p>
    <h2>{BIERCE_FIRST}</h2><p>“One <em>whole</em> story.”</p><hr>
    <p>Still here.</p><h2>Verse</h2><p>Start</p><pre>verse</pre>
    <h2>{BIERCE_STOP}</h2><p>ignore</p></body></html>""".encode()
    # The edition has a charset declaration. In a fixture use ASCII entities.
    raw = raw.decode().encode("ascii", "xmlcharrefreplace")
    assert list(pg_stories(raw, "374")) == [
        (BIERCE_FIRST, "“One whole story.”\n\nStill here."), ("Verse", None)
    ]
    with pytest.raises(ValueError, match="missing pinned edition boundaries"):
        list(pg_stories(raw.replace(BIERCE_STOP.encode(), b"missing"), "374"))


def test_ade_only_recognized_image_and_adjacent_caption_are_removed():
    raw = f"""<html><body><h2><a id="THE_FABLE_OF_ONE">One</a></h2>
    <p>Before.</p><p class="center"><img src="visual" alt="not text"></p>
    <p class="center">CAPTION</p><p>After.</p>
    <h2><a id="THE_FABLE_OF_TWO">Two</a></h2>
    <p>Before.</p><p class="center">Some centered narrative.</p>
    <h3>{ADE_STOP}</h3><p>ignore</p></body></html>""".encode()
    assert list(pg_stories(raw, "25322")) == [("One", "Before.\n\nAfter."), ("Two", None)]


def test_potter_drops_image_but_not_unknown_text_features():
    def extract(content):
        s = f"""<html xmlns="http://www.w3.org/1999/xhtml"
        xmlns:epub="http://www.idpf.org/2007/ops"><body>
        <article id="a" epub:type="se:short-story"><h2>Heading</h2>
        <p>Start.</p>{content}<p>End.</p></article></body></html>"""
        return list(potter_stories(s))
    assert extract('<figure><img alt="not text"/></figure>') == [("a", "Start.\n\nEnd.")]
    assert extract("<figure><img/><figcaption>Do not drop</figcaption></figure>") == [("a", None)]
    assert extract("<div><p>Embedded prose</p></div>") == [("a", None)]
