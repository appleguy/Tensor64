import pytest

from experiments.g2b_sft_design.retro_run.d640.audit_story_bedtime_supply import extract


def fixture():
    return b"""<html><body><p>Front matter</p><h2>One</h2>
        <p><span class="pagenum"><a name="Page_7">[Pg 7]</a></span></p>
        <p>A whole <i>paragraph.</i></p>
        <p>Second <span class="pagenum">[Pg 8]</span>paragraph.</p><hr>
        <h2>Two</h2><p>First.</p><div class="poem">Verse.</div><p>Last.</p>
        <h2>Catalog</h2><p>Postscript</p></body></html>"""


def test_separate_prose_and_verse_without_chopping():
    assert extract(fixture(), "h2", "One", "h2", "Catalog", "Two", 2) == [
        ("One", "A whole paragraph.\n\nSecond paragraph."), ("Two", None)]


@pytest.mark.parametrize("replace", [(b"Catalog", b"Other"), (b"A whole", b"A whole"),
                                    (b"</h2>\n        <p>", b"</h2> stray prose<p>")])
def test_rejects_book_truncation_or_stray_narrative(replace):
    count = 3 if replace[0] == replace[1] else 2
    with pytest.raises(ValueError):
        extract(fixture().replace(*replace), "h2", "One", "h2", "Catalog", "Two", count)


def test_walker_caption_allowed_only_before_prose():
    caption = b'<center><img src="x.png"><h3>title picture</h3></center>'
    before = b"<html><body><h3>One</h3>"+caption+b"<p>Proof.</p><p>END</p></body></html>"
    after = before.replace(caption+b"<p>Proof.</p>", b"<p>Proof.</p>"+caption)
    assert extract(before, "h3", "One", "p", "END", "One", 1) == [("One", "Proof.")]
    assert extract(after, "h3", "One", "p", "END", "One", 1) == [("One", None)]
