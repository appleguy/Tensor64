import pytest

from experiments.g2b_sft_design.retro_run.d640 import audit_story_compact_additions as m


def test_extract_preserves_paragraphs_and_excludes_spliced_prose():
    raw = b"""<html><body><h2>Start</h2><h2>First</h2>
    <p class="pfirst">The <em>house</em><span class="pagenum">[22]</span> fell.</p>
    <div><img src="illustration.png"></div><p>At last, they rebuilt it.</p>
    <h2>Last</h2><p>Opening.</p><div class="poem">Verse</div><p>Ending.</p>
    <pre>End of the Project Gutenberg book</pre>
    </body></html>"""
    assert m.extract(raw, "Start", "Last", 2) == [
        ("First", "The house fell.\n\nAt last, they rebuilt it."), ("Last", None)
    ]


@pytest.mark.parametrize("last,count", [("Wrong title", 1), ("Only", 2)])
def test_extract_requires_exact_edition_boundaries(last, count):
    raw = b"<body><h2>Start</h2><h2>Only</h2><p>story</p><pre>End of Project Gutenberg</pre></body>"
    with pytest.raises(ValueError, match="book boundary"):
        m.extract(raw, "Start", last, count)


def test_missing_end_marker_does_not_emit_partial_book():
    with pytest.raises(ValueError, match="book boundary"):
        m.extract(b"<body><h2>Start</h2><h2>One</h2><p>Partial</p></body>", "Start", "One", 1)
