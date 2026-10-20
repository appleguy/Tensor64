from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.t64_quality.retro_source_pipeline_v1 import (
    PlainHtmlParser,
    _garbage_ratio,
    _hocr_pages,
    _source_pages,
    clean_ocr,
    page_record,
)


class TestRetroSourcePipelineV1(unittest.TestCase):
    def test_dehyphenates_and_drops_boilerplate_and_debris(self):
        cleaned, counts = clean_ocr(
            "well-\nknown period prose has useful information.\n"
            "Copyright © 1996 Nintendo\n"
            "###@@@%%%!!!%%%%###@@@\n"
        )
        self.assertIn("wellknown", cleaned)
        self.assertEqual(counts["dehyphenations"], 1)
        self.assertEqual(counts["boilerplate_lines"], 1)
        self.assertEqual(counts["ocr_garbage_lines"], 1)
        self.assertGreater(_garbage_ratio("###@@@%%%!!!%%%%###@@@"), 0.42)

    def test_hocr_extracts_and_orders_columns(self):
        left = "".join(
            f'<span class="ocr_line" title="bbox 20 {y} 400 {y+20}"><span class="ocrx_word">left {i} prose</span></span>'
            for i, y in enumerate((100, 200, 300), 1)
        )
        right = "".join(
            f'<span class="ocr_line" title="bbox 600 {y} 980 {y+20}"><span class="ocrx_word">right {i} prose</span></span>'
            for i, y in enumerate((110, 210, 310), 1)
        )
        page = f'<div class="ocr_page" title="bbox 0 0 1000 1400">{left}{right}</div>'
        pages, columns = _hocr_pages(page)
        self.assertEqual(columns, 1)
        self.assertEqual(len(pages), 1)
        self.assertLess(pages[0].index("left 3"), pages[0].index("right 1"))

    def test_hocr_keeps_unboxed_lines_without_guessing_column_order(self):
        lines = "".join(
            f'<span class="ocr_line" title="bbox 20 {y} 400 {y+20}">boxed prose {i} words</span>'
            for i, y in enumerate((100, 200, 300, 400, 500, 600), 1)
        )
        page = f'<div class="ocr_page" title="bbox 0 0 1000 1400">{lines}<span class="ocr_line">unboxed caption text</span></div>'
        pages, columns = _hocr_pages(page)
        self.assertEqual(columns, 0)
        self.assertIn("unboxed caption text", pages[0])

    def test_plain_html_drops_navigation_and_code(self):
        parser = PlainHtmlParser()
        parser.feed(
            '<div class="mw-navigation">site navigation</div>'
            '<article><p>A readable guide explains the route through the castle.</p>'
            '<pre>def route(): return data</pre></article>'
        )
        parser.close()
        text = "".join(parser.parts)
        self.assertIn("readable guide", text)
        self.assertNotIn("site navigation", text)
        self.assertNotIn("def route", text)

    def test_ocr_searchtext_is_read_as_flat_text_not_hocr_markup(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "issue_hocr_searchtext.txt"
            path.write_text("This is plain OCR search text with several useful words.", encoding="utf-8")
            pages, columns, page_numbers_known = _source_pages(path)
        self.assertEqual(len(pages), 1)
        self.assertEqual(columns, 0)
        self.assertFalse(page_numbers_known)
        self.assertIn("plain OCR search text", pages[0])

    def test_policy_screen_emits_required_schema_and_rejects_code(self):
        row, stats = page_record(
            "This readable English paragraph explains how the game map changes after the bridge is opened.",
            doc_id="guide:issue-1:p4",
            origin="https://example.invalid/issue-1",
            rights_note="rights unclear",
            issue=1,
            date="1996-06",
            page=4,
        )
        self.assertEqual(stats["state"], "kept")
        assert row is not None
        self.assertEqual(row["source_group"], "retro_magazine")
        self.assertEqual(row["meta"]["issue"], 1)
        self.assertEqual(row["meta"]["date"], "1996-06")
        self.assertEqual(row["meta"]["page"], 4)
        self.assertEqual(row["rights_note"], "rights unclear")

        rejected, reasons = page_record(
            "def walk_level(): return map_data; function(x) = y",
            doc_id="guide:code",
            origin="https://example.invalid/code",
            rights_note="rights unclear",
        )
        self.assertIsNone(rejected)
        self.assertEqual(reasons["state"], "policy_excluded")
        self.assertIn("code_or_markup", reasons["reasons"])


if __name__ == "__main__":
    unittest.main()
