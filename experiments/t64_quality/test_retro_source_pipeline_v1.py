from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.t64_quality.retro_source_pipeline_v1 import (
    PlainHtmlParser,
    _garbage_ratio,
    _hocr_pages,
    _private_sample_report_path,
    _source_pages,
    _write_ia_report,
    clean_ocr,
    page_record,
    parse_ia_issue_filename,
    segment_ia_passages,
    select_ia_derivatives,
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

    def test_ia_issue_filename_parses_issue_date_and_volume(self):
        parsed = parse_ia_issue_filename("Game Players Issue 69 - Vol. 8 No. 3 (March 1995)_djvu.txt")
        self.assertEqual(parsed["issue"], 69)
        self.assertEqual(parsed["volume"], 8)
        self.assertEqual(parsed["date"], "1995-03")

        seasonal = parse_ia_issue_filename("compute_0001_fal79_djvu.txt")
        self.assertEqual(seasonal["issue"], 1)
        self.assertEqual(seasonal["date"], "1979-Fall")

        byte = parse_ia_issue_filename("1982_09_BYTE_07-09_Computers_and_the_Disabled_djvu.txt")
        self.assertEqual(byte["issue"], 9)
        self.assertEqual(byte["volume"], 7)
        self.assertEqual(byte["date"], "1982-09")

        creative = parse_ia_issue_filename("Creative_Computing_v04_n06_1978_Nov-Dec_djvu.txt")
        self.assertEqual(creative["issue"], 6)
        self.assertEqual(creative["volume"], 4)
        self.assertEqual(creative["date"], "1978-11")

        saturn = parse_ia_issue_filename("Official_Sega_Saturn_Magazine_034_-_august_1998_UK_djvu.txt")
        self.assertEqual(saturn["issue"], 34)
        self.assertEqual(saturn["date"], "1998-08")

    def test_ia_selects_one_available_derivative_with_preferred_order(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "issue-1").mkdir()
            (root / "issue-2").mkdir()
            for name in ("One_djvu.txt", "One_hocr.html", "Two_hocr.html", "Two_hocr_searchtext.txt.gz"):
                folder = "issue-1" if name.startswith("One") else "issue-2"
                (root / folder / name).write_text("available", encoding="utf-8")
            rows = [
                {"identifier": "issue-1", "path": "One_hocr.html", "format": "hOCR"},
                {"identifier": "issue-1", "path": "One_djvu.txt", "format": "DjVuTXT"},
                {"identifier": "issue-2", "path": "Two_hocr_searchtext.txt.gz", "format": "OCR Search Text"},
                {"identifier": "issue-2", "path": "Two_hocr.html", "format": "hOCR"},
            ]
            selected, stats = select_ia_derivatives(rows, root)
        self.assertEqual(len(selected), 2)
        by_id = {x["identifier"]: x for x in selected}
        self.assertEqual(by_id["issue-1"]["row"]["format"], "DjVuTXT")
        self.assertEqual(by_id["issue-2"]["row"]["format"], "hOCR")
        self.assertEqual(stats["missing_files"], [])

    def test_ia_segmentation_respects_bounds_and_reflows_ocr_lines(self):
        pages = ["A useful sentence about retro games.\n" * 180 for _ in range(5)]
        passages, short = segment_ia_passages(pages)
        self.assertGreaterEqual(len(passages), 2)
        self.assertEqual(short, 0)
        self.assertTrue(all(500 <= len(p) <= 20_000 for p in passages))
        self.assertNotIn("\n", passages[0])

    def test_ia_repo_report_lists_sample_ids_without_verbatim_text(self):
        result = {
            "source_root": "/private/ia",
            "fetch_list": "retro_fetch_list_v1.json",
            "token_estimate_method": "chars/4.2",
            "tokenizer_detail": None,
            "missing_files": [],
            "items": [{
                "title": "Test magazine",
                "identifier": "test-magazine",
                "source_group": "retro_magazine",
                "issues": 1,
                "candidate_passages": 1,
                "kept_passages": 1,
                "candidate_chars": 500,
                "kept_chars": 500,
                "estimated_kept_tokens": 100,
                "keep_rate": 1.0,
                "ocr_garbage_ratio_before": 0.01,
                "ocr_garbage_ratio_after": 0.005,
                "ocr_garbage_line_ratio_removed": 0.0,
                "ocr_quality_drop_recommended": False,
                "top_policy_exclusion_reasons": [],
                "issues_detail": [{
                    "identifier": "test-magazine",
                    "source_filename": "Issue 1_djvu.txt",
                    "issue": 1,
                    "date": "2000-01",
                }],
            }],
            "totals": {
                "issues": 1,
                "candidate_passages": 1,
                "kept_passages": 1,
                "candidate_chars": 500,
                "kept_chars": 500,
                "estimated_kept_tokens": 100,
                "keep_rate": 1.0,
            },
        }
        samples = {"retro_magazine": [{
            "id": "normalized_g1_v1:sample-1",
            "title": "Issue 1",
            "text": "VERBATIM_PRIVATE_SENTINEL",
        }]}
        with TemporaryDirectory() as d:
            public = Path(d) / "public.md"
            private = Path(d) / "private.md"
            _write_ia_report(public, result, samples, private_sample_report=private)
            _write_ia_report(private, result, samples, include_sample_text=True)
            self.assertNotIn("VERBATIM_PRIVATE_SENTINEL", public.read_text(encoding="utf-8"))
            self.assertIn("normalized_g1_v1:sample-1", public.read_text(encoding="utf-8"))
            self.assertIn("VERBATIM_PRIVATE_SENTINEL", private.read_text(encoding="utf-8"))

    def test_ia_sample_report_path_rejects_paths_inside_repository(self):
        repo_root = Path(__file__).resolve().parents[2]
        with self.assertRaises(ValueError):
            _private_sample_report_path(repo_root / "docs" / "sample_excerpts.md")
        with TemporaryDirectory() as d:
            self.assertEqual(
                _private_sample_report_path(Path(d) / "sample_excerpts.md"),
                (Path(d) / "sample_excerpts.md").resolve(),
            )


if __name__ == "__main__":
    unittest.main()
