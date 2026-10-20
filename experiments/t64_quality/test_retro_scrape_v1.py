from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import retro_scrape_v1 as RS


TASK_TMP = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-data")


class RetroScrapeTests(unittest.TestCase):
    def setUp(self) -> None:
        TASK_TMP.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=TASK_TMP)
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_wikitext_strips_templates_tables_and_navigation_markup(self):
        raw = """{{Infobox game|genre=action}}
== Gameplay ==
Mario [[rescues|rescues]] the princess in the castle.
{| class=\"wikitable\"\n| navigation | row\n|}\n<ref>citation</ref>
'''''Bold prose''''' continues here."""
        text = RS.wikitext_to_text(raw)
        self.assertIn("Gameplay", text)
        self.assertIn("Mario rescues the princess", text)
        self.assertIn("Bold prose continues", text)
        self.assertNotIn("navigation", text)
        self.assertNotIn("Infobox", text)
        self.assertNotIn("citation", text)

    def test_textfiles_filter_drops_exploit_topics_and_contacts(self):
        text, reason = RS.clean_textfiles(
            "An old computer bulletin explains the history of home computing.\n"
            "Contact: retro@example.org\n"
            "The next paragraph describes a buffer overflow exploit and shellcode."
        )
        self.assertEqual(text, "")
        self.assertEqual(reason, "exploit_or_malware_instruction_marker")
        text, reason = RS.clean_textfiles(
            "An old computer bulletin explains the history of home computing.\n"
            "The author can be reached at retro@example.org for additional documentation.\n"
            "The community shares stories about early personal computers and games."
        )
        self.assertIsNone(reason)
        self.assertNotIn("retro@example.org", text)

    def test_source_selectors_limit_gamefaqs_to_n64_guides_and_textfiles_to_prose_sections(self):
        self.assertTrue(RS.gamefaqs_candidate({"path": "archive/Nintendo 64/Super Mario 64/N64/Guide and Walkthrough (N64).txt", "size": 1000}))
        self.assertFalse(RS.gamefaqs_candidate({"path": "archive/Nintendo 64/game/FAQ (Spanish).txt", "size": 1000}))
        self.assertFalse(RS.gamefaqs_candidate({"path": "archive/Nintendo 64/game/forum/messages.txt", "size": 1000}))
        self.assertTrue(RS.textfiles_candidate({"path": "computers/old-machines.txt", "size": 1000}))
        self.assertTrue(RS.textfiles_candidate({"path": "games/console-history.txt", "size": 1000}))
        self.assertFalse(RS.textfiles_candidate({"path": "hacking/passwords/howto.txt", "size": 1000}))

    def test_mediawiki_license_is_revision_sensitive_and_provenance_is_retained(self):
        old = RS.SOURCE_META["strategywiki"]["license"]
        before = "2024-09-30T23:59:59Z"
        license_name = "CC BY-SA 3.0 (revision before 2024-10-01T00:00:00Z)" if before < "2024-10-01T00:00:00Z" else old
        row, stats = RS.policy_row(
            "Mario explores the colorful castle and talks with helpful residents.",
            doc_id="strategywiki:1:2",
            source_group="retro_strategywiki",
            origin_url="https://strategywiki.org/wiki/Super_Mario_64",
            fetched_at="2026-10-20T18:00:00Z",
            revision=2,
            revision_timestamp=before,
            license_name=license_name,
            rights_note="retain attribution and share-alike terms",
            title="Super Mario 64",
            source_name="strategywiki",
        )
        self.assertEqual(stats["state"], "kept")
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["meta"]["origin_url"], "https://strategywiki.org/wiki/Super_Mario_64")
        self.assertEqual(row["meta"]["fetched_at"], "2026-10-20T18:00:00Z")
        self.assertEqual(row["meta"]["source_revision"], "2")
        self.assertEqual(row["meta"]["license"], license_name)

    def test_rate_limiter_enforces_persisted_hourly_cap(self):
        limiter = RS.RateLimiter(self.root, cap=1, delay_min=4, delay_max=12, sleep=lambda _: None)
        with limiter.slot("https://example.org/page"):
            pass
        with self.assertRaisesRegex(RS.StopSource, "hourly request cap"):
            with limiter.slot("https://example.org/next"):
                pass

    def test_write_once_and_page_log_are_resumable(self):
        directory = self.root / "strategywiki"
        args = {
            "doc_id": "strategywiki:10:20",
            "source_group": "retro_strategywiki",
            "origin_url": "https://strategywiki.org/wiki/Super_Mario_64",
            "fetched_at": "2026-10-20T18:00:00Z",
            "revision": 20,
            "revision_timestamp": "2026-10-20T10:00:00Z",
            "license_name": "CC BY-SA 4.0",
            "rights_note": "retain attribution",
            "title": "Super Mario 64",
            "source_name": "strategywiki",
        }
        prose = "Mario explores the colorful castle and talks with helpful residents."
        RS.record_page(directory, raw_name="10-20.txt", raw_text=prose, record_args=args)
        RS.record_page(directory, raw_name="10-20.txt", raw_text=prose, record_args=args)
        pages = (directory / "pages.jsonl").read_text().splitlines()
        self.assertEqual(len(pages), 1)
        row = json.loads((directory / "records" / "strategywiki_10_20.json").read_text())
        self.assertEqual(row["meta"]["source_revision"], "20")
        counts = RS.write_normalized(directory)
        self.assertEqual(counts["pages_examined"], 1)
        self.assertEqual(counts["pages_kept"], 1)
        self.assertEqual(len((directory / "normalized.jsonl").read_text().splitlines()), 1)

    def test_archive_url_encodes_item_filename(self):
        url = RS.ia_file_url("gamefaqs_txt", "faq set (2024).7z")
        self.assertEqual(url, "https://archive.org/download/gamefaqs_txt/faq%20set%20%282024%29.7z")

    def test_retry_after_parses_seconds_and_dates(self):
        self.assertEqual(RS.Fetcher._retry_after({"Retry-After": "17"}), 17.0)
        date = "Wed, 21 Oct 2015 07:28:00 GMT"
        self.assertIsNotNone(RS.Fetcher._retry_after({"Retry-After": date}))

    def test_current_sample_summary_uses_this_pass_not_accumulated_records(self):
        counts = RS.summarize_current_sample({
            "example": {"sampled_files": [
                {"state": "kept", "chars": 420},
                {"state": "policy_excluded", "chars": 210},
            ]}
        })["example"]
        self.assertEqual(counts["pages_examined"], 2)
        self.assertEqual(counts["pages_kept"], 1)
        self.assertEqual(counts["examined_chars"], 630)
        self.assertEqual(counts["kept_chars"], 420)
        self.assertEqual(counts["estimated_tokens_chars_div_4_2"], 100)


if __name__ == "__main__":
    unittest.main()
