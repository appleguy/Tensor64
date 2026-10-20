from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import retro_scrape_full_v1 as FULL


class RetroScrapeFullTests(unittest.TestCase):
    def setUp(self) -> None:
        task_tmp = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-data")
        task_tmp.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=task_tmp)
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_passages_stay_within_contract_and_cover_text(self):
        source = " ".join(f"guideword{i}" for i in range(3200))
        passages = FULL.split_passages(source)
        self.assertGreaterEqual(len(passages), 2)
        self.assertTrue(all(FULL.MIN_PASSAGE_CHARS <= len(p) <= FULL.MAX_PASSAGE_CHARS for p in passages))
        self.assertEqual(" ".join(passages), source)

    def test_gamefaqs_cleaner_drops_header_personal_data_art_and_tables(self):
        prose = " ".join(["The player can explore the castle and collect stars while Mario follows the path."] * 16)
        raw = (
            "Super Mario 64 Walkthrough\nAuthor: Public Guide Writer\n"
            "Email: guide.writer@example.invalid\nVersion: 1.0\n\n"
            "| Item | Location |\n|-----|-----|\n"
            "The player can explore the castle and collect stars while Mario follows the path.\n"
            + prose
        )
        cleaned, reason, counts = FULL.clean_gamefaqs_full(raw)
        self.assertIsNone(reason)
        self.assertIn("castle", cleaned)
        self.assertNotIn("example.invalid", cleaned)
        self.assertNotIn("Location", cleaned)
        self.assertGreater(counts["header_lines"], 0)
        self.assertGreater(counts["table_lines"], 0)

    def test_textfiles_filter_drops_uuencode_code_exploit_and_nonprose(self):
        encoded, reason, _ = FULL._textfile_code_or_blob("begin 644 sample.bin\nM" + "A" * 60 + "\nend\n", "games/sample.txt")
        self.assertEqual(encoded, "")
        self.assertEqual(reason, "uuencoded_blob")
        exploit, reason, _ = FULL._textfile_code_or_blob("A guide explains password cracking and tools in detail.", "games/guide.txt")
        self.assertEqual(exploit, "")
        self.assertEqual(reason, "cracking_or_exploit_content")
        prose = " ".join(["The archive tells how people used computers and games in the early years."] * 18)
        cleaned, reason, _ = FULL._textfile_code_or_blob(prose, "history/computers.txt")
        self.assertIsNone(reason)
        self.assertGreaterEqual(len(cleaned), FULL.MIN_PASSAGE_CHARS)

    def test_datacrystal_normalizer_removes_tables_code_and_redirects(self):
        prose = " ".join(["This game page describes the world, characters, music, and places in ordinary language."] * 15)
        raw = (
            "== Overview ==\n"
            "{| class=\"wikitable\"\n| Address || Value\n| 0x80001234 || 7F 20 40 00\n|}\n"
            "<pre>0x80001234 7F 20 40 00</pre>\n"
            + prose
        )
        cleaned, reason, _ = FULL.clean_datacrystal_wikitext(raw)
        self.assertIsNone(reason)
        self.assertIn("characters", cleaned)
        self.assertNotIn("0x80001234", cleaned)
        redirected, reason, _ = FULL.clean_datacrystal_wikitext("#REDIRECT [[Game Page]]")
        self.assertEqual(redirected, "")
        self.assertEqual(reason, "redirect")

    def test_hex_dump_detector_is_linear_and_accepts_addresses_and_byte_groups(self):
        self.assertTrue(FULL._is_hex_dump_line("80001234: 7F 20 40 00"))
        self.assertTrue(FULL._is_hex_dump_line("0x80001234 7F204000"))
        self.assertFalse(FULL._is_hex_dump_line("A prose paragraph mentioning 80001234 and 7F"))
        long_dump = "80001234 " + " ".join(["ABCD"] * 20_000)
        self.assertTrue(FULL._is_hex_dump_line(long_dump))

    def test_archive_member_selector_excludes_forum_and_non_guides(self):
        good, reason = FULL._member_candidate("gamefaqs", Path("Guide and Walkthrough.txt"), "Nintendo/SNES/Game/Guide and Walkthrough.txt")
        self.assertTrue(good)
        self.assertIsNone(reason)
        good, reason = FULL._member_candidate("gamefaqs", Path("forum messages.txt"), "Nintendo/SNES/Game/forum messages.txt")
        self.assertFalse(good)
        self.assertEqual(reason, "forum_or_user_content")
        good, reason = FULL._member_candidate("textfiles", Path("story.txt"), "literature/story.txt")
        self.assertTrue(good)
        self.assertIsNone(reason)

    def test_create_record_preserves_existing_text(self):
        target = self.root / "records" / "example.json"
        self.assertEqual(FULL._create_record(target, {"id": "a", "text": "first"}), "written")
        self.assertEqual(FULL._create_record(target, {"id": "a", "text": "changed"}), "conflict_preserved")
        self.assertEqual(json.loads(target.read_text())["text"], "first")

    def test_strategywiki_batches_at_most_fifty_titles(self):
        self.assertEqual(FULL.STRATEGYWIKI_BATCH_SIZE, 50)
        self.assertEqual(FULL.STRATEGYWIKI_ENUM_LIMIT, 500)

    def test_strategywiki_hourly_cap_wait_reads_rate_limiter_ledger(self):
        now = 1_800_000_000.0
        ledger = self.root / ".request_ledger.lock"
        ledger.write_text(json.dumps({"host": "strategywiki.org", "ts": now - 3595}) + "\n")

        class FixedDelay:
            @staticmethod
            def uniform(_low, _high):
                return 4.0

        with patch.object(FULL.time, "time", return_value=now), patch.object(FULL.time, "sleep") as sleep:
            FULL._wait_until_hourly_slot(self.root, "strategywiki.org", 1, FixedDelay(), self.root / "progress.log")

        sleep.assert_called_once_with(9.0)
        self.assertIn("recent_requests=1", (self.root / "progress.log").read_text())

    def test_archive_member_path_preserves_literal_backslash_in_filename(self):
        result = FULL._safe_member_path(self.root, "guide/Author\\ Guide.txt")
        self.assertEqual(result.parent.name, "guide")
        self.assertEqual(result.name, "Author\\ Guide.txt")


if __name__ == "__main__":
    unittest.main()
