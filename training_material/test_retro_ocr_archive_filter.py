"""Synthetic-only checks: archive colophons must not be mistaken for era content."""
import unittest
from retro_ocr_archive_filter import is_archive_colophon_candidate,make_candidate

class ArchiveFilterTests(unittest.TestCase):
    def setUp(self):
        self.page={
            "page_id":"nintendo_power:issue_008@hash:p0104",
            "source_id":"nintendo_power:issue_008",
            "source_sha256":"a"*64,
            "status":"ok","publication":"nintendo_power",
            "page_ordinal_1based":104,"source_page_count":104,
            "page_stats":{"dhash64":"0c0f03071706450b",
                          "gray_entropy_bits":2.4},
        }

    def test_matched_last_page(self):
        self.assertTrue(is_archive_colophon_candidate(self.page))
        c=make_candidate(self.page)
        self.assertTrue(c["retain_scan_provenance"])
        self.assertFalse(c["human_verified"])
        self.assertEqual(c["period_knowledge_admission"],
                         "blocked_pending_human_review")

    def test_four_reference_families(self):
        for family_hash in ("0c0f03071706450b", "36d2f2834e97b7af",
                            "333db36fbfb3c625", "ec333386332f2829"):
            self.page["page_stats"]["dhash64"] = family_hash
            self.assertTrue(is_archive_colophon_candidate(self.page))

    def test_not_a_middle_page(self):
        self.page["page_ordinal_1based"] = 17
        self.assertFalse(is_archive_colophon_candidate(self.page))

    def test_wrong_publication_or_hash(self):
        self.page["publication"] = "sega_saturn_magazine"
        self.assertFalse(is_archive_colophon_candidate(self.page))
        self.page["publication"] = "nintendo_power"
        self.page["page_stats"]["dhash64"] = "ffffffffffffffff"
        self.assertFalse(is_archive_colophon_candidate(self.page))

    def test_failed_render_is_never_admitted(self):
        self.page["status"] = "failed"
        self.assertIsNone(make_candidate(self.page))
