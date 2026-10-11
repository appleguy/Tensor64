"""Synthetic regressions for a live, append-only Sega acquisition ledger."""
import json
from pathlib import Path
import tempfile
import unittest

from retro_ocr_new_sources import stable_lines
from retro_ocr_sega_packet import choose


class TestExternalLedger(unittest.TestCase):
    def test_stable_jsonl_read(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"ledger.jsonl"
            p.write_text('{"a": 1}\n{"b": 2}\n')
            self.assertEqual(stable_lines(p),[{"a":1},{"b":2}])

    def test_reject_partial_append_line(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"ledger.jsonl"
            p.write_text('{"status":"downloaded_verified"}')
            with self.assertRaises(ValueError):
                stable_lines(p)

    def test_reject_symlink_ledger(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"ledger.jsonl"
            p.write_text('{}\n')
            link=Path(folder)/"other.jsonl"
            link.symlink_to(p)
            with self.assertRaises(ValueError):
                stable_lines(link)

    def test_sega_packet_stable_identity(self):
        issues=[
            {"source_id":"saturn:one","publication":"saturn",
             "issue_id":"one","sha256":"a"*64,"cover_date":"1996-01","errors":[],"page_count":100},
            {"source_id":"dreamcast:one","publication":"dreamcast",
             "issue_id":"one","sha256":"b"*64,"cover_date":"2000-01","errors":[],"page_count":50},
        ]
        rows=choose(issues)
        self.assertEqual(len(rows),4)
        self.assertEqual(len({r["page_id"] for r in rows}),4)
        self.assertTrue(all(r["ordinal_1based"]>1 for r in rows))
        self.assertTrue(all(r["page_type_human_verified"] is None for r in rows))


if __name__=="__main__":
    unittest.main()
