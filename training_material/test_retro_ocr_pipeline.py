"""Regression tests for private retro OCR/ledger adapter. Synthetic fixtures only."""
import hashlib
import json
import pathlib
import tempfile
import unittest
import zipfile

from retro_ocr_pipeline import (
    stable_source, image_names, pilot_selection, inventory, sha256, safe_name,
    VERSION, COMPLETE,
)


class RetroOCRTests(unittest.TestCase):
    def test_sha256_matches_standard(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "a"
            p.write_bytes(b"test-case")
            self.assertEqual(sha256(p), hashlib.sha256(b"test-case").hexdigest())

    def test_identifiers_reject_traversal(self):
        self.assertFalse(safe_name("../oops"))
        self.assertFalse(safe_name("UpperCase"))
        self.assertTrue(safe_name("nintendo_power"))

    def test_cbz_natural_page_order_and_member_filtering(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "a.cbz"
            with zipfile.ZipFile(p, "w") as z:
                z.writestr("img/page10.jpg", b"one")
                z.writestr("img/page2.jpg", b"two")
                z.writestr("README.txt", b"metadata")
                z.writestr("__MACOSX/page1.jpg", b"junk")
            imgs, members = image_names(p, ".cbz")
            self.assertEqual(members, 4)
            self.assertEqual([x[0] for x in imgs], ["img/page2.jpg", "img/page10.jpg"])

    def test_stable_source_fails_closed_for_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            raw = root / "raw" / "nintendo_power"
            raw.mkdir(parents=True)
            p = raw / "issue_001.pdf"
            p.write_bytes(b"%PDF-012345")
            row = dict(publication="nintendo_power", issue_id="issue_001",
                       destination_relative="nintendo_power/issue_001.pdf",
                       source_filename="np.pdf", actual_bytes=11, expected_bytes=11,
                       sha256="a" * 64)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                stable_source(row, root)
            row["sha256"] = sha256(p)
            self.assertEqual(stable_source(row, root)[-1], row["sha256"])
            row["destination_relative"] = "../issue_001.pdf"
            with self.assertRaisesRegex(ValueError, "destination"):
                stable_source(row, root)

    def test_muse_parser_is_fail_closed(self):
        from retro_muse_glimmer_review import parse_labeled_json, prompt_hash
        self.assertEqual(parse_labeled_json('A {"page_kind":"cover"}', 'AB'),
                         {'A': {'page_kind': 'cover'}})
        self.assertEqual(parse_labeled_json('A garbage\nB {"page_kind":"ad"}', 'A'), {})
        self.assertEqual(len(prompt_hash()), 64)

    def test_pilot_preserves_publication_diversity(self):
        rows = []
        for pub, size in (("nintendo_power", 30), ("gamepro", 40),
                          ("electronic_gaming_monthly", 60)):
            for issue in range(2 if pub == "nintendo_power" else 1):
                rows.append({"publication": pub, "sha256": pub + str(issue), "page_count": 8,
                             "byte_length": size, "cover_date": "1997-01", "errors": []})
        s = pilot_selection(rows, n=4)
        self.assertEqual(len(s), 4)
        self.assertEqual(len({x["publication"] for x in s[:3]}), 3)

    def test_inventory_never_accepts_unverified_scan(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            (root / "raw" / "nintendo_power").mkdir(parents=True)
            path = root / "raw" / "nintendo_power" / "issue_001.pdf"
            path.write_bytes(b"%PDF-original")
            manifest = {"publication": "nintendo_power", "issue_id": "issue_001",
                        "training_rights": "not_cleared", "cover_date": "1988-07"}
            ledger = {**manifest, "source_filename": "np.pdf",
                      "destination_relative": "nintendo_power/issue_001.pdf",
                      "actual_bytes": len(path.read_bytes()), "expected_bytes": len(path.read_bytes()),
                      "sha256": "0" * 64, "status": "downloaded_verified"}
            (root / "source_manifest_safe_names.jsonl").write_text(json.dumps(manifest) + "\n")
            (root / "acquisition_ledger.jsonl").write_text(json.dumps(ledger) + "\n")
            output, issues = inventory(root, "synthetic_1")
            self.assertEqual(issues, [])
            stats = json.loads((output / "audit.json").read_text())
            self.assertEqual(stats["verified_sources"], 0)
            self.assertEqual(len(stats["failures"]), 1)
            self.assertFalse((root / "derived_ocr" / ("0" * 64)).exists())
            self.assertEqual(path.read_bytes(), b"%PDF-original")


if __name__ == "__main__":
    unittest.main()
