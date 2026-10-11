"""Synthetic-only regression tests for the private retro OCR scorer."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from retro_ocr_eval import edit_distance, error_rates, validate_gold, score
from retro_ocr_triage import disagreement
from retro_muse_glimmer_review import check_unloaded, parse_labeled_json


class TestEvaluation(unittest.TestCase):
    def test_disagreement_is_not_accuracy(self):
        self.assertEqual(disagreement('A B C', 'C B A'), 0.0)
        self.assertEqual(disagreement('A B', 'Z Y'), 1.0)
        self.assertGreater(disagreement('A A B', 'A B'), 0)

    def test_edit_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(error_rates("up down", "up down")["word_error_rate"], 0)
        self.assertGreater(error_rates("UP DOWN", "up DOWN")["character_error_rate"], 0)
        with self.assertRaises(ValueError):
            error_rates("", "any")

    def test_gold_gate(self):
        key = "publication:issue@aaaaaaaaaaaaaaaa:p0034"
        source = {key: {"source_sha256": "a" * 64}}
        row = {"page_id": key, "source_sha256": "a" * 64,
               "reviewer": "A human", "reviewed_at": "2026-10-11T19:00:00Z",
               "human_reference_text": "A B", "reviewed_page_type": "cheat",
               "right_to_train": False, "personal_data_checked": True}
        with self.assertRaises(ValueError):
            validate_gold(row, source)
        row["status"] = "human_verified"
        self.assertEqual(validate_gold(row, source), source[key])

    def test_empty_gold_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            packet = root / "derived_ocr" / "runs" / "test"
            packet.mkdir(parents=True)
            (packet / "interior_packet.jsonl").write_text(json.dumps(
                {"page_id": "x", "source_sha256": "a"*64}) + "\n")
            gold = root / "gold.jsonl"
            gold.write_text("")
            with self.assertRaises(ValueError):
                score(root, "test", gold, root/"output.json")
            self.assertFalse((root/"output.json").exists())

    def test_muse_guard(self):
        class Result:
            stdout = "python train_t64cs.py --device mps --steps 50000"
        with patch("retro_muse_glimmer_review.subprocess.run", return_value=Result()):
            with self.assertRaises(RuntimeError):
                check_unloaded("mps")

    def test_strict_muse_parser(self):
        self.assertEqual(parse_labeled_json('A {"page_kind":"review"}', "A"),
                         {"A": {"page_kind": "review"}})
        self.assertEqual(parse_labeled_json('A unknown', "A"), {})


if __name__ == "__main__":
    unittest.main()
