#!/usr/bin/env python3
"""Tests for fail-closed corpus admission, inventory, and frozen evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import corpus_manifest as m
import inventory_local_sources as inv
import check_retro_eval as ev

HERE = Path(__file__).resolve().parent


def sample(source_id="example_01", family="book_one") -> dict:
    return {
        "schema_version": "t64-source-v1", "source_id": source_id,
        "source_family": family, "source_url": "https://example.org/doc",
        "revision": "test-r1", "artifact_sha256": hashlib.sha256(source_id.encode()).hexdigest(),
        "captured_at": "2026-10-11", "publication_date": "1998-03-01",
        "license_expression": "CC0-1.0", "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "rights_status": "approved", "permitted_uses": ["pretrain", "evaluation"],
        "pii_status": "none", "temporal_class": "era_original",
        "known_by_date": "1998-03-01", "visibility": "public_metadata",
        "takedown": False,
    }


class ManifestTests(unittest.TestCase):
    def test_stable_family_split(self):
        self.assertEqual(m.family_split("book_one"), m.family_split("book_one"))
        self.assertIn(m.family_split("book_one"), m.SPLITS)

    def test_approved_admission(self):
        row = m.validate_record(sample())
        self.assertTrue(m.eligible(row, "pretrain"))
        self.assertFalse(m.eligible(row, "sft"))

    def test_review_must_quarantine(self):
        row = sample()
        row.update(rights_status="review_required", permitted_uses=[])
        self.assertFalse(m.eligible(m.validate_record(row), "pretrain"))
        row["permitted_uses"] = ["pretrain"]
        with self.assertRaises(ValueError):
            m.validate_record(row)

    def test_pii_or_takedown_blocks(self):
        row = sample()
        row["pii_status"] = "review_required"
        self.assertFalse(m.eligible(m.validate_record(row), "pretrain"))
        row["pii_status"] = "none"
        row["takedown"] = True
        self.assertFalse(m.eligible(m.validate_record(row), "pretrain"))

    def test_modern_source_needs_proven_historical_date(self):
        row = sample()
        row["temporal_class"] = "era_topic_modern"
        row["publication_date"] = "2024-01-01"
        row["known_by_date"] = None
        self.assertFalse(m.eligible(m.validate_record(row), "pretrain"))
        row["known_by_date"] = "1998-03-01"
        self.assertTrue(m.eligible(m.validate_record(row), "pretrain"))

    def test_era_and_dates_fail_closed(self):
        row = sample()
        row["publication_date"] = "2008-10-01"
        with self.assertRaises(ValueError):
            m.validate_record(row)
        row = sample()
        row["known_by_date"] = "2008-10-01"
        with self.assertRaises(ValueError):
            m.validate_record(row)

    def test_cross_family_duplicate_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = sample(), sample("example_02", "book_two")
            b["artifact_sha256"] = a["artifact_sha256"]
            p = Path(td) / "test.jsonl"
            p.write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n")
            with self.assertRaisesRegex(ValueError, "spans source families"):
                m.load_manifest(p)

    def test_lock_can_detect_changed_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "manifest.jsonl"
            path.write_text(json.dumps(sample()) + "\n")
            lock = m.make_lock(m.load_manifest(path))
            row = sample()
            row["revision"] = "r2"
            path.write_text(json.dumps(row) + "\n")
            self.assertNotEqual(lock, m.make_lock(m.load_manifest(path)))

    def test_manifest_split_override_fails(self):
        with tempfile.TemporaryDirectory() as td:
            row = sample()
            row["split"] = {"train": "test", "test": "train", "validation": "train"}[m.family_split("book_one")]
            p = Path(td) / "manifest.jsonl"
            p.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "split disagrees"):
                m.load_manifest(p)


class InventoryTests(unittest.TestCase):
    def test_metadata_only_no_symlink_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "good.md").write_text("hello")
            (base / "loop").symlink_to(base, target_is_directory=True)
            report = inv.inventory(base)
            self.assertEqual(report["files"], 1)
            self.assertEqual(report["symlinks_skipped"], 1)
            self.assertEqual(report["bytes"], 5)

    def test_not_found_is_not_ready(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(inv.inventory(Path(td) / "absent")["exists"])


class EvaluationTests(unittest.TestCase):
    def test_frozen_60(self):
        report = ev.check()
        self.assertEqual(report["rows"], 60)
        self.assertEqual(report["source_families"], 7)

    def test_tamper_detected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "eval.jsonl"
            p.write_bytes(ev.DATA.read_bytes() + b" \n")
            with self.assertRaisesRegex(ValueError, "lock mismatch"):
                ev.check(p)
            p.write_bytes(ev.DATA.read_bytes().replace(b"t64_eval_001", b"t64_eval_999", 1))
            with self.assertRaisesRegex(ValueError, "lock mismatch"):
                ev.check(p)

    def test_train_eval_family_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            row = sample(family="pandocs_memory_map")
            path = Path(td) / "manifest.jsonl"
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "leakage"):
                ev.check(manifest=path)

    def test_review_registry_complete(self):
        data = json.loads((HERE / "seed_factual_review_2026-10-11.json").read_text())
        self.assertEqual(len(data["entries"]), 19)
        self.assertEqual(len({e["seed_id"] for e in data["entries"]}), 19)
        self.assertTrue(all(not e["eligible_for_training"] for e in data["entries"]))


if __name__ == "__main__":
    unittest.main()
