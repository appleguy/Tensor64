#!/usr/bin/env python3
"""Unit tests for fail-closed rights ledger; no network or production dataset access."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality import audit_matched_kv_source_rights as rights


class SourceRightsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.queue = self.root / "queue.json"
        self.ledger = self.root / "ledger.json"
        pins = {}
        for name in ("train_fineweb.bin", "val_fineweb.bin",
                     "train_tinystories.bin", "val_tinystories.bin",
                     "train_instruct.bin", "val_instruct.bin"):
            pins[name] = {"bytes": 8, "sha256": name.encode().hex()}
        self.q = {"source_data_pins": pins,
                  "reference_persona_bin": {"bytes": 12, "sha256": "feedbead"}}
        self.queue.write_text(json.dumps(self.q))
        self.d = rights.build(self.q)
        self.d["queue_sha256"] = rights.sha(self.queue)
        self.save()

    def save(self):
        self.ledger.write_text(json.dumps(self.d))

    def test_pending_rights_never_auto_launch(self):
        report = rights.validate(self.queue, self.ledger)
        self.assertTrue(report["input_binding_valid"], report["errors"])
        self.assertFalse(report["training_rights_ready"])
        self.assertFalse(report["launch_authorized"])
        self.assertEqual(len(report["unresolved"]), 6)

    def test_one_family_cannot_approve_others(self):
        rec = self.d["source_records"][0]
        for key in ("chain_of_title_review", "license_compatibility_review",
                    "pii_and_takedown_review", "split_integrity_review",
                    "attribution_implementation"):
            rec[key] = "APPROVED"
        rec.update(dataset_revision_at_acquisition="example-revision",
                   raw_artifact_ids_and_sha256=["sha256:example"],
                   per_record_provenance_manifest="example_manifest.json",
                   human_rights_reviewer="independent_person",
                   human_review_timestamp="2026-10-11T20:00:00-04:00",
                   training_use_authorized=True)
        self.save()
        report = rights.validate(self.queue, self.ledger)
        self.assertFalse(report["training_rights_ready"])
        self.assertTrue(any(x["source_id"] == "instruct" for x in report["unresolved"]))

    def test_queue_hash_drift_blocks(self):
        self.q["change"] = "not pinned"
        self.queue.write_text(json.dumps(self.q))
        r = rights.validate(self.queue, self.ledger)
        self.assertFalse(r["input_binding_valid"])
        self.assertIn("ledger is not bound to current queue bytes", r["errors"])

    def test_source_pin_drift_blocks(self):
        self.d["source_records"][2]["pinned_binary_artifacts"]["train_instruct.bin"]["sha256"] = "bad"
        self.save()
        r = rights.validate(self.queue, self.ledger)
        self.assertFalse(r["input_binding_valid"])
        self.assertTrue(any("incorrect frozen artifact" in s for s in r["errors"]))

    def test_hidden_license_edit_blocks(self):
        self.d["source_records"][2]["card_text_license"] = "CC BY 4.0"
        self.save()
        r = rights.validate(self.queue, self.ledger)
        self.assertFalse(r["input_binding_valid"])
        self.assertTrue(any("source evidence metadata changed" in s for s in r["errors"]))

    def test_removing_source_record_blocks(self):
        self.d["source_records"] = self.d["source_records"][:3]
        self.save()
        r = rights.validate(self.queue, self.ledger)
        self.assertFalse(r["input_binding_valid"])
        self.assertIn("missing, extra or reordered source families", r["errors"])

    def test_even_completely_approved_metadata_does_not_launch(self):
        for rec in self.d["source_records"]:
            for k in ("chain_of_title_review", "license_compatibility_review",
                      "pii_and_takedown_review", "split_integrity_review",
                      "attribution_implementation"):
                rec[k] = "APPROVED"
            rec.update(dataset_revision_at_acquisition="revision",
                       raw_artifact_ids_and_sha256=["sha256:reviewed"],
                       per_record_provenance_manifest="reviewed.json",
                       human_rights_reviewer="independent_reviewer",
                       human_review_timestamp="2026-10-11T22:00:00-04:00",
                       training_use_authorized=True)
        self.d["owner_training_approval"] = True
        self.d["review_state"] = "INDEPENDENTLY_REVIEWED"
        self.save()
        r = rights.validate(self.queue, self.ledger)
        self.assertTrue(r["training_rights_ready"])
        self.assertFalse(r["launch_authorized"])  # separate live resource/review gate always needed


if __name__ == "__main__":
    unittest.main()
