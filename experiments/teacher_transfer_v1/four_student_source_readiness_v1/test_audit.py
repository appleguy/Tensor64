#!/usr/bin/env python3
"""Synthetic-only regression checks; no source text or live GPU is needed."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit


def h(value):
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def row(role, index):
    return {
        "doc_hmac": h("doc-%s-%d" % (role, index)),
        "content_sha256": h("content-%s-%d" % (role, index)),
        "source_family_hmac": h("publisher-%s" % role),
        "semantic_cluster_hmac": h("meaning-%s-%d" % (role, index)),
        "role": role,
        "rights_scope": ("private_train_approved" if role == "train"
                         else "private_evaluation_approved"),
        "rights_evidence_sha256": h("synthetic-rights-%s" % role),
    }


def sample():
    return [row(role, i) for role in audit.ROLES for i in range(2)]


class SourceRoleGate(unittest.TestCase):
    def scan(self, records):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "private.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in records),
                         encoding="utf-8")
            return audit.audit_private_index(p)

    def test_one_sample_per_role_no_overlap(self):
        result = self.scan(sample())
        self.assertTrue(result["structural_pass"])
        self.assertEqual(result["role_counts"], {r: 2 for r in audit.ROLES})
        self.assertFalse(result["semantic_and_rights_independently_certified"])

    def test_same_document_across_roles_rejected(self):
        records = sample()
        records[2]["doc_hmac"] = records[0]["doc_hmac"]
        result = self.scan(records)
        self.assertFalse(result["structural_pass"])
        self.assertEqual(result["violations"]["duplicate_document"], 1)

    def test_same_bytes_across_roles_rejected(self):
        records = sample()
        records[2]["content_sha256"] = records[0]["content_sha256"]
        self.assertEqual(self.scan(records)["violations"]["duplicate_content"], 1)

    def test_publisher_across_roles_rejected(self):
        records = sample()
        records[2]["source_family_hmac"] = records[0]["source_family_hmac"]
        result = self.scan(records)
        self.assertFalse(result["structural_pass"])
        self.assertEqual(result["violations"]["cross_role_source_family"], 1)

    def test_semantic_overlap_across_roles_rejected(self):
        records = sample()
        records[2]["semantic_cluster_hmac"] = records[0]["semantic_cluster_hmac"]
        self.assertEqual(
            self.scan(records)["violations"]["cross_role_semantic_cluster"], 1)

    def test_research_only_rights_rejected(self):
        records = sample()
        records[0]["rights_scope"] = "private_research_only_release_unreviewed"
        result = self.scan(records)
        self.assertFalse(result["structural_pass"])
        self.assertEqual(result["violations"]["bad_schema_or_rights"], 1)

    def test_schema_extra_field_rejected(self):
        records = sample()
        records[1]["raw_private_text"] = "not allowed in index"
        self.assertEqual(self.scan(records)["violations"]["bad_schema_or_rights"], 1)

    def test_missing_role_rejected(self):
        result = self.scan([r for r in sample() if r["role"] != "lockbox"])
        self.assertFalse(result["structural_pass"])

    def test_four_distinct_registry_bindings(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            models = {}
            for key, name in audit.NAMES.items():
                p = base / (name + "_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
                p.write_text(name, encoding="utf-8")
                models[key] = {"tokenizer_sha256": audit.sha_file(p)}
            reg = {"current_selected_student_portfolio": {
                "models": models,
                "old_ultra_selected": False,
                "student_model_training_authorized": False,
            }}
            self.assertEqual(audit.verified_students(reg, base),
                             {key: models[key]["tokenizer_sha256"] for key in models})
            models["ling3_tiny"]["tokenizer_sha256"] = h("wrong")
            with self.assertRaises(ValueError):
                audit.verified_students(reg, base)

    def test_historical_receipt_hash_verification(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "materialization.json"
            pins = {}
            for role in audit.ROLES:
                rp = p.parent / (role + ".receipt.json")
                rp.write_text(role, encoding="utf-8")
                pins[role] = audit.sha_file(rp)
            p.write_text(json.dumps({
                "schema": "t64-lightning16k-role-receipt-materialization-v1",
                "label": "UNCLEAN / owner-accepted residual risk",
                "role_counts": dict.fromkeys(audit.ROLES, 1),
                "receipt_sha256": pins,
                "selected_tokenizer_sha256": h("old-ultra"),
            }), encoding="utf-8")
            self.assertEqual(audit.verify_legacy_role_manifest(p)
                             ["receipt_hashes_rechecked"], 4)
            (p.parent / "train.receipt.json").write_text("modified", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit.verify_legacy_role_manifest(p)


if __name__ == "__main__":
    unittest.main()
