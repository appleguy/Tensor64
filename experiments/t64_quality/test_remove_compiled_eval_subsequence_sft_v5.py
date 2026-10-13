"""Pure CPU source-hit admission tests; never mutate real private corpora."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.t64_quality import remove_compiled_eval_subsequence_sft_v5 as v5


def synthetic():
    hashes = sorted(v5.EXCLUDED_DOCS)
    hits = [
        {"split": "train", "family": "dialogue",
         "eval_id": "EF128-002", "doc_sha256": hashes[0]},
        {"split": "train", "family": "dialogue",
         "eval_id": "EF128-002", "doc_sha256": hashes[1]},
    ]
    hits += [dict(hits[-1]) for _ in range(4)]
    return {
        "schema": "t64-compiled-english-facts-eval-exact-subsequence-audit-v1",
        "corpus_manifest_sha256": v5.V4_SHA,
        "eval_fixture_sha256": v5.EVAL_SHA,
        "prompt_count": 48,
        "unique_encoded_variants": 288,
        "total_exact_hits": 6,
        "distinct_docs_with_hits": 2,
        "distinct_eval_ids_with_hits": ["EF128-002"],
        "scan_targets": [
            {"split": "train", "family": "dialogue", "positions_checked": 270420253, "exact_hit_count": 6},
            {"split": "val", "family": "dialogue", "positions_checked": 8398370, "exact_hit_count": 0},
        ],
        "exact_hits": hits,
    }


class RebuildV5AuditTests(unittest.TestCase):
    def check(self, report):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"audit.json"
            p.write_text(json.dumps(report))
            hashvalue=hashlib.sha256(p.read_bytes()).hexdigest()
            with patch.object(v5, "AUDIT_SHA", hashvalue):
                return v5.checked_exclusions(p)

    def test_only_two_named_training_document_sha(self):
        self.assertEqual(self.check(synthetic()), v5.EXCLUDED_DOCS)

    def test_val_match_must_fail(self):
        report=synthetic()
        report["exact_hits"][0]["split"]="val"
        with self.assertRaises(RuntimeError):
            self.check(report)

    def test_foreign_document_must_fail(self):
        report=synthetic()
        report["exact_hits"][0]["doc_sha256"]="c"*64
        with self.assertRaises(RuntimeError):
            self.check(report)

    def test_unexpected_eval_id_must_fail(self):
        report=synthetic()
        report["exact_hits"][0]["eval_id"]="EF128-001"
        with self.assertRaises(RuntimeError):
            self.check(report)


if __name__=="__main__":
    unittest.main()
