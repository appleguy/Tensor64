"""Synthetic, temporary-artifact tests for qa_lineage_audit.py."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from qa_lineage_audit import ExpectedCounts, HOLD_NAME, audit


CANARY = "PRIVATE-CANDIDATE-CANARY-MUST-NOT-PRINT"
UNIT = "synthetic-unit"
STYLE = "test-style"


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _seal(value: dict[str, Any], field: str) -> str:
    body = {key: item for key, item in value.items() if key != field}
    raw = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return _sha(raw)


def _sealed_candidate(candidate_id: str, text: str) -> dict[str, Any]:
    candidate: dict[str, Any] = {
        "candidate_id": candidate_id,
        "messages": [{"role": "assistant", "content": text}],
        "evidence": [],
        "generator": "synthetic-test",
        "response_sha256": "a" * 64,
    }
    candidate["candidate_sha256"] = _seal(candidate, "candidate_sha256")
    return candidate


def _sealed_bundle(candidate: dict[str, Any]) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "drafts": {"candidates": [candidate]},
        "reviews": [
            {
                "candidate_id": candidate["candidate_id"],
                "candidate_sha256": candidate["candidate_sha256"],
                "verdict": "accept",
            }
        ],
        "reviewer": "synthetic",
    }
    bundle["review_bundle_sha256"] = _seal(bundle, "review_bundle_sha256")
    return bundle


def _write_json(path: Path, value: Any) -> bytes:
    raw = _json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


class QALineageAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="qa-lineage-audit-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = self.root / "shard1-w4" / "run" / "units" / UNIT / STYLE
        self.call = self.bundle / "calls" / "qa-critic-pass-v4-sabi"
        self.candidate_id = "synthetic-candidate-001"
        self.old = _sealed_candidate(self.candidate_id, CANARY + " old bytes")
        self.current = _sealed_candidate(self.candidate_id, CANARY + " replacement bytes")

        self.bundle.mkdir(parents=True)
        _write_json(
            self.bundle / HOLD_NAME,
            {
                "drafts": [
                    {
                        "candidate_id": self.candidate_id,
                        "candidate_sha256": self.old["candidate_sha256"],
                        "outcome": "critic_error",
                        "reason": "synthetic failure reason",
                    }
                ],
                "error": "synthetic error",
                "outcome": "critic_error",
            },
        )
        _write_json(self.bundle / "qa-critic-reviewed.json", _sealed_bundle(self.current))

        self.call.mkdir(parents=True)
        prompt = (
            "Synthetic critic instructions.\n"
            "# CANDIDATES WITH HASHES\n"
            + json.dumps([self.old], ensure_ascii=False, separators=(",", ":"))
            + "\nSynthetic trailing rubric.\n"
        ).encode("utf-8")
        schema = b'{"type":"object"}\n'
        response = _json_bytes(
            {
                "reviews": [
                    {
                        "candidate_id": self.candidate_id,
                        "candidate_sha256": self.old["candidate_sha256"],
                        "verdict": "accept",
                    }
                ]
            }
        )
        (self.call / "prompt.txt").write_bytes(prompt)
        (self.call / "output-schema.json").write_bytes(schema)
        (self.call / "response.json").write_bytes(response)

        shared = {
            "family": "synthetic-family",
            "critic_family": "cross-family",
            "model": "synthetic-model",
            "route": "synthetic-route",
            "author_family": "synthetic-author",
            "role": "critic",
            "prompt_sha256": _sha(prompt),
            "output_schema_sha256": _sha(schema),
        }
        _write_json(
            self.call / "intent.json",
            {
                "schema": "t64-model-call-intent-v1",
                **shared,
                "response_sha256": "",
            },
        )
        _write_json(
            self.call / "receipt.json",
            {
                "schema": "t64-model-call-receipt-v1",
                **shared,
                "response_sha256": _sha(response),
            },
        )
        self.expected = ExpectedCounts(hold_files=1, held_entries=1, changed_candidates=1)

    def test_valid_binding_passes_without_emitting_candidate_text(self) -> None:
        report = audit(self.root, self.expected)
        rendered = json.dumps(report, sort_keys=True)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["counts"]["critic_bindings_verified"], 1)
        self.assertEqual(report["counts"]["changed_candidates"], 1)
        self.assertNotIn(CANARY, rendered)
        self.assertNotIn(self.candidate_id, rendered)
        self.assertNotIn(self.old["candidate_sha256"], rendered)

    def test_tampered_prompt_and_response_fail_their_hash_checks(self) -> None:
        with (self.call / "prompt.txt").open("ab") as stream:
            stream.write(b"tamper")
        with (self.call / "response.json").open("ab") as stream:
            stream.write(b" ")

        report = audit(self.root, self.expected)
        codes = {failure["code"] for failure in report["failures"]}
        self.assertEqual(report["status"], "fail")
        self.assertIn("intent_prompt_sha_mismatch", codes)
        self.assertIn("receipt_prompt_sha_mismatch", codes)
        self.assertIn("receipt_response_sha_mismatch", codes)
        self.assertEqual(report["counts"]["critic_bindings_verified"], 0)

    def test_missing_receipt_fails_closed(self) -> None:
        (self.call / "receipt.json").unlink()
        report = audit(self.root, self.expected)
        codes = {failure["code"] for failure in report["failures"]}
        self.assertEqual(report["status"], "fail")
        self.assertIn("missing_or_nonfile_artifact", codes)
        self.assertEqual(report["counts"]["critic_bindings_verified"], 0)
        self.assertEqual(report["counts"]["critic_bindings_failed"], 1)

    def test_missing_matching_identity_fields_fail_closed(self) -> None:
        for filename in ("intent.json", "receipt.json"):
            path = self.call / filename
            record = json.loads(path.read_text(encoding="utf-8"))
            del record["model"]
            _write_json(path, record)
        report = audit(self.root, self.expected)
        codes = {failure["code"] for failure in report["failures"]}
        self.assertEqual(report["status"], "fail")
        self.assertIn("intent_identity_field_missing", codes)
        self.assertIn("receipt_identity_field_missing", codes)

    def test_digest_mismatch_in_response_fails_even_with_valid_receipt_hash(self) -> None:
        response_path = self.call / "response.json"
        response = json.loads(response_path.read_text(encoding="utf-8"))
        response["reviews"][0]["candidate_sha256"] = "f" * 64
        response_bytes = _write_json(response_path, response)
        receipt_path = self.call / "receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt["response_sha256"] = _sha(response_bytes)
        _write_json(receipt_path, receipt)

        report = audit(self.root, self.expected)
        codes = {failure["code"] for failure in report["failures"]}
        self.assertEqual(report["status"], "fail")
        self.assertIn("prompt_response_candidate_binding_mismatch", codes)
        self.assertEqual(report["counts"]["critic_bindings_verified"], 0)


if __name__ == "__main__":
    unittest.main()
