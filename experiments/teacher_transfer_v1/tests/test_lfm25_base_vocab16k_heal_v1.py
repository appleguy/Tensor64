from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from experiments.teacher_transfer_v1 import lfm25_base_vocab16k_heal_v1 as heal


def row(target_id: int, source_id: int, token: str | None = None) -> dict:
    return {"kind": "exact", "target_id": target_id,
            "source_row_ids": [source_id], "weights": [1.0], "token": token or str(target_id)}


class FakeEmbedding:
    def __init__(self, weight, padding_idx=None):
        self.weight = weight
        self.padding_idx = padding_idx


class FakeOutput:
    def __init__(self, weight):
        self.weight = weight


class FakeLM:
    def __init__(self, rows, vocab_size, tie=True):
        self.input = FakeEmbedding(rows)
        self.output = FakeOutput(rows)
        self.config = SimpleNamespace(tie_word_embeddings=tie, vocab_size=vocab_size,
                                      hidden_size=len(rows[0]), bos_token_id=0,
                                      eos_token_id=1, pad_token_id=0)
        self.generation_config = SimpleNamespace(bos_token_id=0, eos_token_id=1, pad_token_id=0)

    def get_input_embeddings(self):
        return self.input

    def get_output_embeddings(self):
        return self.output

    def set_input_embeddings(self, value):
        self.input = value

    def tie_weights(self):
        self.output.weight = self.input.weight

    def logits(self, token_id):
        h = self.input.weight[token_id]
        return [sum(a * b for a, b in zip(h, row)) for row in self.output.weight]


def fake_embedding_factory(weight, pad):
    return FakeEmbedding(weight, pad)


class Lfm25BaseVocab16kHealTests(unittest.TestCase):
  def test_row_map_validation_and_weighted_row_transplant(self):
    mapping = {
        "schema": "tensor64-lfm25-tied-row-map-v1",
        "source_rows": 4,
        "target_rows": 3,
        "counts": {"exact": 2, "mean_of_source_pieces": 1},
        "rows": [row(0, 2), row(1, 0),
                 {"kind": "mean", "target_id": 2, "source_row_ids": [1, 3], "weights": [0.25, 0.75]}],
    }
    rows = heal.validate_row_map(mapping, 4, 3)
    source = [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]
    self.assertEqual(heal.initialize_rows(source, rows), [[4.0, 5.0], [0.0, 1.0], [5.0, 6.0]])


  def test_target_to_source_mapping_rejects_composed_piece(self):
    rows = [row(0, 4), row(1, 2),
            {"kind": "mean", "target_id": 2, "source_row_ids": [1, 3], "weights": [0.5, 0.5]}]
    self.assertEqual(heal.target_to_source_ids([1, 0], rows), [2, 4])
    with self.assertRaisesRegex(ValueError, "one-to-one"):
        heal.target_to_source_ids([2], rows)
    with self.assertRaisesRegex(ValueError, "outside resized vocabulary"):
        heal.target_to_source_ids([3], rows)


  def test_tied_model_forward_parity_and_generation_special_ids(self):
    source_rows = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]]
    rows = [row(0, 2), row(1, 0), row(2, 3)]
    model = FakeLM(source_rows, vocab_size=4)
    target_ids = [0, 2, 1]
    source_ids = heal.target_to_source_ids(target_ids, rows)
    before = [model.logits(token) for token in source_ids]
    target_weight = heal.initialize_rows(model.input.weight, rows)
    target_config = {"vocab_size": 3, "hidden_size": 2, "pad_token_id": 1,
                     "bos_token_id": 0, "eos_token_id": 2}
    heal.apply_tied_weight_table(model, target_weight, target_config, fake_embedding_factory)
    after = [model.logits(token) for token in target_ids]
    for before_row, after_row in zip(before, after):
        self.assertEqual(after_row, [before_row[source_id] for source_id in [2, 0, 3]])
    self.assertIs(model.input.weight, model.output.weight)
    self.assertEqual(model.input.padding_idx, 1)
    self.assertEqual(model.config.vocab_size, 3)
    self.assertEqual(model.config.bos_token_id, model.generation_config.bos_token_id)
    self.assertEqual(model.config.eos_token_id, model.generation_config.eos_token_id)
    self.assertEqual(model.config.pad_token_id, model.generation_config.pad_token_id)
    self.assertEqual(model.config.bos_token_id, 0)
    self.assertEqual(model.config.eos_token_id, 2)
    self.assertEqual(model.config.pad_token_id, 1)


  def test_reencode_roundtrip_keeps_explicit_special_spellings(self):
    class SourceTokenizer:
        def decode(self, ids, skip_special_tokens):
            assert skip_special_tokens is False
            return "".join("BabcE"[i] for i in ids)

    class TargetTokenizer:
        chars = {ch: i for i, ch in enumerate("BabcE")}

        def encode(self, text, add_special_tokens):
            assert add_special_tokens is False
            return [self.chars[ch] for ch in text]

    self.assertEqual(heal.reencode_ids([0, 1, 2, 4], SourceTokenizer(), TargetTokenizer()), [0, 1, 2, 4])


  def test_fixture_save_load_roundtrip_preserves_logits(self):
    rows = [row(0, 1), row(1, 0)]
    source = [[3.0, 1.0], [1.0, 2.0]]
    model = FakeLM(source, vocab_size=2)
    model.output.weight = model.input.weight
    expected = model.logits(0)
    import tempfile
    temp = tempfile.TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    checkpoint = Path(temp.name) / "fixture.json"
    payload = {"label": "UNCLEAN", "config": {"vocab_size": 2, "tie_word_embeddings": True},
               "rows": model.input.weight, "row_map": rows}
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")
    loaded = json.loads(checkpoint.read_text(encoding="utf-8"))
    restored = FakeLM(loaded["rows"], loaded["config"]["vocab_size"])
    self.assertEqual(restored.logits(0), expected)
    self.assertEqual(loaded["label"], "UNCLEAN")


  def test_negative_row_map_and_untied_model(self):
    bad = {"schema": "tensor64-lfm25-tied-row-map-v1", "source_rows": 2,
           "target_rows": 2, "counts": {"exact": 2, "mean_of_source_pieces": 0},
           "rows": [row(0, 0), row(0, 1)]}
    with self.assertRaisesRegex(ValueError, "unique"):
        heal.validate_row_map(bad, 2, 2)
    bad_weight = {"schema": "tensor64-lfm25-tied-row-map-v1", "source_rows": 2,
                  "target_rows": 1, "counts": {"exact": 1, "mean_of_source_pieces": 0},
                  "rows": [{"kind": "mean", "target_id": 0,
                            "source_row_ids": [0, 1], "weights": [0.2, 0.2]}]}
    with self.assertRaisesRegex(ValueError, "sum to one"):
        heal.validate_row_map(bad_weight, 2, 1)
    model = FakeLM([[1.0]], vocab_size=1, tie=False)
    with self.assertRaisesRegex(ValueError, "not configured for tied"):
        heal.apply_tied_weight_table(model, [[1.0]], {"vocab_size": 1, "hidden_size": 1,
                                                      "pad_token_id": 0, "bos_token_id": 0,
                                                      "eos_token_id": 0}, fake_embedding_factory)


  def test_copied_next_logits_real_torch_cpu(self):
    try:
        import torch
    except ImportError:
        self.skipTest("torch CPU fixture runs on WRX native Windows")
    logits = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8)
    out = heal.copied_next_token_logits(logits, [0, 2, 3, 1])
    self.assertEqual(tuple(out.shape), (1, 3))
    self.assertEqual(out.tolist(), [[2.0, 11.0, 17.0]])
    with self.assertRaisesRegex(ValueError, "logit/ID sequence shapes"):
        heal.copied_next_token_logits(logits, [0, 1])


  def _write_admitted_receipt_fixture(self, root: Path, now: datetime, gpu_uuid: str):
    capture_path = root / "admission-capture.json"
    receipt_path = root / "admitted-receipt.json"
    lease_path = root / "gpu-lease.tsv"
    captured = (now - timedelta(seconds=300)).isoformat().replace("+00:00", "Z")
    lease_acquired = (now - timedelta(seconds=299)).isoformat().replace("+00:00", "Z")
    row_text = f"1\tSCO-266-run-001\tSCO-266 8B transplant\t{lease_acquired}\tsequence PID 1234"
    lease_path.write_text(f"0\tfree\t\t{lease_acquired}\tnone\n{row_text}\n", encoding="utf-8")
    capture = {
        "label": "HOST / UNCLEAN", "evidence": "HOST", "capturedAtUtc": captured,
        "scope": {"gpuIndex": 1, "gpuUuid": gpu_uuid},
        "policySha256": heal.WRX_POLICY_SHA256,
        "eventRecordExclusions": heal.WRX_EVENT_EXCLUSION_IDS,
        "events": {"querySucceeded": True, "otherCount": 0},
    }
    capture_path.write_text(json.dumps(capture, sort_keys=True), encoding="utf-8")
    receipt = {
        "schema": heal.WRX_ADMITTED_RECEIPT_SCHEMA, "schema_version": 1,
        "decision": "admitted", "issue_id": "SCO-266",
        "evidence": "HOST", "label": "UNCLEAN", "lease_acquired": True,
        "captured_utc": captured,
        "lease_acquired_utc": lease_acquired,
        "receipt_issued_utc": lease_acquired,
        "gpu_index": 1, "gpu_id": gpu_uuid, "lease_id": "SCO-266-run-001",
        "lease_row_sha256": hashlib.sha256(row_text.encode("utf-8")).hexdigest(),
        "policy_sha256": heal.WRX_POLICY_SHA256,
        "event_record_exclusions": heal.WRX_EVENT_EXCLUSION_IDS,
        "event_record_exclusion_authority": heal.WRX_EVENT_EXCLUSION_AUTHORITY,
        "other_fatal_event_count": 0,
        "admission_capture_path": str(capture_path),
        "admission_capture_sha256": heal.sha256_file(capture_path),
        "supervisor_sha256": "a" * 64, "spec_sha256": "b" * 64,
    }
    receipt_path.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
    return receipt_path, lease_path, heal.sha256_file(receipt_path), receipt


  def _admitted_receipt_environment(self, receipt_path: Path, lease_path: Path,
                                    receipt_sha: str, gpu_uuid: str):
    return {
        "T64_WRX_ADMITTED_RECEIPT_PATH": str(receipt_path),
        "T64_WRX_ADMITTED_RECEIPT_SHA256": receipt_sha,
        "T64_WRX_EXPECTED_SUPERVISOR_SHA256": "a" * 64,
        "T64_WRX_EXPECTED_SPEC_SHA256": "b" * 64,
        "T64_WRX_CANONICAL_LEASE_PATH": str(lease_path),
        "T64_WRX_SUPERVISOR_PID": "1234",
        "CUDA_VISIBLE_DEVICES": gpu_uuid,
    }


  def test_cuda_gate_requires_versioned_admitted_receipt_and_current_lease(self):
    temp = tempfile.TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    root = Path(temp.name)
    gpu_uuid = "GPU-01234567-89ab-cdef-0123-456789abcdef"
    now = datetime(2026, 10, 30, 2, 0, tzinfo=timezone.utc)
    receipt_path, lease_path, receipt_sha, receipt = self._write_admitted_receipt_fixture(root, now, gpu_uuid)
    env = self._admitted_receipt_environment(receipt_path, lease_path, receipt_sha, gpu_uuid)

    with patch.dict("os.environ", env), patch.object(heal.os, "getppid", return_value=1234):
        gate = heal.verify_cuda_gate(receipt_path, receipt_sha, "cuda:0", now=now)
        self.assertEqual(gate["admitted_receipt_sha256"], receipt_sha)
        self.assertEqual(gate["gpu_index"], 1)
        self.assertEqual(gate["gpu_uuid"], gpu_uuid)
        self.assertEqual(gate["lease_id"], "SCO-266-run-001")
        self.assertEqual(gate["device"], "cuda:0")
        with self.assertRaisesRegex(ValueError, "not fresh"):
            heal.verify_cuda_gate(receipt_path, receipt_sha, "cuda:0", now=now + timedelta(seconds=1))
        lease_path.write_text("0\tfree\t\t2026-10-30T01:55:00Z\tnone\n1\tother-run\ttraining\t2026-10-30T01:55:00Z\tchanged\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no longer belongs"):
            heal.verify_cuda_gate(receipt_path, receipt_sha, "cuda:0", now=now)

    with patch.dict("os.environ", {**env, "CUDA_VISIBLE_DEVICES": "GPU-other"}), \
         patch.object(heal.os, "getppid", return_value=1234):
        with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
            heal.verify_cuda_gate(receipt_path, receipt_sha, "cuda:0", now=now)

    # A raw read-only snapshot has the right GPU keys but is not permission to launch.
    raw_capture = root / "raw-capture-as-receipt.json"
    raw_capture.write_bytes((root / "admission-capture.json").read_bytes())
    raw_sha = heal.sha256_file(raw_capture)
    with patch.dict("os.environ", {**env,
                                   "T64_WRX_ADMITTED_RECEIPT_PATH": str(raw_capture),
                                   "T64_WRX_ADMITTED_RECEIPT_SHA256": raw_sha}), \
         patch.object(heal.os, "getppid", return_value=1234):
        with self.assertRaisesRegex(ValueError, "unsupported or unversioned"):
            heal.verify_cuda_gate(raw_capture, raw_sha, "cuda:0", now=now)


  def test_cuda_launch_without_admitted_receipt_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "versioned admitted receipt"):
        heal.verify_cuda_gate(None, None, "cuda:0")
    with self.assertRaisesRegex(ValueError, "explicitly admitted CUDA"):
        heal.verify_cuda_gate(None, None, "cpu")


if __name__ == "__main__":
    unittest.main()
