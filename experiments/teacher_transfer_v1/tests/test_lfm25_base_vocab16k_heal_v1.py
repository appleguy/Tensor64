from __future__ import annotations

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


  def test_cuda_gate_accepts_wrxcapture_schema_and_preserves_freshness(self):
    temp = tempfile.TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    root = Path(temp.name)
    admission_path = root / "admission.json"
    lease_path = root / "lease.json"
    gpu_uuid = "GPU-01234567-89ab-cdef-0123-456789abcdef"
    now = datetime(2026, 10, 30, 2, 0, tzinfo=timezone.utc)
    admission_path.write_text(json.dumps({
        "capturedAtUtc": (now - timedelta(seconds=300)).isoformat().replace("+00:00", "Z"),
        "scope": {"gpuIndex": 1}, "gpuUuid": gpu_uuid, "label": "UNCLEAN",
    }), encoding="utf-8")
    lease_path.write_text(json.dumps({
        "lease_id": "lease-synthetic", "gpu_id": gpu_uuid, "gpu_index": 1,
    }), encoding="utf-8")
    admission_sha = heal.sha256_file(admission_path)
    lease_sha = heal.sha256_file(lease_path)

    with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": gpu_uuid}):
        gate = heal.verify_cuda_gate(admission_path, admission_sha, lease_path, lease_sha,
                                     "cuda:0", now=now)
        self.assertEqual(gate["gpu_index"], 1)
        self.assertEqual(gate["gpu_uuid"], gpu_uuid)
        self.assertEqual(gate["device"], "cuda:0")
        with self.assertRaisesRegex(ValueError, "not fresh"):
            heal.verify_cuda_gate(admission_path, admission_sha, lease_path, lease_sha,
                                  "cuda:0", now=now + timedelta(seconds=1))
        with self.assertRaisesRegex(ValueError, "indices differ"):
            lease_path.write_text(json.dumps({
                "lease_id": "lease-synthetic", "gpu_id": gpu_uuid, "gpu_index": 0,
            }), encoding="utf-8")
            heal.verify_cuda_gate(admission_path, admission_sha, lease_path,
                                  heal.sha256_file(lease_path), "cuda:0", now=now)

    with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-other"}):
        with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
            heal.verify_cuda_gate(admission_path, admission_sha, lease_path,
                                  heal.sha256_file(lease_path), "cuda:0", now=now)


  def test_cuda_launch_without_admission_or_lease_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "requires admission snapshot"):
        heal.verify_cuda_gate(None, None, None, None, "cuda:0")
    with self.assertRaisesRegex(ValueError, "explicitly admitted CUDA"):
        heal.verify_cuda_gate(None, None, None, None, "cpu")


if __name__ == "__main__":
    unittest.main()
