from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from experiments.teacher_transfer_v1 import lfm25_vocab16k_eval_pair_v1 as scoring


class TinyTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return types.SimpleNamespace(ids=[5 + (ord(char) % 2) for char in text])


class TinyEmbedding:
    def __init__(self, weight):
        self.weight = weight


class EvalPairTests(unittest.TestCase):
    def test_byte_windows_keep_multibyte_characters_whole(self):
        windows = scoring.byte_windows("aβcd", 3)
        self.assertEqual(windows, [("aβ", 3), ("cd", 2)])
        self.assertEqual(sum(n for _, n in windows), len("aβcd".encode("utf-8")))

    def test_nonpositive_window_fails(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            scoring.byte_windows("x", 0)

    def test_unapproved_role_manifest_fails_before_reading_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {
                "schema": scoring.SCHEMA, "label": "UNCLEAN", "data_role": "lockbox",
                "selection_receipt_sha256": scoring.SELECTION_RECEIPT_SHA256,
                "train_receipt_sha256": scoring.TRAIN_RECEIPT_SHA256,
                "train_manifest_sha256": scoring.TRAIN_MANIFEST_SHA256,
                "train_transplant_manifest_sha256": scoring.TRAIN_TRANSPLANT_MANIFEST_SHA256,
                "target_tokenizer_sha256": scoring.TOKENIZER_SHA256,
                "lockbox_access": "none; no lockbox receipt, path, or content was opened",
                "split_check": {"left_role": "train", "right_role": "selection",
                                "train_items": 218_963, "selection_items": 1,
                                "item_key_overlap_count": 0, "normalized_content_overlap_count": 0},
                "documents_manifest": [],
            }
            path = root / "panel.json"
            raw = json.dumps(manifest).encode()
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "role"):
                scoring.load_panel(root, path, hashlib.sha256(raw).hexdigest())

    def test_load_panel_returns_verified_original_byte_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = root / "items"
            items.mkdir()
            raw = b"ab"
            (items / "000000.normalized").write_bytes(raw)
            manifest = {
                "schema": scoring.SCHEMA, "label": "UNCLEAN", "data_role": "selection",
                "selection_receipt_sha256": scoring.SELECTION_RECEIPT_SHA256,
                "train_receipt_sha256": scoring.TRAIN_RECEIPT_SHA256,
                "train_manifest_sha256": scoring.TRAIN_MANIFEST_SHA256,
                "train_transplant_manifest_sha256": scoring.TRAIN_TRANSPLANT_MANIFEST_SHA256,
                "target_tokenizer_sha256": scoring.TOKENIZER_SHA256,
                "lockbox_access": "none; no lockbox receipt, path, or content was opened",
                "split_check": {"left_role": "train", "right_role": "selection",
                                "train_items": 218_963, "selection_items": 1,
                                "item_key_overlap_count": 0, "normalized_content_overlap_count": 0},
                "documents_manifest": [{"item_key_sha256": "a" * 64,
                                        "normalized_path": "items/000000.normalized",
                                        "normalized_sha256": hashlib.sha256(raw).hexdigest(),
                                        "utf8_bytes": len(raw)}],
                "unique_utf8_bytes": len(raw),
            }
            path = root / "panel.json"
            payload = json.dumps(manifest).encode()
            path.write_bytes(payload)
            with patch.object(scoring, "EXPECTED_SELECTION_DOCUMENTS", 1), \
                 patch.object(scoring, "EXPECTED_SELECTION_BYTES", len(raw)):
                loaded, docs = scoring.load_panel(root, path, hashlib.sha256(payload).hexdigest())
            self.assertEqual(loaded["data_role"], "selection")
            self.assertEqual(docs[0]["bytes"], 2)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_pair_score_updates_then_restores_only_tied_table(self):
        import torch

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                weight = torch.nn.Parameter(torch.zeros((16_384, 2048)))
                self.input = TinyEmbedding(weight)
                self.output = TinyEmbedding(weight)
                self.config = types.SimpleNamespace(
                    tie_word_embeddings=True, vocab_size=16_384,
                    bos_token_id=3, eos_token_id=7, pad_token_id=1,
                    use_cache=False,
                )

            def get_input_embeddings(self):
                return self.input

            def get_output_embeddings(self):
                return self.output

            def forward(self, input_ids, attention_mask, use_cache=False):
                logits = torch.zeros((*input_ids.shape, 16_384), dtype=torch.float32)
                logits[..., 0] = self.input.weight[0, 0]
                return types.SimpleNamespace(logits=logits)

        model = TinyModel()
        overlay = torch.zeros((16_384, 2048))
        overlay[0, 0] = 2.0
        result = scoring.score_model_pair(
            model, TinyTokenizer(),
            [{"item_key_sha256": "a" * 64, "text": "ab", "utf8_bytes": 2, "bytes": 2}],
            overlay, window_bytes=8, batch_size=1,
        )
        self.assertEqual(result["scored_tokens"], 2)
        self.assertEqual(result["bytes_scored"], 2)
        self.assertEqual(result["step0"]["eos_nll_nats_per_document"]["count"], 1)
        self.assertGreater(result["soft_target_kl_step0_to_healed_nats_per_position"]["mean"], 0)
        self.assertEqual(float(model.input.weight[0, 0].detach()), 0.0)
        self.assertIs(model.input.weight, model.output.weight)


if __name__ == "__main__":
    unittest.main()
