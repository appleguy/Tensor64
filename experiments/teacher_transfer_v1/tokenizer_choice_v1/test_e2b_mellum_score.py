#!/usr/bin/env python3
"""Unit tests for E2b Mellum2-Instruct scoring job and alignment verification."""
import math
import unittest
from pathlib import Path

from e2b_mellum_score import (
    MELLUM_VOCAB_SIZE, MELLUM_BOS_ID, MELLUM_ROLE_START_ID, MELLUM_ROLE_END_ID, MELLUM_EOT_ID,
    EXPECTED_TOKENIZER_SHA, EXPECTED_MODEL_SHA, EXPECTED_MODEL_BYTES,
    format_mellum_chat, build_stratified_positions, compute_topk_and_other_mass,
    build_byte_control_mask
)


class TestE2bMellumScoring(unittest.TestCase):
    def test_pinned_constants_and_hashes(self):
        self.assertEqual(MELLUM_VOCAB_SIZE, 98304)
        self.assertEqual(MELLUM_BOS_ID, 0)
        self.assertEqual(MELLUM_ROLE_START_ID, 27)
        self.assertEqual(MELLUM_ROLE_END_ID, 28)
        self.assertEqual(MELLUM_EOT_ID, 28)
        self.assertEqual(EXPECTED_MODEL_SHA, "273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2")
        self.assertEqual(EXPECTED_TOKENIZER_SHA, "58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a")
        self.assertEqual(EXPECTED_MODEL_BYTES, 12925416096)

    def test_mellum_chat_template_formatting(self):
        user = "Explain RDRAM timing."
        prompt = format_mellum_chat(user, "")
        self.assertEqual(prompt, "<|im_start|>user\nExplain RDRAM timing.<|im_end|>\n<|im_start|>assistant\n")
        self.assertTrue(prompt.startswith("<|im_start|>user\n"))
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
        self.assertIn("<|im_end|>\n<|im_start|>assistant\n", prompt)

        prompt_with_prefix = format_mellum_chat(user, "The timing is ")
        self.assertEqual(prompt_with_prefix, "<|im_start|>user\nExplain RDRAM timing.<|im_end|>\n<|im_start|>assistant\nThe timing is ")

    def test_stratified_positions_structure(self):
        positions = build_stratified_positions(None, total_target=96)
        self.assertEqual(len(positions), 96)
        strata = {p["stratum"] for p in positions}
        expected_strata = {"answer", "chat", "story", "whitespace", "number", "eot"}
        self.assertEqual(strata, expected_strata)
        for s in expected_strata:
            count = sum(1 for p in positions if p["stratum"] == s)
            self.assertEqual(count, 16)

    def test_compute_topk_and_other_mass(self):
        # Synthetic distribution with known probabilities
        # Let top 3 tokens have weights e^10, e^9, e^8, rest low
        weights = [10.0, 9.0, 8.0] + [0.0] * 125 + [-5.0] * 1000
        topk, other, logz = compute_topk_and_other_mass(weights, k=128)
        self.assertAlmostEqual(topk + other, 1.0, places=6)
        self.assertGreater(topk, 0.99)
        self.assertGreaterEqual(other, 0.0)
        self.assertTrue(math.isfinite(logz))

    def test_byte_control_mask_structure(self):
        # Mock tokenizer document
        mock_doc = {
            "model": {
                "vocab": {
                    "a": 1,
                    "b": 2,
                    "<|endoftext|>": 0,
                    "<|im_start|>": 27,
                    "<|im_end|>": 28,
                }
            },
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "special": True},
                {"id": 27, "content": "<|im_start|>", "special": True},
                {"id": 28, "content": "<|im_end|>", "special": True},
            ]
        }
        # Add remaining entries up to 98304
        for i in range(29, 98304):
            mock_doc["model"]["vocab"][f"tok_{i}"] = i

        mask = build_byte_control_mask(mock_doc)
        self.assertEqual(len(mask), 98304)
        self.assertEqual(mask[0], 0)   # BOS
        self.assertEqual(mask[27], 0)  # im_start
        self.assertEqual(mask[28], 0)  # im_end
        self.assertEqual(mask[1], 1)   # 'a' is valid byte
        self.assertEqual(mask[2], 1)   # 'b' is valid byte


class TestMissingTeacherTokenizerFallback(unittest.TestCase):
    """The Mellum teacher tokenizer must never be silently substituted with a
    student tokenizer: a non-Mellum file can never pass
    verify_mellum_tokenizer_manifest (pinned SHA + vocab 98304), so the old
    fallback crashed the run with a misleading 'SHA mismatch' on hosts where
    only the student tokenizer exists (e.g. the Windows GPU host)."""

    def test_missing_teacher_tokenizer_skips_verification_without_crash(self):
        import json
        import os
        import sys
        import tempfile
        from unittest import mock

        import e2b_mellum_score as mod

        fallback = "E:/Tensor64/tok-control-v1/refit-v3/bpe-12288/tokenizer.json"

        class HostPath(Path):
            """Simulates the Windows host: the student fallback file exists,
            all other paths resolve normally."""

            def exists(self):
                return str(self) == fallback or super().exists()

        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "results.json")
            argv = [
                "e2b_mellum_score.py", "--dry-run",
                "--teacher-tokenizer", "/nonexistent/mellum2-instruct.tokenizer.json",
                "--lockbox", "/nonexistent/lockbox.jsonl",
                "--p16-tokenizer", "/nonexistent/p16.json",
                "--i12-tokenizer", "/nonexistent/i12.json",
                "--c16-tokenizer", "/nonexistent/c16.json",
                "--out", out,
            ]
            with mock.patch.object(mod, "Path", HostPath), \
                 mock.patch.object(sys, "argv", argv):
                mod.main()
            with open(out, "r", encoding="utf-8") as f:
                results = json.load(f)

        self.assertEqual(results["teacher_tokenizer_verification"]["status"], "skipped")
        self.assertEqual(results["teacher_tokenizer_verification"]["reason"], "not_found")


if __name__ == "__main__":
    unittest.main()
