"""CPU-only static tests for the native Windows 8K tokenizer evaluation."""
from __future__ import annotations

from pathlib import Path
import unittest

from experiments.t64_quality.eval_english_facts_checkpoint_v2 import (
    G11_LEGACY_SHA, EXPECTED_EVAL_SHA, EXPECTED_TOK_SHA,
    framing, prompt_token_ids, read_locked_fixture, checkpoint_format,
)


class StubEncoding:
    def __init__(self, ids):
        self.ids = ids


class StubTokenizer:
    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=False):
        self.calls.append((text, add_special_tokens))
        return StubEncoding([10, 20, 30])


class EnglishFactsBPEEvaluationTests(unittest.TestCase):
    def test_g11_pin_and_fixture_sha(self):
        self.assertEqual(G11_LEGACY_SHA,
                         "972e0eee7fd2e9eac2cf3ddb4a713c622bb542fbfa9b70973400ab0163406322")
        self.assertEqual(len(EXPECTED_EVAL_SHA), 64)
        self.assertEqual(len(EXPECTED_TOK_SHA), 64)

    def test_historical_sft_checkpoint_provenance_fail_closed(self):
        self.assertEqual(checkpoint_format({"arch": "t64cs_hybrid"}), "t64cs_hybrid_pretraining")
        self.assertEqual(
            checkpoint_format({"base_checkpoint_sha256": G11_LEGACY_SHA,
                               "steps": 2000, "supervised_tokens_seen": 20000}),
            "historical_mixed_G11_initialized_v8_assistant_SFT")
        self.assertEqual(
            checkpoint_format({"base_checkpoint_sha256": G11_LEGACY_SHA,
                               "steps": 48, "supervised_tokens_seen": 100}),
            "historical_mixed_G11_initialized_SFT_canary48")
        for checkpoint in (
            {"steps": 2000, "supervised_tokens_seen": 20000},
            {"base_checkpoint_sha256": G11_LEGACY_SHA, "steps": 49, "supervised_tokens_seen": 20000},
            {"arch": "unknown"},
        ):
            with self.assertRaises(RuntimeError):
                checkpoint_format(checkpoint)

    def test_prompt_format_excludes_bos_and_spurious_tokens(self):
        stub = StubTokenizer()
        self.assertEqual(prompt_token_ids(stub, "Explain gravity."), [10, 20, 30])
        self.assertEqual(stub.calls, [("User: Explain gravity.\nAssistant:", False)])
        self.assertEqual(framing("Name Saturn's rings."), "User: Name Saturn's rings.\nAssistant:")

    def test_locked_48_scoring_is_not_persona(self):
        file = Path(__file__).resolve().parents[2] / "experiments/t64_quality/eval_english_facts_128_v1.jsonl"
        rows = read_locked_fixture(file)
        self.assertEqual(len(rows), 48)
        self.assertTrue(all(x["training_admission"] is False for x in rows))
        self.assertTrue(all(x["max_new_tokens"] == 128 for x in rows))


if __name__ == "__main__":
    unittest.main()
