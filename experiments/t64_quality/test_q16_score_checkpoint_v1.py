"""CPU-only tests for Q16 checkpoint scoring and scalar/batched parity."""
from __future__ import annotations

import hashlib
import math
import unittest
from pathlib import Path

import torch

from experiments.t64_quality import q16_exact_once_scorer as scorer
from experiments.t64_quality.q16_score_checkpoint_v1 import (
    load_model, score_documents, validate_frozen_compact_config,
)

ROOT = Path(__file__).resolve().parent
SEALED_CHECKPOINT = ROOT / "q16_tiny_sealed_checkpoint.pt"
# Fixed-seed trainer-format random-init checkpoint; pin file bytes, not weights reconstructed by the test.
SEALED_CHECKPOINT_SHA256 = "6f405422128f7c6ed67ef105cfaf3cf83d5c3b7a33e3e660a04a4a5dce85bc36"
TOKENIZER_SHA = "b" * 64
ARM = "Q16_TINY_TEST"
SEED = 1996


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fake_documents(lengths):
    docs = []
    for j, n in enumerate(lengths):
        key = f"{j + 1:064x}"
        info = {"doc_sha256": key, "q16_tokens_excluding_eos": n,
                "source_doc_ordinal": j, "source_id": j + 10,
                "utf8_bytes": max(1, n * 2)}
        ids = [2 + ((j * 17 + i * 7) % 62) for i in range(n)]
        docs.append((info, ids))
    return docs


class Q16ScorerAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        actual = sha_file(SEALED_CHECKPOINT)
        if SEALED_CHECKPOINT_SHA256 == "TO_BE_FILLED":
            raise AssertionError("seal the tiny checkpoint SHA256 in this test")
        if actual != SEALED_CHECKPOINT_SHA256:
            raise AssertionError(f"sealed checkpoint SHA drift: {actual}")
        cls.model, cls.checkpoint_sha, _ = load_model(SEALED_CHECKPOINT)

    def test_batched_matches_scalar_on_64_varied_windows(self):
        torch.set_num_threads(1)
        torch.manual_seed(20261024)
        lengths = [256] * 60 + [1, 7, 255, 256]
        docs = fake_documents(lengths)
        scalar = list(score_documents(
            self.model, docs, mode="scalar", batch_windows=11,
            model_checkpoint_sha256=self.checkpoint_sha, arm=ARM,
            seed=SEED, tokenizer_sha256=TOKENIZER_SHA))
        batched = list(score_documents(
            self.model, docs, mode="batched", batch_windows=7,
            model_checkpoint_sha256=self.checkpoint_sha, arm=ARM,
            seed=SEED, tokenizer_sha256=TOKENIZER_SHA))
        self.assertEqual(len(scalar), 64)
        self.assertEqual([r["target_count"] for r in scalar][-4:], [1, 7, 255, 256])
        self.assertEqual([(r["doc_sha256"], r["window"]) for r in scalar],
                         [(r["doc_sha256"], r["window"]) for r in batched])
        a = [v for row in scalar for v in row["target_nll_nats"]]
        b = [v for row in batched for v in row["target_nll_nats"]]
        abs_diffs = [abs(x - y) for x, y in zip(a, b)]
        max_abs = max(abs_diffs)
        max_rel = max(d / max(abs(x), 1e-12) for x, d in zip(a, abs_diffs))
        print(f"Q16 scalar/batched parity: max_abs={max_abs:.9g} max_rel={max_rel:.9g}")
        self.assertLessEqual(max_abs, FROZEN_ABS_TOLERANCE)

    def test_fake_docs_scalar_rows_make_finite_receipt(self):
        docs = fake_documents([1, 7, 257])
        plan = scorer.build_plan(docs, "a" * 64, TOKENIZER_SHA)
        rows = list(score_documents(
            self.model, docs, mode="scalar", batch_windows=4,
            model_checkpoint_sha256=self.checkpoint_sha, arm=ARM,
            seed=SEED, tokenizer_sha256=TOKENIZER_SHA))
        receipt = scorer.check_scores(plan, iter(rows), self.checkpoint_sha,
                                      ARM, SEED)
        self.assertTrue(math.isfinite(receipt["bits_per_raw_byte"]))
        self.assertEqual(receipt["target_tokens_scored"], 265)


# Filled with 10x the measured CPU float32 maximum absolute parity difference,
# with a 1e-5 minimum. The assertion is an explicit frozen regression bound.
FROZEN_ABS_TOLERANCE = 1e-5


if __name__ == "__main__":
    unittest.main()


class FrozenConfigGuardTests(unittest.TestCase):
    BASE = {"vocab_size": 16384, "d_model": 512, "n_heads": 8, "n_kv_heads": 2, "head_dim": 64,
            "n_physical_layers": 5, "loops": 1, "shared_ffn_hidden": 1536, "use_moe": False, "use_engram": False}

    def test_trainer_forced_max_seq_len_512_accepted(self):
        for m in (256, 512):
            validate_frozen_compact_config({**self.BASE, "max_seq_len": m})

    def test_other_max_seq_len_rejected(self):
        with self.assertRaises(ValueError):
            validate_frozen_compact_config({**self.BASE, "max_seq_len": 1024})
        with self.assertRaises(ValueError):
            validate_frozen_compact_config({**self.BASE})
