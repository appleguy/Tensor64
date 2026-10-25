"""CPU-only tests for Q16 checkpoint scoring and scalar/batched parity."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.t64_quality import q16_exact_once_scorer as scorer
from experiments.t64_quality.q16_score_checkpoint_v1 import (
    load_model, score_documents, validate_frozen_compact_config,
    validate_frozen_q16_arm_config, validate_candidate_plan,
)
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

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

    def test_expected_vocab_default_is_16k_and_accepts_16k(self):
        validate_frozen_compact_config({**self.BASE, "max_seq_len": 256})

    def test_expected_vocab_8k_accepted_when_requested(self):
        validate_frozen_compact_config({**self.BASE, "vocab_size": 8192, "max_seq_len": 256}, expected_vocab=8192)

    def test_expected_vocab_8k_rejects_16k_config(self):
        with self.assertRaises(ValueError):
            validate_frozen_compact_config({**self.BASE, "vocab_size": 16384, "max_seq_len": 256}, expected_vocab=8192)

    def test_expected_vocab_rejects_non_8k_16k(self):
        with self.assertRaises(ValueError):
            validate_frozen_compact_config({**self.BASE, "vocab_size": 32000, "max_seq_len": 256}, expected_vocab=32000)


class Q16ArmHeadBindingTests(unittest.TestCase):
    BASE_8K = {"vocab_size": 8192, "d_model": 512, "n_heads": 8, "n_kv_heads": 2, "head_dim": 64,
               "n_physical_layers": 5, "loops": 1, "shared_ffn_hidden": 1536, "use_moe": False,
               "use_engram": False, "max_seq_len": 256, "head_rank": None, "head_tied_input": False}
    BASE_16K = {**BASE_8K, "vocab_size": 16384}

    def test_all_registered_arms_pass_with_exact_manifest_geometry(self):
        # A0': 8K, dense tied
        validate_frozen_q16_arm_config(self.BASE_8K, "A0'")
        # A2: 16K, dense tied
        validate_frozen_q16_arm_config(self.BASE_16K, "A2")
        # A3: 16K, rank 128, tied input
        validate_frozen_q16_arm_config({**self.BASE_16K, "head_rank": 128, "head_tied_input": True}, "A3")
        # A9: 16K, rank 128, separate input
        validate_frozen_q16_arm_config({**self.BASE_16K, "head_rank": 128, "head_tied_input": False}, "A9")

    def test_unsupported_arm_rejected(self):
        for bad_arm in ("UNKNOWN", "A1", "A0", "Q16_TINY_TEST"):
            with self.assertRaises(ValueError):
                validate_frozen_q16_arm_config(self.BASE_16K, bad_arm)

    def test_a0_prime_requires_vocab_8192_and_dense_tied(self):
        # vocab 16384 rejected for A0'
        with self.assertRaises(ValueError):
            validate_frozen_q16_arm_config(self.BASE_16K, "A0'")
        # rank 128 rejected for A0'
        with self.assertRaises(ValueError):
            validate_frozen_q16_arm_config({**self.BASE_8K, "head_rank": 128}, "A0'")
        # head_tied_input True rejected for A0'
        with self.assertRaises(ValueError):
            validate_frozen_q16_arm_config({**self.BASE_8K, "head_tied_input": True}, "A0'")

    def test_16k_arms_reject_8k_vocab(self):
        for arm in ("A2", "A3", "A9"):
            with self.assertRaises(ValueError):
                validate_frozen_q16_arm_config(self.BASE_8K, arm)

    def test_a2_rejects_factorized_or_tied_input(self):
        with self.assertRaises(ValueError):
            validate_frozen_q16_arm_config({**self.BASE_16K, "head_rank": 128}, "A2")
        with self.assertRaises(ValueError):
            validate_frozen_q16_arm_config({**self.BASE_16K, "head_tied_input": True}, "A2")

    def test_a3_rejects_missing_rank_or_untied_input(self):
        # A3 with head_rank None
        with self.assertRaises(ValueError):
            validate_frozen_q16_arm_config({**self.BASE_16K, "head_rank": None, "head_tied_input": True}, "A3")
        # A3 with head_rank 97
        with self.assertRaises(ValueError):
            validate_frozen_q16_arm_config({**self.BASE_16K, "head_rank": 97, "head_tied_input": True}, "A3")
        # A3 with head_tied_input False (A9 geometry)
        with self.assertRaises(ValueError):
            validate_frozen_q16_arm_config({**self.BASE_16K, "head_rank": 128, "head_tied_input": False}, "A3")

    def test_a9_rejects_missing_rank_or_tied_input(self):
        # A9 with head_rank None
        with self.assertRaises(ValueError):
            validate_frozen_q16_arm_config({**self.BASE_16K, "head_rank": None, "head_tied_input": False}, "A9")
        # A9 with head_rank 97
        with self.assertRaises(ValueError):
            validate_frozen_q16_arm_config({**self.BASE_16K, "head_rank": 97, "head_tied_input": False}, "A9")
        # A9 with head_tied_input True (A3 geometry)
        with self.assertRaises(ValueError):
            validate_frozen_q16_arm_config({**self.BASE_16K, "head_rank": 128, "head_tied_input": True}, "A9")


class Q16CanonicalPlanTests(unittest.TestCase):
    def test_rederives_full_8k_plan_and_rejects_window_tampering(self):
        candidate = {"frozen8k_tokenizer_sha256": "8" * 64,
                     "q16_tokenizer_sha256": "1" * 64}
        info = {"doc_sha256": "d" * 64, "q16_tokens_excluding_eos": 2,
                "source_doc_ordinal": 0, "source_id": 5, "utf8_bytes": 7}
        docs = [(info, [2, 3, 4])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.json"
            path.write_text(json.dumps(candidate), encoding="utf8")
            candidate_sha = sha_file(path)
            with patch.object(scorer, "iter_source_docs", return_value=iter(docs)):
                plan = scorer.build_plan(docs, candidate_sha, candidate["frozen8k_tokenizer_sha256"])
            with patch.object(scorer, "iter_source_docs", return_value=iter(docs)):
                checked = validate_candidate_plan(path, plan, "A0'")
            self.assertEqual(checked, candidate)
            forged = json.loads(json.dumps(plan))
            forged["windows"][0]["target_sha256"] = "f" * 64
            with patch.object(scorer, "iter_source_docs", return_value=iter(docs)):
                with self.assertRaisesRegex(ValueError, "re-derivation"):
                    validate_candidate_plan(path, forged, "A0'")
            wrong_tokenizer = json.loads(json.dumps(plan))
            wrong_tokenizer["tokenizer_sha256"] = candidate["q16_tokenizer_sha256"]
            with patch.object(scorer, "iter_source_docs", return_value=iter(docs)):
                with self.assertRaisesRegex(ValueError, "tokenizer SHA"):
                    validate_candidate_plan(path, wrong_tokenizer, "A0'")


class Q16Scorer8KPathTests(unittest.TestCase):
    def test_iter_source_docs_rejects_invalid_student(self):
        with self.assertRaises(ValueError):
            list(scorer.iter_source_docs("/dummy", student="32k"))

    def test_build_plan_with_8k_targets_allows_target_count_differing_from_q16(self):
        info = {"doc_sha256": "d" * 64, "q16_tokens_excluding_eos": 100,
                "source_doc_ordinal": 0, "source_id": 5, "utf8_bytes": 220}
        # 8K tokenizer produces 112 tokens, differing from q16_tokens_excluding_eos=100
        ids8 = [2 + (i % 60) for i in range(112)]
        plan = scorer.build_plan([(info, ids8)], "cand" * 16, "tok8" * 16)
        self.assertEqual(plan["metrics"]["targets"], 112)
        # However, against frozen T16 tokenizer SHA, the mismatch must be caught
        with self.assertRaises(ValueError):
            scorer.build_plan([(info, ids8)], "cand" * 16, scorer.sha_file(scorer.T16))

    def test_fake_docs_8k_scalar_and_batched_parity_and_receipt(self):
        torch.set_num_threads(1)
        torch.manual_seed(20261024)
        cfg = T64CSConfig(vocab_size=8192, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16,
                          n_physical_layers=1, loops=1, shared_ffn_hidden=128,
                          use_moe=False, use_engram=False, max_seq_len=256)
        model = T64CSHybrid(cfg).eval()
        lengths = [256, 12, 1, 257]
        docs = []
        for j, n in enumerate(lengths):
            key = f"8k{j + 1:062x}"
            info = {"doc_sha256": key, "q16_tokens_excluding_eos": n,
                    "source_doc_ordinal": j, "source_id": j + 20,
                    "utf8_bytes": max(1, n * 2)}
            ids = [2 + ((j * 19 + i * 11) % 5000) for i in range(n)]
            docs.append((info, ids))
        ckpt_sha = "c" * 64
        tok_sha = "t" * 64
        scalar = list(score_documents(
            model, docs, mode="scalar", batch_windows=4,
            model_checkpoint_sha256=ckpt_sha, arm="A0'",
            seed=1996, tokenizer_sha256=tok_sha))
        batched = list(score_documents(
            model, docs, mode="batched", batch_windows=4,
            model_checkpoint_sha256=ckpt_sha, arm="A0'",
            seed=1996, tokenizer_sha256=tok_sha))
        self.assertEqual(len(scalar), 5)  # 256 + 12 + 1 + (256 + 1) = 5 windows
        self.assertEqual([(r["doc_sha256"], r["window"]) for r in scalar],
                         [(r["doc_sha256"], r["window"]) for r in batched])
        a = [v for row in scalar for v in row["target_nll_nats"]]
        b = [v for row in batched for v in row["target_nll_nats"]]
        max_abs = max(abs(x - y) for x, y in zip(a, b))
        self.assertLessEqual(max_abs, FROZEN_ABS_TOLERANCE)
        plan = scorer.build_plan(docs, "cand" * 16, tok_sha)
        receipt = scorer.check_scores(plan, iter(scalar), ckpt_sha, "A0'", 1996)
        self.assertTrue(math.isfinite(receipt["bits_per_raw_byte"]))
        self.assertEqual(receipt["target_tokens_scored"], sum(lengths))
        self.assertEqual(receipt["arm"], "A0'")


if __name__ == "__main__":
    unittest.main()
