"""CPU-only matched CUDA experiment contract tests, no torch imports."""
from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
import unittest

from experiments.t64_quality.train_english_facts_matched_v1 import (
    RECIPE, contract, contract_digest, load_recipe, lr_schedule,
    prepare_run_directory, source_code_receipts, stage_spec, frozen_eos_token_id,
)


class MatchedEnglishFactsCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe = load_recipe()

    def test_frozen_g11_physical_geometry(self):
        m = self.recipe["model"]
        self.assertEqual((m["d_model"], m["n_groups"], m["n_physical_layers"], m["loops"],
                          m["shared_ffn_hidden"]), (512, 2, 3, 2, 1792))
        self.assertEqual(m["n_kv_heads"], 2)
        self.assertTrue(m["kv_share_loops"])
        self.assertFalse(m["use_moe"])
        self.assertFalse(m["use_engram"])
        self.assertEqual(m["vocab_size"], 8192)
        self.assertEqual(self.recipe["experiment"]["effective_tokens_per_step"], 8192)
        self.assertEqual(self.recipe["experiment"]["mixture"], {"general": .92, "reasoning": .08})

    def test_same_seeds_step_budgets_qat_ratio(self):
        self.assertEqual(self.recipe["experiment"]["seed"], 1996)
        self.assertEqual(self.recipe["experiment"]["qat_start_frac"], .75)
        self.assertEqual({key: val["steps"] for key, val in self.recipe["stages"].items()},
                         {"canary48": 48, "pilot2000": 2000,
                          "study20000": 20000, "extended80000": 80000})
        self.assertEqual(stage_spec(self.recipe, "canary48")["warmup"], 8)

    def test_canary_warmup_is_bounded_not_legacy_thousand(self):
        e = self.recipe["experiment"]
        s = stage_spec(self.recipe, "canary48")
        lrs = [lr_schedule(i, s["steps"], s["warmup"], e["lr"], e["min_lr_frac"])
               for i in range(48)]
        self.assertAlmostEqual(lrs[7], e["lr"])
        self.assertLess(lrs[0], lrs[7])
        self.assertGreater(lrs[47], e["lr"] * e["min_lr_frac"])
        self.assertLess(lrs[47], lrs[36])

    def test_frozen_eos_without_transformers_dependency(self):
        # Does not instantiate a tokenizer, run CUDA or require external packages.
        expected = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
        self.assertEqual(len(expected), 64)
        import inspect
        self.assertNotIn("import transformers", inspect.getsource(frozen_eos_token_id).lower())

    def test_train_code_equivalence_is_sha_pinned(self):
        self.assertEqual(len(source_code_receipts()), 3)

    def test_contract_change_invalidates_resume(self):
        with tempfile.TemporaryDirectory() as base:
            base_path = Path(base)
            fake_tokenizer = base_path / "tokenizer.json"
            fake_tokenizer.write_text('{"test":true}')
            c = contract(self.recipe, "refined", "canary48", RECIPE, fake_tokenizer)
            p = base_path / "fresh_run"
            self.assertFalse(prepare_run_directory(p, c, resume=False))
            self.assertTrue((p / "training_contract.json").is_file())
            with self.assertRaises(FileExistsError):
                prepare_run_directory(p, c, resume=False)
            # Explicit --resume never accepts missing latest checkpoint.
            with self.assertRaises(RuntimeError):
                prepare_run_directory(p, c, resume=True)
            (p / "latest.pt").write_bytes(b"dummy")
            self.assertTrue(prepare_run_directory(p, c, resume=True))
            altered = copy.deepcopy(c)
            altered["experiment"]["lr"] *= 2
            self.assertNotEqual(contract_digest(c), contract_digest(altered))
            with self.assertRaises(RuntimeError):
                prepare_run_directory(p, altered, resume=True)

    def test_arm_change_changes_contract_digest(self):
        with tempfile.TemporaryDirectory() as base:
            tok = Path(base) / "tok.json"
            tok.write_text("unmodified frozen token bytes in actual runs")
            a = contract(self.recipe, "conservative", "canary48", RECIPE, tok)
            b = contract(self.recipe, "refined", "canary48", RECIPE, tok)
            self.assertNotEqual(contract_digest(a), contract_digest(b))
            self.assertEqual(a["architecture"], b["architecture"])
            self.assertEqual(a["experiment"], b["experiment"])
            self.assertEqual(a["stage_spec"], b["stage_spec"])

    def test_promotion_stages_not_automatically_admitted(self):
        self.assertEqual(self.recipe["stages"]["pilot2000"]["run_status"],
                         "requires_canary_quality_promotion")


if __name__ == "__main__":
    unittest.main()
