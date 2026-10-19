from __future__ import annotations

import hashlib
import json
import re
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments.t64_quality.dpo_utils_v1 import dpo_loss, sequence_logps
from experiments.t64_quality.dpo_onpolicy_mine_v1 import choose_pairs
from experiments.t64_quality.dpo_pairs_from_teacher_v1 import convert_rows
from experiments.t64_quality.queue_english_facts_long_wrx80_v2 import (
    DPO_JOBS, FACTUAL_EVAL, SFT_JOBS, VARIANT_EVAL, append_rows,
    dpo_command, initial_state, register_appended, validate_append_entry,
)


class _Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?", text))

    @staticmethod
    def token_to_id(token):
        return {"<|endoftext|>": 0, "<|pad|>": 1}.get(token)


class _TinyLanguageModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.next_token_logits = torch.nn.Parameter(torch.tensor([0.0, 0.5, 1.0, 1.5]))

    def forward(self, token_ids):
        return self.next_token_logits.expand(token_ids.shape[0], token_ids.shape[1], -1)


class DpoLossTests(unittest.TestCase):
    def test_reference_equal_policy_gives_log_two(self):
        model = _TinyLanguageModel()
        reference = copy.deepcopy(model)
        token_ids = torch.tensor([[1, 2, 0], [1, 3, 0]])
        policy = sequence_logps(model(token_ids), token_ids, [3, 3], [1, 1])
        ref = sequence_logps(reference(token_ids), token_ids, [3, 3], [1, 1])
        metrics = dpo_loss(policy[:1], policy[1:], ref[:1], ref[1:], beta=0.1)
        self.assertAlmostEqual(float(metrics["loss"]), torch.log(torch.tensor(2.0)).item(), places=7)
        self.assertEqual(float(metrics["reward_margin"]), 0.0)

    def test_known_preference_logit(self):
        metrics = dpo_loss(torch.tensor([-1.0]), torch.tensor([-2.0]),
                           torch.tensor([-1.5]), torch.tensor([-2.0]), beta=0.5)
        # beta * ((-1 + 1.5) - (-2 + 2)) = 0.25
        self.assertAlmostEqual(float(metrics["reward_margin"]), 0.25, places=7)
        self.assertEqual(float(metrics["reward_accuracy"]), 1.0)
        self.assertAlmostEqual(float(metrics["loss"]), torch.nn.functional.softplus(torch.tensor(-0.25)).item(), places=7)

    def test_prompt_tokens_are_masked_from_response_log_probability(self):
        token_ids = torch.tensor([[2, 3, 4, 0]])
        logits = torch.tensor([[[10.0, 0.0, 0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0, 0.0, 10.0],
                                [10.0, 0.0, 0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0, 0.0, 0.0]]])
        value = sequence_logps(logits, token_ids, [4], [2])[0]
        expected = torch.log_softmax(logits[0, 1:3], dim=-1).gather(-1, token_ids[0, 2:4, None]).sum()
        self.assertTrue(torch.allclose(value, expected))


class PairMinerSelectionTests(unittest.TestCase):
    def test_selects_closest_exact_one_failure_and_breaks_ties_by_fail_logprob(self):
        prompt = "Describe a garden."
        constraints = [{"type": "keywords:existence", "kwargs": {"keywords": ["willow"]}}]
        samples = [
            {"sample_id": "pass", "sample_index": 0, "response": "Willow leaves shade the path.",
             "student_tokens": 5, "mean_logprob": -1.0, "clean_eos": True, "policy_reason": None,
             "prompt_tokens": 4, "sampling_seed": 9},
            {"sample_id": "fail_low", "sample_index": 1, "response": "Birch leaves shade the path.",
             "student_tokens": 5, "mean_logprob": -0.8, "clean_eos": True, "policy_reason": None,
             "prompt_tokens": 4, "sampling_seed": 9},
            {"sample_id": "fail_high", "sample_index": 2, "response": "Maple leaves shade the path.",
             "student_tokens": 5, "mean_logprob": -0.2, "clean_eos": True, "policy_reason": None,
             "prompt_tokens": 4, "sampling_seed": 9},
            {"sample_id": "unclean", "sample_index": 3, "response": "Oak leaves shade the path.",
             "student_tokens": 5, "mean_logprob": -0.01, "clean_eos": False, "policy_reason": None,
             "prompt_tokens": 4, "sampling_seed": 9},
        ]
        pairs = choose_pairs("DPO1-000001", prompt, constraints, samples, _Tokenizer())
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["chosen_sample_id"], "pass")
        self.assertEqual(pairs[0]["rejected_sample_id"], "fail_high")
        self.assertEqual(pairs[0]["rejected_scores"], [False])

    def test_at_most_two_pairs_use_distinct_samples(self):
        prompt = "Describe a garden."
        constraints = [{"type": "keywords:existence", "kwargs": {"keywords": ["willow"]}}]
        samples = []
        for index, (response, count) in enumerate((("Willow shades the garden.", 4),
                                                    ("Willow brightens the path.", 4),
                                                    ("Birch shades the garden.", 4),
                                                    ("Maple brightens the path.", 4),
                                                    ("Oak rests beside the path.", 4))):
            samples.append({"sample_id": str(index), "sample_index": index, "response": response,
                            "student_tokens": count, "mean_logprob": -index, "clean_eos": True,
                            "policy_reason": None, "prompt_tokens": 4, "sampling_seed": 2})
        pairs = choose_pairs("DPO1-000002", prompt, constraints, samples, _Tokenizer())
        self.assertLessEqual(len(pairs), 2)
        used = [p[k] for p in pairs for k in ("chosen_sample_id", "rejected_sample_id")]
        self.assertEqual(len(used), len(set(used)))


class TeacherPairConverterTests(unittest.TestCase):
    def test_drop_rules_count_without_truncating(self):
        tokenizer = _Tokenizer()
        rows = [
            {"id": "keep", "prompt": "Describe willow", "chosen": "Willow rests here.", "rejected": "Birch rests here."},
            {"id": "long", "prompt": "Describe willow", "chosen": "one two three four", "rejected": "Birch rests here."},
            {"id": "same", "prompt": "Describe willow", "chosen": "same answer", "rejected": "same answer"},
            {"id": "context", "prompt": "word " * 12, "chosen": "Willow rests here.", "rejected": "Birch rests here."},
            {"id": "missing", "chosen": "Willow rests here.", "rejected": "Birch rests here."},
        ]
        kept, dropped = convert_rows(rows, tokenizer, max_new=3, max_context=10)
        self.assertEqual([row["id"] for row in kept], ["keep"])
        self.assertEqual(dropped["response_over_cap"], 1)
        self.assertEqual(dropped["identical_responses"], 1)
        self.assertEqual(dropped["pair_over_context"], 1)
        self.assertEqual(dropped["missing_prompt"], 1)
        self.assertEqual(kept[0]["prompt_tokens"], 4)


class QueueDpoKindTests(unittest.TestCase):
    def setUp(self):
        self.old_dpo, self.old_sft = dict(DPO_JOBS), dict(SFT_JOBS)
        self.old_variant, self.old_factual = dict(VARIANT_EVAL), dict(FACTUAL_EVAL)
        DPO_JOBS.clear(); SFT_JOBS.clear(); VARIANT_EVAL.clear(); FACTUAL_EVAL.clear()

    def tearDown(self):
        DPO_JOBS.clear(); DPO_JOBS.update(self.old_dpo)
        SFT_JOBS.clear(); SFT_JOBS.update(self.old_sft)
        VARIANT_EVAL.clear(); VARIANT_EVAL.update(self.old_variant)
        FACTUAL_EVAL.clear(); FACTUAL_EVAL.update(self.old_factual)

    def test_registers_dpo_train_and_eval_dependencies(self):
        SFT_JOBS["BASE_SFT"] = {"base": "L97k"}
        spec = {"id": "DPO_OFF", "dpo": {"base": "BASE_SFT", "pairs": "off.jsonl",
                "pairs_sha256": "a" * 64, "beta": 0.1, "lr": 5e-6, "epochs": 1.0}}
        validate_append_entry(spec, {"L97k", "BASE_SFT"})
        state = {"jobs": [{"id": "BASE_SFT", "kind": "train", "run": "BASE_SFT",
                            "dependencies": [], "state": "succeeded", "attempts": 0}], "appended": {}}
        append_rows(state, spec)
        off_eval = {"id": "DPO_OFF_IFEVAL", "eval_variant": {"of": "DPO_OFF", "decoding": "ifeval_lite"}}
        fact = {"id": "DPO_OFF_FACT", "factual_eval": {"of": "DPO_OFF"}}
        validate_append_entry(off_eval, {"L97k", "BASE_SFT", "DPO_OFF"})
        validate_append_entry(fact, {"L97k", "BASE_SFT", "DPO_OFF"})
        append_rows(state, off_eval)
        append_rows(state, fact)
        register_appended(state)
        self.assertEqual(DPO_JOBS["DPO_OFF"]["base"], "BASE_SFT")
        self.assertEqual(state["jobs"][-2]["dependencies"], ["DPO_OFF"])
        self.assertEqual(state["jobs"][-1]["dependencies"], ["DPO_OFF"])
        self.assertEqual(VARIANT_EVAL["DPO_OFF_IFEVAL"]["of"], "DPO_OFF")
        self.assertEqual(FACTUAL_EVAL["DPO_OFF_FACT"]["of"], "DPO_OFF")

    def test_dpo_command_checks_base_receipt_and_pins_pairs(self):
        import experiments.t64_quality.queue_english_facts_long_wrx80_v2 as queue
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base"
            base.mkdir()
            checkpoint = base / "final.pt"
            checkpoint.write_bytes(b"frozen-sft-checkpoint")
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            (base / "receipt.json").write_text(json.dumps({"checkpoint_sha256": digest}))
            DPO_JOBS["DPO_ON"] = {"base": "BASE_SFT", "pairs": "onpolicy.jsonl", "pairs_sha256": "b" * 64,
                                   "beta": 0.1, "lr": 5e-6, "epochs": 1.0}
            original_run_dir = queue.run_dir
            original_python, original_repo = queue.PYTHON, queue.REPO
            try:
                queue.run_dir = lambda jid: base if jid == "BASE_SFT" else root / jid
                queue.PYTHON, queue.REPO = Path("python"), root
                command = dpo_command("DPO_ON")
            finally:
                queue.run_dir = original_run_dir
                queue.PYTHON, queue.REPO = original_python, original_repo
            self.assertIn("--base-sha256", command)
            self.assertIn(digest, command)
            self.assertIn("--pairs-sha256", command)
            self.assertIn("b" * 64, command)
            self.assertIn("--device", command)


if __name__ == "__main__":
    unittest.main()
