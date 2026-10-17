import unittest
import json
from pathlib import Path
import tempfile

from experiments.t64_quality.scorecard_report_v1 import if_checks, run, wilson_ci95


class T(unittest.TestCase):
    def test_if_checks(self):
        g = lambda i, t: {"id": i, "continuation": t}
        self.assertTrue(if_checks(g("EF128-033", " Blue. "))["only_blue"])
        self.assertFalse(if_checks(g("EF128-033", "The color blue is nice"))["only_blue"])
        self.assertTrue(if_checks(g("EF128-031", "Rain falls because clouds get heavy."))["one_sentence"])
        self.assertFalse(if_checks(g("EF128-036", "No. Sorry. Bye."))["two_sentences"])
        self.assertFalse(if_checks(g("EF128-035", "It blocks the Moon"))["no_moon"])
        self.assertTrue(if_checks(g("EF128-032", "a; b; c"))["three_semicolon_items"])

    def test_wilson_interval_boundaries_and_validation(self):
        self.assertEqual(wilson_ci95(0, 10), {"low": 0.0, "high": 0.277533})
        self.assertEqual(wilson_ci95(10, 10), {"low": 0.722467, "high": 1.0})
        with self.assertRaises(ValueError):
            wilson_ci95(1, 0)

    def test_run_adds_intervals_for_all_reported_proportions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "runs/longq_JOB_20261013").mkdir(parents=True)
            evals = root / "evals"
            rows = [
                {"id": "EF128-031", "continuation": "A sentence.", "tokens_generated": 10, "stop_reason": "eos", "three_gram_repetition_fraction": 0.0},
                {"id": "EF128-035", "continuation": "No sun.", "tokens_generated": 20, "stop_reason": "eos", "three_gram_repetition_fraction": 0.1},
                {"id": "EF128-035", "continuation": "No sun.", "tokens_generated": 80, "stop_reason": "length", "three_gram_repetition_fraction": 0.2},
                {"id": "EF128-035", "continuation": "No sun.", "tokens_generated": 64, "stop_reason": "eos", "three_gram_repetition_fraction": 0.3},
            ]
            for suffix in ("48x128_20261013", "48x128_sampled_20261013"):
                folder = evals / f"longq_JOB_{suffix}"
                folder.mkdir(parents=True)
                (folder / "full_generations.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows)
                )

            ifeval_dir = evals / "longq_JOB_ifeval_lite_v1_20261013"
            ifeval_dir.mkdir(parents=True)
            (ifeval_dir / "receipt.json").write_text(json.dumps({"result": {
                "prompt_strict": 0.5, "prompt_loose": 0.75,
                "instruction_strict": 0.25, "instruction_loose": 0.5,
                "n_prompts": 4, "n_instructions": 8,
            }, "efficiency": {}}))

            factual_dir = evals / "longq_JOB_factual_likelihood_v1_20261013"
            factual_dir.mkdir(parents=True)
            factual = {"mc": {
                "chat": {"all": {"acc_norm": 0.5, "chance": 0.25, "n": 4}},
                "plain": {"all": {"acc_norm": 0.75, "chance": 0.25, "n": 4}},
            }, "freeform": {"chat": {"ref_beats_borrowed_answer": 0.5, "pairs": 12}}}
            (factual_dir / "factual_likelihood_v1.json").write_text(json.dumps(factual))

            report = run("JOB", root)
            factuality = report["factuality"]
            self.assertEqual(factuality["mc600_chat_acc_norm"], 0.5)
            self.assertEqual(factuality["mc600_chat_acc_norm_ci95"], wilson_ci95(2, 4))
            self.assertEqual(factuality["mc600_plain_acc_norm_ci95"], wilson_ci95(3, 4))
            self.assertEqual(factuality["freeform_chat_ref_beats_borrowed_ci95"], wilson_ci95(6, 12))

            ife = report["instruction_following_ifeval_lite_120"]
            self.assertEqual(ife["prompt_strict_ci95"], wilson_ci95(2, 4))
            self.assertEqual(ife["prompt_loose_ci95"], wilson_ci95(3, 4))
            self.assertEqual(ife["instruction_strict_ci95"], wilson_ci95(2, 8))
            self.assertEqual(ife["instruction_loose_ci95"], wilson_ci95(4, 8))

            for tag in ("standard", "sampled"):
                efficiency = report[tag]["efficiency"]
                self.assertEqual(efficiency["clean_eos_rate"], 0.75)
                self.assertEqual(efficiency["clean_eos_rate_ci95"], wilson_ci95(3, 4))
                self.assertEqual(efficiency["cap_hit_rate_ci95"], wilson_ci95(1, 4))
                self.assertEqual(efficiency["early_eos_le_16_ci95"], wilson_ci95(1, 4))
                self.assertEqual(efficiency["early_eos_le_32_ci95"], wilson_ci95(2, 4))
                self.assertEqual(efficiency["early_eos_le_64_ci95"], wilson_ci95(3, 4))

if __name__ == "__main__":
    unittest.main()
