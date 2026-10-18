from __future__ import annotations

import random
import re
import unittest
from types import SimpleNamespace

from .build import Decontaminator
from .spec import CONSTRAINT_TYPES, CHECKERS, compatible, sample_constraints
from .verify import response_policy_reason, targeted_edits, verify


class _SyntheticTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return SimpleNamespace(ids=re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?", text))


class _SyntheticLanguageDetector:
    def compute_language_confidence_values(self, text: str):
        language = "SPANISH" if "este texto" in text.casefold() else "ENGLISH"
        return [SimpleNamespace(language=language, value=0.99)]


class ConstraintGeneratorTests(unittest.TestCase):
    def test_every_type_has_one_checker_and_sampler(self):
        rng = random.Random(31)
        stem = "Describe a small community art table."
        self.assertEqual(set(CONSTRAINT_TYPES), set(CHECKERS))
        for type_id, spec in CONSTRAINT_TYPES.items():
            kwargs, instruction = spec.sample(rng, stem)
            self.assertIsInstance(kwargs, dict, type_id)
            self.assertTrue(instruction.isascii(), type_id)
            self.assertTrue(instruction.strip(), type_id)

    def test_composer_keeps_constraint_families_compatible(self):
        rng = random.Random(71)
        for count in (1, 2, 3):
            for _ in range(200):
                constraints = sample_constraints(rng, "Describe a small garden.", count)
                self.assertEqual(len(constraints), count)
                self.assertTrue(compatible([item["type"] for item in constraints]))

    def test_decontamination_normalized_exact_and_shared_eightgram(self):
        records = [{"key": "A", "prompt": "The silver bicycle rests beside the old wooden bridge today."}]
        check = Decontaminator(records)
        self.assertEqual(check.check("  THE silver bicycle rests beside the old wooden bridge today! ")["reason"], "normalized_exact")
        shared = check.check("A silver bicycle rests beside the old wooden bridge today under clouds.")
        self.assertEqual(shared["reason"], "shared_8gram")
        self.assertGreater(shared["shared_8grams"], 0)
        self.assertFalse(check.check("A robin sings beside the orchard at sunrise.")["rejected"])

    def test_ifbench_ood_checker_samples(self):
        cases = [
            ("count:word_count_range", "One small garden brings neighbors closer together.", {"min_words": 5, "max_words": 8}),
            ("count:unique_word_count", "Willow branches frame a quiet garden gate.", {"N": 6}),
            ("count:conjunctions", "We walk and talk but rest.", {"small_n": 2}),
            ("count:numbers", "We saw 2 birds near 4 trees.", {"N": 2}),
            ("sentence:keyword", "The room feels calm. A willow branch rests here.", {"N": 2, "word": "willow"}),
            ("count:pronouns", "They brought their small basket.", {"N": 2}),
            ("words:repeats", "We share notes and share plans.", {"small_n": 2}),
            ("format:options", "yes", {"options": ["yes", "no", "maybe"]}),
            ("format:newline", "Willow\nbranches\nframe\na\nquiet\ndoor", {}),
            ("format:title_case", "Willow Branches Frame A Quiet Door", {}),
        ]
        for type_id, response, kwargs in cases:
            with self.subTest(type_id=type_id):
                self.assertTrue(CHECKERS[type_id](response, kwargs, ""))

    def test_response_policy_keeps_roleplay_uncertainty_and_rejects_forbidden_output(self):
        detector = _SyntheticLanguageDetector()
        allowed = "As your patient museum guide, I can describe this quiet room. I'm not sure which visitor arrived first."
        self.assertIsNone(response_policy_reason(allowed, detector))
        cases = [
            ("I cannot help with that request, for safety reasons.", "refusal_or_safety_boilerplate"),
            ("```python\nprint('hello')\n```", "code"),
            ("The equation is 2 + 2 = 4.", "math"),
            ("Bonjour, merci beaucoup.", "foreign_phrase"),
            ("Este texto contiene palabras suficientes para detectar que la respuesta completa esta escrita en espanol.", "language_confidence"),
        ]
        for response, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(response_policy_reason(response, detector), expected)

    def test_verifier_excludes_policy_rejected_teacher_output(self):
        constraint = {"type": "keywords:existence", "kwargs": {"keywords": ["willow"]}, "instruction": "Use willow."}
        result = verify(
            [{"id": "policy", "system": "Write in English.", "user": "Describe a garden corner.", "constraints": [constraint]}],
            [{"id": "policy", "response": "I cannot help with that request, for safety reasons."}],
            [{"key": "unrelated", "prompt": "A mountain path crosses a valley of snow."}],
            _SyntheticTokenizer(),
            detector=_SyntheticLanguageDetector(),
        )
        self.assertEqual(result["sft_rows"], [])
        self.assertEqual(result["report"]["counts"]["teacher_response_policy_rejected"], 1)
        self.assertEqual(result["report"]["response_policy_rejects"], {"refusal_or_safety_boilerplate": 1})

    def test_near_miss_candidate_is_checked_standalone_and_counted(self):
        constraint = {"type": "keywords:existence", "kwargs": {"keywords": ["willow"]}, "instruction": "Use willow."}
        result = verify(
            [{"id": "candidate", "system": "Write in English.", "user": "Describe a garden.", "constraints": [constraint]}],
            [{"id": "candidate", "response": "The willow rests."}],
            [{"key": "near-miss-only", "prompt": "The topic rests."}],
            _SyntheticTokenizer(),
            detector=_SyntheticLanguageDetector(),
        )
        self.assertEqual(len(result["dpo_rows"]), 1)
        self.assertIn("candidate_normalized_exact", result["report"]["near_miss_decontam_rejects"])

    def test_teacher_pass_and_exact_one_length_matched_near_miss(self):
        prompt = "Describe a calm reading corner for a neighbor. Include the exact word 'willow' somewhere in your answer."
        constraint = {
            "type": "keywords:existence",
            "kwargs": {"keywords": ["willow"]},
            "instruction": "Use willow.",
        }
        chosen = "A willow shelter gives neighbors a calm place to read."
        edits = targeted_edits(prompt, chosen, constraint)
        self.assertTrue(any(candidate == "A topic shelter gives neighbors a calm place to read." for candidate in edits))
        records = [{"key": "unrelated", "prompt": "Across the frozen valley, distant mountains hold the evening light."}]
        result = verify(
            [{"id": "x1", "system": "Write in English.", "user": prompt, "constraints": [constraint]}],
            [{"id": "x1", "response": chosen}],
            records,
            _SyntheticTokenizer(),
        )
        self.assertEqual(len(result["sft_rows"]), 1)
        self.assertEqual(len(result["dpo_rows"]), 1)
        pair = result["dpo_rows"][0]
        self.assertEqual(sum(not score for score in pair["rejected_scores"]), 1)
        self.assertLessEqual(pair["length_delta"], 0.15)
        self.assertEqual(pair["length_basis"], "pinned Tensor64 student tokenizer tokens; relative delta <= 0.15")
        self.assertEqual(pair["messages"][0], {"role": "system", "content": "Write in English."})
        self.assertEqual(result["sft_rows"][0]["constraints"], [constraint])

    def test_post_generation_checks_combined_context_across_fields(self):
        constraint = {"type": "keywords:existence", "kwargs": {"keywords": ["willow"]}, "instruction": "Use willow."}
        result = verify(
            [{"id": "cross", "system": "alpha beta gamma delta", "user": "epsilon zeta eta theta", "constraints": [constraint]}],
            [{"id": "cross", "response": "willow"}],
            [{"key": "joined", "prompt": "alpha beta gamma delta epsilon zeta eta theta"}],
            _SyntheticTokenizer(),
        )
        self.assertEqual(result["report"]["counts"]["post_generation_decontam_rejected"], 1)
        self.assertIn("combined_shared_8gram", result["report"]["post_generation_decontam_rejects"])

    def test_teacher_response_hard_cap_uses_tokenizer_count(self):
        constraint = {"type": "keywords:existence", "kwargs": {"keywords": ["willow"]}, "instruction": "Use willow."}
        result = verify(
            [{"id": "cap", "system": "Write in English.", "user": "Describe a garden corner.", "max_new_tokens": 3, "constraints": [constraint]}],
            [{"id": "cap", "response": "A willow shelter gives neighbors a calm place to read."}],
            [{"key": "unrelated", "prompt": "A mountain path crosses a valley of snow."}],
            _SyntheticTokenizer(),
        )
        self.assertEqual(result["report"]["counts"]["teacher_response_over_token_limit"], 1)
        self.assertEqual(result["sft_rows"], [])


if __name__ == "__main__":
    unittest.main()
