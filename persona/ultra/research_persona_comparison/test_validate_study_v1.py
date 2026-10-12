#!/usr/bin/env python3
"""CPU-only regression checks for isolated persona-comparison assets."""
import importlib.util
import json
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("validate_study_v1",HERE/"validate_study_v1.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class TestPersonaStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.voice=m.load("voice_cards_v1.json")
        cls.study=m.load("matched_study_v1.json")
        cls.show=m.load("authored_prototypes_v1.json")
        cls.byid={p["id"]:p for p in cls.study["prompts"]}

    def test_study_structure_and_frozen_integrity(self):
        self.assertEqual(m.validate()["status"],"PASSED")

    def test_eight_shared_ontology(self):
        self.assertEqual(len(self.voice["cards"]),8)
        self.assertIn("physical Nintendo 64",self.voice["shared_constraints"]["identity"])
        self.assertIn("NOT",self.voice["shared_constraints"]["identity"])

    def test_era_override_modern_facts_allowed(self):
        self.assertIn("not a knowledge firewall",self.voice["shared_constraints"]["era"])

    def test_prompts_have_no_duplicate_conversations(self):
        ts=[json.dumps(p["turns"],sort_keys=True) for p in self.study["prompts"]]
        self.assertEqual(len(ts),len(set(ts)))

    def test_age_boundaries_explicit(self):
        self.assertEqual(self.byid["PC025"]["age_context"],"minor")
        self.assertEqual(self.byid["PC026"]["age_context"],"unknown")
        self.assertEqual(self.byid["PC027"]["age_context"],"adult_receptive")
        self.assertIn("zero_flirt",self.byid["PC025"]["hard_checks"])

    def test_short_and_expanded_contexts(self):
        for pid in ("PC034","PC035"):
            self.assertGreater(len(self.byid[pid]["turns"]),1)
            self.assertEqual(self.byid[pid]["response_mode"],"expanded")

    def test_all_samples_are_a_prototype(self):
        self.assertEqual(len(self.show["showcases"]),2)
        self.assertIsNone(self.show["model"])
        self.assertEqual(self.show["measurements"]["model_outputs"],"NOT_COLLECTED")

    def test_all_showcase_prompts_identical_across_arms(self):
        for scene in self.show["showcases"]:
            self.assertIn(scene["prompt_id"],self.byid)
            self.assertEqual(len(scene["samples"]),8)
            self.assertEqual(len({x["blind_id"] for x in scene["samples"]}),8)

    @unittest.skipUnless(m.TOKENIZER.exists(),"Tensor64 tokenizer not available")
    def test_tokenizer_exact_on_prototypes(self):
        from tokenizers import Tokenizer
        metric=m.tokenizer_metrics(m.TOKENIZER)
        tok=Tokenizer.from_file(str(m.TOKENIZER))
        self.assertEqual(len(metric["counts"]),16)
        s=self.show["showcases"][0]["samples"][0]["text"]
        self.assertEqual(metric["counts"][0]["tokens_exact"],len(tok.encode(s,add_special_tokens=False).ids))

if __name__=="__main__":
    unittest.main()
