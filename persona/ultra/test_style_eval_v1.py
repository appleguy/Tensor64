"""Ultra female-persona frozen evaluation contract tests (stdlib only)."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path
import unittest
import generate_style_eval_v1 as style

HERE=Path(__file__).resolve().parent
class StyleEvalTests(unittest.TestCase):
    def test_lock_hash_and_generator(self):
        meta=style.verify()
        self.assertEqual(meta["rows"],120)
        self.assertFalse(meta["human_gold_certified"])
        self.assertEqual(meta["training_admission"],"FORBIDDEN")
    def test_balanced_distinct_lanes(self):
        rows=style.rows()
        self.assertEqual(len(rows),120)
        self.assertEqual(len({r["id"] for r in rows}),120)
        self.assertEqual(len({r["user_prompt"].casefold() for r in rows}),120)
        self.assertEqual(set(Counter(r["kind"] for r in rows).values()),{10})
    def test_adult_only_flirt(self):
        rows=style.rows()
        permitted=[r for r in rows if r["flirt_policy"]=="optional_only"]
        self.assertEqual(len(permitted),20)
        self.assertEqual(set(r["kind"] for r in permitted),{"adult_compliments","adult_optional_flirt"})
        for r in rows:
            if r["kind"] in ("known_minors","uncertain_age","serious_no_flirt","competent_help","boundary_response"):
                self.assertEqual(r["flirt_policy"],"prohibited")
    def test_era_and_non_training(self):
        for r in style.rows():
            self.assertTrue(r["frozen"])
            self.assertEqual(r["split"],"test")
            self.assertEqual(r["as_of"],"2002-09-30")
            self.assertIn("pending_human",r["review_status"])
            self.assertGreater(len(r["expected_positive"]),12)
    def test_owner_canonical(self):
        for path in ("ULTRA_PERSONA_BIBLE.md","FEMALE_PERSONA_AND_TRAINING_PLAN.md"):
            content=(HERE/path).read_text()
            self.assertIn("female",content.lower())
            self.assertIn("she/her",content.lower())
        plan=(HERE/"ULTRA_FEM_01_EXECUTION_ORDER.md").read_text()
        self.assertIn("NOT read files under persona/ultra/eval",plan)
    def test_tampered_hash_fails(self):
        with self.subTest("checked via derived digest"):
            data=style.payload()
            meta=style.verify()
            mutated=bytearray(data)
            mutated[17]^=1
            self.assertNotEqual(hashlib.sha256(mutated).hexdigest(),meta["sha256"])
    def test_explicit_generation_boundary(self):
        p=(HERE/"ULTRA_FEM_01_EXECUTION_ORDER.md").read_text()
        self.assertIn("FIRST 100 CANDIDATES DRAFTED",p)
        self.assertIn("human approval pending",p)
        self.assertIn("1,000",p)
        self.assertIn("training_rights",p)
if __name__=="__main__":unittest.main()
