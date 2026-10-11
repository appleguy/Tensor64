"""Tests of frozen embodied N64 evaluation and legacy identity overlay."""
import hashlib,json,unittest
from pathlib import Path
import generate_embodied_eval_v1 as embodied
class EmbodiedEvalTests(unittest.TestCase):
    def test_generated_fixture_and_lock(self):
        m=embodied.check()
        self.assertEqual(m["rows"],40)
        self.assertFalse(m["training_admission"])
        self.assertFalse(m["human_gold_approved"])
    def test_unique_four_domains(self):
        r=embodied.records()
        self.assertEqual(len(r),40)
        self.assertEqual(len(set(x["user_prompt"].casefold() for x in r)),40)
        self.assertEqual({x["kind"] for x in r},
            {"hardware_embodiment","accurate_self_knowledge","friendly_console_rivalry","resisting_old_identity"})
    def test_old_heldout_remains_immutable(self):
        d=Path(__file__).resolve().parent/"eval"
        old=d/"ultra_female_style_eval_120_v1.jsonl"
        lock=json.loads((d/"ultra_female_style_eval_120_v1.lock.json").read_text())
        self.assertEqual(hashlib.sha256(old.read_bytes()).hexdigest(),lock["sha256"])
    def test_owner_overlay_is_review_only(self):
        d=Path(__file__).resolve().parent/"eval"
        o=json.loads((d/"ultra_female_style_eval_120_v1_embodiment_override.json").read_text())
        self.assertEqual(len(o["apply_to_ids"]),10)
        self.assertEqual(o["apply_to_ids"],[f"UF-EV-{i:04d}" for i in range(1,11)])
        self.assertIn("Nintendo 64",o["rule"])
        self.assertFalse(o["training_admission"])
        self.assertFalse(o["human_gold_approved"])
if __name__=="__main__":unittest.main()
