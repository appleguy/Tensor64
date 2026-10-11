"""Adversarial, no-training tests for owner precision override comparisons."""
from __future__ import annotations
import json,tempfile,unittest
from pathlib import Path
import audit_owner_precision_overrides as r

class FakeEncoding:
    def __init__(self,text):self.ids=list(range(len(text.split())))
class FakeTokenizer:
    def encode(self,text,add_special_tokens=False):
        if add_special_tokens:raise AssertionError("unexpected added special tokens")
        return FakeEncoding(text)

class OverrideTests(unittest.TestCase):
    def test_live_immutable_snapshots_and_multiturn(self):
        out=r.audit(tokenizer=FakeTokenizer())
        self.assertEqual(out["record_count"],3)
        self.assertFalse(out["human_approved"])
        self.assertFalse(out["training_admission"])
        self.assertIn("PENDING",out["quality_judgment"])
        self.assertEqual([x["id"] for x in out["records"]],
            ["UF-SS-00-059","UF-SS-00-075","UF-SS-00-090"])
        later=next(x for x in out["records"] if x["id"]=="UF-SS-00-090")
        self.assertEqual(later["assistant_index"],1)
        self.assertEqual(later["source_type"],"original_followup")
    def test_unrelated_sft_change_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/"sft.jsonl"
            base.write_bytes(r.BASE.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError,"SFT baseline hash"):
                r.audit(base=base,tokenizer=FakeTokenizer())
    def test_compact_v4_change_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            v4=Path(tmp)/"v4.json"
            v4.write_bytes(r.V4.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError,"compact baseline hash"):
                r.audit(v4=v4,tokenizer=FakeTokenizer())
    def test_duplicate_override_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ov=Path(tmp)/"overrides.json"
            data=json.loads(r.OVERRIDE.read_text())
            data["corrections"].append(dict(data["corrections"][0]))
            ov.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"duplicate"):
                r.audit(override=ov,tokenizer=FakeTokenizer())
    def test_ambiguous_consent_does_not_add_flirt(self):
        data=json.loads(r.OVERRIDE.read_text())
        c=next(x for x in data["corrections"] if x["id"]=="UF-SS-00-090")
        self.assertEqual(c["assistant_index"],1)
        self.assertNotIn("flirt",c["proposed"].lower())
        self.assertFalse(data["training_admission"])
        self.assertFalse(data["human_approved"])
if __name__=="__main__":unittest.main()
