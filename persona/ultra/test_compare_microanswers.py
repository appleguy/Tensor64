"""Tests for create-only, non-training microanswer comparison."""
import hashlib, json, tempfile, unittest
from pathlib import Path
import compare_microanswers as m
class FakeEncoding:
    def __init__(self,n):self.ids=list(range(n))
class FakeTokenizer:
    def encode(self,text,add_special_tokens=False):
        if add_special_tokens:raise ValueError("unexpected specials")
        return FakeEncoding(len(text.split()))
class MicroAnswerTests(unittest.TestCase):
    def _files(self,root):
        pilot=root/"pilot.jsonl";tok=root/"tok.json";proposals=root/"draft.json"
        a=[{"id":"S001","style_lane":"identity_callback","turns":[
            {"role":"user","content":"Who are you?"},{"role":"assistant","content":"I am the wonderful Nintendo 64 herself"}]},
           {"id":"S002","style_lane":"technical_general_help","turns":[
            {"role":"user","content":"What is RAM?"},{"role":"assistant","content":"My RAM stores information for the game while it runs"}]}]
        pilot.write_text("".join(json.dumps(x)+"\n" for x in a))
        tok.write_text("{}")
        p={"source_pilot_sha256":hashlib.sha256(pilot.read_bytes()).hexdigest(),
           "proposals":[{"id":"S001","assistant_index":0,"proposed_short_answer":"I'm the N64!",
                         "review_status":"DRAFT_NOT_REVIEWED"}]}
        proposals.write_text(json.dumps(p))
        return pilot,tok,proposals
    def test_shrink_and_no_training_admission(self):
        with tempfile.TemporaryDirectory() as d:
            a,b,c=self._files(Path(d))
            before=(a.read_bytes(),b.read_bytes(),c.read_bytes())
            v=m.run(a,c,b,FakeTokenizer())
            self.assertEqual(v["count"],1)
            self.assertGreater(v["comparisons"][0]["saved_tokens"],0)
            self.assertFalse(v["training_admission"])
            self.assertEqual(v["style_and_fact_quality"],"NOT_MEASURED_REQUIRE_HUMAN_REVIEW")
            self.assertEqual(before,(a.read_bytes(),b.read_bytes(),c.read_bytes()))
    def test_mismatched_immutable_source_fails(self):
        with tempfile.TemporaryDirectory() as d:
            a,b,c=self._files(Path(d))
            a.write_text(a.read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"pilot SHA"):
                m.run(a,c,b,FakeTokenizer())
    def test_duplicate_proposals_fail(self):
        with tempfile.TemporaryDirectory() as d:
            a,b,c=self._files(Path(d))
            p=json.loads(c.read_text());p["proposals"].append(dict(p["proposals"][0]))
            c.write_text(json.dumps(p))
            with self.assertRaisesRegex(ValueError,"duplicate"):
                m.run(a,c,b,FakeTokenizer())
    def test_cannot_pretend_human_review(self):
        with tempfile.TemporaryDirectory() as d:
            a,b,c=self._files(Path(d))
            p=json.loads(c.read_text());p["proposals"][0]["review_status"]="APPROVED"
            c.write_text(json.dumps(p))
            with self.assertRaisesRegex(ValueError,"unreviewed"):
                m.run(a,c,b,FakeTokenizer())
if __name__=="__main__":unittest.main()
