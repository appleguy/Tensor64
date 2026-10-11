"""Unit tests for CPU-only, tokenizer-exact N64 output latency audit."""
from __future__ import annotations
import json, tempfile, unittest
from pathlib import Path
import analyze_response_latency as audit

class FakeEncoding:
    def __init__(self,ids):self.ids=ids
class FakeTokenizer:
    def encode(self,text,add_special_tokens=False):
        if add_special_tokens: raise AssertionError("unexpected BOS/EOS")
        return FakeEncoding(list(range(len(text.split()))))
    def get_vocab_size(self):return 4096
class OutputBudgetTests(unittest.TestCase):
    def test_percentile_nearest_rank(self):
        self.assertEqual(audit.percentile([9,1,7,3],.90),7)
        self.assertIsNone(audit.percentile([],.90))
    def test_tokenizer_exact_and_decode_only(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp=Path(folder)
            (tmp/"tokenizer.json").write_text('{"fake":"tokenizer"}')
            p=tmp/"pilot.jsonl"
            records=[
                {"id":"UF-T-01","style_lane":"identity_callback","turns":[{"role":"user","content":"Hi"},{"role":"assistant","content":"I am Ultra"}]},
                {"id":"UF-T-02","style_lane":"technical_general_help","turns":[{"role":"user","content":"Help"},{"role":"assistant","content":"The N64 runs this game right now"}]}
            ]
            p.write_text("".join(json.dumps(x)+"\n" for x in records))
            v=audit.analyze(p,tmp/"tokenizer.json",FakeTokenizer())
            self.assertEqual(v["summary"]["records"],2)
            self.assertEqual(v["summary"]["assistant_turns"],2)
            self.assertEqual([t["tokens"] for t in v["turns"]],[3,7])
            self.assertEqual(v["summary"]["median_tokens"],5)
            self.assertEqual(v["summary"]["decode_only_median_seconds_at_1_5_tok_s"],round(5/1.5,2))
            self.assertEqual(v["turns"][0]["seconds_at_1_5_tok_s"],2.)
            self.assertFalse(v["training_admission"])
            self.assertEqual(v["rate_status"],"OWNER_GOAL_NOT_MEASURED_PHYSICAL_HARDWARE")
    def test_frozen_source_inputs_remain_byte_identical(self):
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            t=Path(folder)
            a=t/"pilot";b=t/"tokenizer"
            a.write_text(json.dumps({"id":"a","style_lane":"cute_social","turns":[{"role":"user","content":"hey"},{"role":"assistant","content":"Hi there"}]})+"\n")
            b.write_text("{}")
            before=[hashlib.sha256(p.read_bytes()).hexdigest() for p in [a,b]]
            audit.analyze(a,b,FakeTokenizer())
            self.assertEqual(before,[hashlib.sha256(p.read_bytes()).hexdigest() for p in [a,b]])
if __name__=="__main__":unittest.main()
