#!/usr/bin/env python3
"""Deterministic mask/EOS/document-boundary tests; never launch training."""
import tempfile
import unittest
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers
import compile_short_reasoning_reference_v1 as c


class TokenReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"tok.json"
        t=Tokenizer(models.WordLevel({"[UNK]":0,"Assistant":1,"User":2,":":3,
                                       "<|endoftext|>":4},unk_token="[UNK]"))
        t.pre_tokenizer=pre_tokenizers.Whitespace()
        t.save(str(self.path))
        self.tok=Tokenizer.from_file(str(self.path))
        self.eos=4

    def test_user_is_not_supervised_but_assistant_and_eos_are(self):
        msgs=[{"role":"user","content":"What is four?"},{"role":"assistant","content":"Four."}]
        ids,masks,details=c.serial_segments(msgs,self.tok,self.eos)
        self.assertEqual(len(ids),len(masks))
        self.assertEqual(ids[-1],self.eos)
        self.assertEqual(masks[-1],1)
        self.assertEqual(sum(masks[:details[0]["end"]]),0)
        self.assertEqual(sum(masks[details[1]["start"]:details[1]["content_start"]]),0)
        self.assertGreater(sum(masks[details[1]["content_start"]:details[1]["end"]]),0)

    def test_dialogue_maintains_two_assistant_targets(self):
        msgs=[{"role":"user","content":"Blue planet."},{"role":"assistant","content":"Blue."},
              {"role":"user","content":"Now green."},{"role":"assistant","content":"Green."}]
        ids,masks,details=c.serial_segments(msgs,self.tok,self.eos)
        self.assertEqual([m["role"] for m in details],["user","assistant","user","assistant"])
        self.assertEqual(sum(d["assistant_target_tokens"] for d in details)+1,sum(masks))

    def test_bad_role_and_empty_target_fail(self):
        with self.assertRaisesRegex(ValueError,"unsupported role"):
            c.serial_segments([{"role":"tool","content":"data"}],self.tok,self.eos)
        with self.assertRaisesRegex(ValueError,"empty content"):
            c.serial_segments([{"role":"assistant","content":""}],self.tok,self.eos)

    def test_context_limit_fails_closed(self):
        messages=[{"role":"user","content":" ".join(["long"]*300)},
                  {"role":"assistant","content":"answer"}]
        with self.assertRaisesRegex(ValueError,"exceeded"):
            c.serial_segments(messages,self.tok,self.eos)

    def test_compiled_stream_has_offsets_and_eos(self):
        row={"candidate_id":"row-1","candidate_sha256":"sha","source_group":"train-family",
             "fact_cluster":"fact","source_ids":["source"],"role":"train",
             "teacher_scoring_candidate":False,"native_teacher_cache_ready":False,
             "rationale_tokens":0,"extra_output_tokens":0,"final_answer_sha256":"hash",
             "messages":[{"role":"user","content":"Question?"},{"role":"assistant","content":"Answer."}]}
        binary,mask,spans=c.compile_arm([row],self.tok,self.eos)
        self.assertEqual(len(binary)//2,len(mask))
        self.assertEqual(len(mask),spans[0]["end"])
        self.assertGreater(spans[0]["supervised_tokens"],1)
        self.assertEqual(binary[-2:],self.eos.to_bytes(2,"little"))
        self.assertEqual(mask[-1],1)

    def test_forbid_admitted_teacher_cache(self):
        row={"candidate_id":"row-1","role":"train","teacher_scoring_candidate":True,
             "native_teacher_cache_ready":False}
        with self.assertRaisesRegex(ValueError,"admitted"):
            c.compile_arm([row],self.tok,self.eos)


if __name__=="__main__":
    unittest.main()
