"""Synthetic CPU-only strict prefix ambiguity tests for full source token logits."""
from __future__ import annotations
import unittest
from experiments.teacher_transfer_v1 import sco301_real_continuation_mass_v1 as m

class PrefixCategoryTests(unittest.TestCase):
    def test_token_shorter_than_student_piece_needs_future_teacher(self):
        original={"model":{"type":"BPE","vocab":{"a":0,"ab":1,"abc":2,"b":3}},
                  "added_tokens":[]}
        student={"model":{"type":"BPE","vocab":{
                  "<|endoftext|>":0,"<|pad|>":1,"a":2,"ab":3,"abc":4,"b":5}},
                  "added_tokens":[{"id":0,"content":"<|endoftext|>"},
                                  {"id":1,"content":"<|pad|>"}]}
        flags,special=m.source_token_categories(original,student,[2,3,4,5])
        self.assertEqual(special,{})
        self.assertEqual(flags["strict_student_prefix"].tolist(),[True,True,False,False])
        self.assertEqual(flags["teacher_piece_equal_assigned_student"].tolist(),[True]*4)
        self.assertEqual(flags["teacher_piece_longer_than_assigned_student"].tolist(),[False]*4)
    def test_long_teacher_piece_maps_to_shorter_student_piece(self):
        original={"model":{"type":"BPE","vocab":{"a":0,"ab":1,"abc":2,"b":3}},
                  "added_tokens":[]}
        student={"model":{"type":"BPE","vocab":{
                  "<|endoftext|>":0,"<|pad|>":1,"a":2,"ab":3,"b":5,"c":6}},
                  "added_tokens":[{"id":0,"content":"<|endoftext|>"},
                                  {"id":1,"content":"<|pad|>"}]}
        flags,_=m.source_token_categories(original,student,[2,3,3,5])
        self.assertTrue(flags["teacher_piece_longer_than_assigned_student"][2])
        self.assertFalse(flags["teacher_piece_equal_assigned_student"][2])
    def test_nonprefix_mapping_refused(self):
        original={"model":{"type":"BPE","vocab":{"a":0}},"added_tokens":[]}
        student={"model":{"type":"BPE","vocab":{
                  "<|endoftext|>":0,"<|pad|>":1,"a":2}},"added_tokens":[
                  {"id":0,"content":"<|endoftext|>"},{"id":1,"content":"<|pad|>"}]}
        with self.assertRaisesRegex(ValueError,"differs from pinned"):
            m.source_token_categories(original,student,[0])
    def test_percentile_and_threshold_summary(self):
        q=m.summarize([0,0,0,.1])
        self.assertEqual(q["count_above_0_005"],1)
        self.assertAlmostEqual(q["mean"],.025)
if __name__=="__main__":unittest.main()
