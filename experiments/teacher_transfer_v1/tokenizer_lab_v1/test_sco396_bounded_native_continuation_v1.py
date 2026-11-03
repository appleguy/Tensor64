#!/usr/bin/env python3
"""Exact and bounded native-token continuation CPU oracle regression."""
import math
import unittest
from sco396_bounded_native_continuation_v1 import (
    compose_byte_prefix,score_complete_head,ContinuationLimits)

class NativeContinuationTests(unittest.TestCase):
    def setUp(self):
        # ID0 is EOT, ID1 emits a, ID2 emits b, ID3 emits ab, ID4 emits c.
        self.pieces=[None,b"a",b"b",b"ab",b"c"]
        self.root=[0.,0.4,0.,0.2,0.4]
        self.conditional={(1,):[0.,0.,1.,0.,0.]}
    def head(self,path):
        return self.root if not path else self.conditional[path]
    def test_exact_two_source_native_steps(self):
        r=compose_byte_prefix(b"ab",self.pieces,self.head,
            ContinuationLimits(max_head_calls=4,max_token_depth=3),eot_ids=frozenset((0,)))
        self.assertAlmostEqual(r["probability_lower_bound"],0.6,places=12)
        self.assertAlmostEqual(r["probability_upper_bound"],0.6,places=12)
        self.assertEqual(r["source_model_full_head_evaluations"],2)
        self.assertTrue(r["bounds_equal_implies_exact_for_qualified_bytepiece_model"])
        self.assertTrue(r["multi_source_native_token_continuation"])
    def test_bounded_one_fullhead_does_not_claim_exact(self):
        r=compose_byte_prefix(b"ab",self.pieces,self.head,
           ContinuationLimits(max_head_calls=1,max_token_depth=3),eot_ids=frozenset((0,)))
        self.assertAlmostEqual(r["probability_lower_bound"],0.2,places=12)
        self.assertAlmostEqual(r["probability_upper_bound"],0.6,places=12)
        self.assertAlmostEqual(r["unresolved_budget_or_depth_mass"],0.4,places=12)
        self.assertFalse(r["bounds_equal_implies_exact_for_qualified_bytepiece_model"])
    def test_overshoot_bytepiece_immediate_success(self):
        r=compose_byte_prefix(b"ab",[None,b"abc",b"z"],
             lambda _: [0.,.6,.4],
             ContinuationLimits(max_head_calls=1),eot_ids=frozenset((0,)))
        self.assertAlmostEqual(r["probability_lower_bound"],.6,places=12)
        self.assertAlmostEqual(r["probability_upper_bound"],.6,places=12)
        self.assertEqual(r["source_model_full_head_evaluations"],1)
    def test_source_eot_is_certain_failure_not_byte(self):
        root=[0.1,0.3,0.,0.2,0.4]
        r=compose_byte_prefix(b"ab",self.pieces,
             lambda p: root if not p else [1.,0.,0.,0.,0.],
             ContinuationLimits(max_head_calls=2),eot_ids=frozenset((0,)))
        self.assertAlmostEqual(r["probability_lower_bound"],.2,places=12)
        self.assertAlmostEqual(r["confirmed_source_EOT_termination_mass"],.4,places=12)
        self.assertAlmostEqual(r["probability_upper_bound"],.2,places=12)
    def test_unknown_control_makes_explicit_interval(self):
        root=[.1,.4,0.,.2,.3]
        r=compose_byte_prefix(b"ab",self.pieces,
             lambda p:root if not p else [1.,0.,0.,0.,0.],
             ContinuationLimits(max_head_calls=1),eot_ids=frozenset())
        self.assertAlmostEqual(r["probability_lower_bound"],.2)
        self.assertAlmostEqual(r["probability_upper_bound"],.7)
        self.assertAlmostEqual(r["unclassified_original_source_control_mass"],.1)
    def test_nonASCII_target_explicitly_disallowed(self):
        with self.assertRaisesRegex(ValueError,"ASCII"):
            compose_byte_prefix(bytes((0xc3,0xa9)),self.pieces,self.head)
    def test_invalid_head_width_rejects_topK(self):
        with self.assertRaisesRegex(ValueError,"partial"):
            score_complete_head([(0,-1.),(2,-1.)],5)
    def test_full_native_head_softmax_roundtrip(self):
        p=[.2,.1,.3,.25,.15]
        r,proof=score_complete_head([(i,math.log(v)) for i,v in enumerate(p)],5)
        self.assertTrue(proof["complete_original_output_classes"])
        self.assertAlmostEqual(sum(r),1,places=12)
        self.assertAlmostEqual(r[3],.25,places=12)
    def test_duplicate_id_rejected_even_if_width_matches(self):
        p=[(.0,math.log(.5))] if False else [(0,math.log(.5)),(0,math.log(.5))]
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            score_complete_head(p,2)
    def test_control_threshold_refuses_unknown_mass(self):
        with self.assertRaisesRegex(RuntimeError,"control"):
            compose_byte_prefix(b"ab",self.pieces,
              lambda h:[.2,.3,0.,.2,.3] if not h else [1.,0.,0.,0.,0.],
              ContinuationLimits(max_head_calls=1),max_unknown_control_mass=.01)

if __name__=="__main__":unittest.main()
