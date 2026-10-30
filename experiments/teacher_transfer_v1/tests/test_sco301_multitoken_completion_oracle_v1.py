"""Standalone bounded exact teacher-token continuation test fixtures.
Tests are not learned-model quality, GPU training, or model forward.
"""
from __future__ import annotations
import unittest
from experiments.teacher_transfer_v1 import sco301_multitoken_completion_oracle_v1 as m

def B(i,p,raw=None,eos=False):
    return m.TeacherBranch(i,p,raw,eos)

class MultitokenCompletionTests(unittest.TestCase):
    @staticmethod
    def oracle():
        branch={
            (): [B(0,.20,b"abc"),B(1,.30,b"ab"),B(2,.25,b"a"),B(3,.20,b"x"),B(4,.05,None,True)],
            (1,):[B(10,.6,b"c"),B(11,.4,b"d")],
            (2,):[B(12,.5,b"bc"),B(13,.3,b"b"),B(14,.2,b"x")],
            (2,13):[B(15,.9,b"c"),B(16,.1,b"e")],
        }
        def f(history):return branch[history]
        return f
    def test_exact_three_hop_prefix_probability(self):
        f=self.oracle()
        r=m.complete_byte_prefix(b"abc",f,max_teacher_hops=5)
        expected=.2+.3*.6+.25*.5+.25*.3*.9
        self.assertAlmostEqual(expected,.5725)
        self.assertTrue(r.exact)
        self.assertAlmostEqual(r.lower,expected)
        self.assertAlmostEqual(r.upper,expected)
        self.assertAlmostEqual(r.proven_failure,1-expected)
        self.assertEqual(r.teacher_queries,4)
        self.assertLess(m.naive_one_hop_prefix_mass(b"abc",f(())),expected)
    def test_depth_limit_produces_calibrated_interval(self):
        r=m.complete_byte_prefix(b"abc",self.oracle(),max_teacher_hops=1)
        self.assertAlmostEqual(r.lower,.2)
        self.assertAlmostEqual(r.upper,.75)
        self.assertTrue(r.reached_max_depth)
        self.assertFalse(r.exact)
        self.assertLessEqual(r.lower,.5725)
        self.assertGreaterEqual(r.upper,.5725)
    def test_two_hops_bounds_include_known_true_mass(self):
        r=m.complete_byte_prefix(b"abc",self.oracle(),max_teacher_hops=2)
        self.assertAlmostEqual(r.lower,.505)
        self.assertAlmostEqual(r.upper,.58)
        self.assertGreaterEqual(r.upper,.5725)
    def test_query_budget_fail_closed(self):
        r=m.complete_byte_prefix(b"abc",self.oracle(),max_teacher_queries=1)
        self.assertAlmostEqual(r.lower,.2)
        self.assertAlmostEqual(r.upper,.75)
        self.assertTrue(r.hit_query_budget)
    def test_beam_pruning_honestly_reports_missing_mass(self):
        r=m.complete_byte_prefix(b"abc",self.oracle(),top_branches=2)
        self.assertLessEqual(r.lower,.5725)
        self.assertGreaterEqual(r.upper,.5725)
        self.assertGreater(r.pruned_branch_mass,0)
        self.assertFalse(r.exact)
    def test_real_bytes_split_inside_utf8_character(self):
        def f(h):
            if h==():
                return [B(1,.5,b"\xc3"),B(2,.25,b"\xc3\xa9"),B(3,.25,b"x")]
            if h==(1,):return [B(4,1.,b"\xa9")]
            raise AssertionError("unexpected teacher continuation")
        r=m.complete_byte_prefix("é".encode("utf-8"),f)
        self.assertTrue(r.exact)
        self.assertAlmostEqual(r.lower,.75)
    def test_nontext_native_special_is_unresolved_not_false_zero(self):
        def f(h):
            return [B(1,.4,b"a"),B(2,.2,None),B(3,.4,b"x")]
        r=m.complete_byte_prefix(b"a",f)
        self.assertAlmostEqual(r.lower,.4)
        self.assertAlmostEqual(r.upper,.6)
        self.assertAlmostEqual(r.unresolved,.2)
    def test_prefix_event_probabilities_overlap_and_do_not_normalize(self):
        def f(h):
            if not h:return [B(1,.7,b"ab"),B(2,.3,b"a")]
            if h==(2,):return [B(3,1.,b"b")]
            raise AssertionError("unreachable")
        a,b,sum_probs=m.prefix_cylinders_not_normalized(f)
        self.assertTrue(a.exact and b.exact)
        self.assertAlmostEqual(a.lower,1)
        self.assertAlmostEqual(b.lower,1)
        self.assertAlmostEqual(sum_probs,2)
    def test_history_is_token_sequence_not_just_decoded_bytes(self):
        def f(h):
            if not h:return [B(1,.5,b"ab"),B(2,.5,b"a")]
            if h==(1,):return [B(3,.9,b"c"),B(4,.1,b"x")]
            if h==(2,):return [B(5,.5,b"bc"),B(6,.5,b"x")]
            raise AssertionError
        r=m.complete_byte_prefix(b"abc",f)
        self.assertAlmostEqual(r.lower,.5*.9+.5*.5)
        self.assertEqual(r.teacher_queries,3)
    def test_bad_oracle_distribution_refused(self):
        def f(_):return [B(1,.6,b"a"),B(2,.3,b"b")]
        with self.assertRaisesRegex(ValueError,"sum to one"):
            m.complete_byte_prefix(b"a",f)
    def test_zero_byte_loop_refused(self):
        with self.assertRaisesRegex(ValueError,"zero-byte"):
            m.complete_byte_prefix(b"a",lambda h:[B(1,1.,b"")])
    def test_invalid_probabilities_refused(self):
        with self.assertRaisesRegex(ValueError,"negative/nonfinite"):
            m.complete_byte_prefix(b"a",lambda h:[B(1,-.2,b"a"),B(2,1.2,b"b")])
if __name__=="__main__":unittest.main()
