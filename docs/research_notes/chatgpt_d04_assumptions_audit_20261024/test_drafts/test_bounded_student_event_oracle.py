#!/usr/bin/env python3
"""Read-only Tensor64 8K student-token oracle on finite synthetic teacher trees.

All data are constructed; this is not an algorithm for scaling real teacher
inference to huge branching trees. Unfinished branches contribute UNKNOWN mass,
not a made-up canonically-tokenized first piece. No model weights, GPU or data.
"""
from __future__ import annotations

import math
import unittest
from collections import defaultdict
from dataclasses import dataclass

from test_p1_identifiability_frozen8k import (
    TOK, SHA256, first_student_id, tree_with_finite_first_logits,
    tree_with_p, total_variation, induced_first_student
)

@dataclass
class Certificate:
    horizon: int
    closed: dict[int,float]
    unresolved: float
    p1_tv_lower: float
    p1_tv_upper: float
    def mass_total(self):
        return sum(self.closed.values())+self.unresolved


def tv_interval(closed:dict[int,float], unresolved:float, approx:dict[int,float]):
    """Conservative but closed-form TV range for ANY normalized target distribution
    q_exact = closed + nonnegative remainder with sum(remainder) = unresolved.
    (Closed outcomes could only have come from EOS; unfinished emissions may remerge.)
    """
    assert all(x>=0.0 for x in closed.values())
    assert all(x>=0.0 for x in approx.values())
    assert -1e-12 <= unresolved <= 1.0+1e-12
    assert math.isclose(sum(closed.values())+unresolved,1.,abs_tol=1e-10)
    assert math.isclose(sum(approx.values()),1.,abs_tol=1e-10)

    # If any already-closed event exceeds the claimed P1 mass, that surplus
    # cannot be canceled by additional nonnegative future probability.
    lower = sum(max(v-approx.get(k,0.),0.) for k,v in closed.items())
    # An optimistic uncategorized unknown suffix could concentrate in a
    # novel ID. This is an upper bound even when that ID is unreachable.
    upper = 1.0 - sum(min(v,approx.get(k,0.)) for k,v in closed.items())
    return max(0.,lower), min(1.,upper)


def truncated_eos_oracle(tree,horizon:int,approx:dict[int,float]):
    """Consume <=horizon teacher token emissions INCLUDING EOS.

    Prefix token strings are not externally sourced. Model must normalize at
    every visited state; no partial-string student IDs may be counted as exact.
    """
    closed=defaultdict(float)
    active=[((),1.)]
    for step in range(horizon):
        nxt=[]
        for prefix,weight in active:
            if prefix not in tree:
                raise KeyError(f"teacher policy missing state {prefix!r}")
            choices=tree[prefix]
            assert all(0.<=p<=1. for tok,p in choices)
            assert math.isclose(sum(p for _,p in choices),1.,abs_tol=1e-12)
            for emission,p in choices:
                if weight*p==0:
                    continue
                if emission is None:
                    assert prefix, "empty-output EOS not mapped in this fixture"
                    closed[first_student_id("".join(prefix))] += weight*p
                else:
                    nxt.append((prefix+(emission,),weight*p))
        active=nxt
    remainder=sum(w for _,w in active)
    L,U=tv_interval(closed,remainder,approx)
    return Certificate(horizon,dict(closed),remainder,L,U)


class BoundedEOSOracle(unittest.TestCase):
    def test_unfinished_prefix_has_unknown_target(self):
        p1={first_student_id("a"):1.}
        tree=tree_with_p(1.)
        for horizon in (0,1,2):
            cert=truncated_eos_oracle(tree,horizon,p1)
            self.assertEqual(cert.closed,{})
            self.assertAlmostEqual(cert.unresolved,1.)
            self.assertAlmostEqual(cert.p1_tv_lower,0.)
            self.assertAlmostEqual(cert.p1_tv_upper,1.)
        at_eos=truncated_eos_oracle(tree,3,p1)
        self.assertAlmostEqual(at_eos.unresolved,0.)
        self.assertEqual(at_eos.closed,{first_student_id("ab"):1.})
        self.assertAlmostEqual(at_eos.p1_tv_lower,1.)
        self.assertAlmostEqual(at_eos.p1_tv_upper,1.)

    def test_finite_logits_bounds_converge_for_both_teacher_continuations(self):
        eps=.01
        a,b=first_student_id("a"),first_student_id("b")
        p1={a:1-eps,b:eps}
        for pb in (0.,1.):
            tree=tree_with_finite_first_logits(pb,eps)
            exact=induced_first_student(tree)
            actual=total_variation(p1,exact)
            previous_lower,previous_upper=0.,1.
            for horizon in range(0,4):
                c=truncated_eos_oracle(tree,horizon,p1)
                self.assertAlmostEqual(c.mass_total(),1.)
                self.assertLessEqual(c.p1_tv_lower-1e-12,actual)
                self.assertLessEqual(actual,c.p1_tv_upper+1e-12)
                self.assertGreaterEqual(c.p1_tv_lower+1e-12,previous_lower)
                self.assertLessEqual(c.p1_tv_upper,previous_upper+1e-12)
                previous_lower,previous_upper=c.p1_tv_lower,c.p1_tv_upper
            self.assertAlmostEqual(c.unresolved,0.)
            self.assertAlmostEqual(c.p1_tv_lower,actual)
            self.assertAlmostEqual(c.p1_tv_upper,actual)
            self.assertAlmostEqual(actual,0.99*pb)

    def test_grid_interval_coverage_11_by_4(self):
        for eps in (.01,.1,.3,.49):
            a,b=first_student_id("a"),first_student_id("b")
            p1={a:1-eps,b:eps}
            for j in range(11):
                p=j/10
                t=tree_with_finite_first_logits(p,eps)
                exact=induced_first_student(t)
                dist=total_variation(p1,exact)
                for h in range(4):
                    c=truncated_eos_oracle(t,h,p1)
                    self.assertTrue(c.p1_tv_lower-1e-10<=dist<=c.p1_tv_upper+1e-10)
                self.assertAlmostEqual(dist,(1-eps)*p)

    def test_right_extension_can_change_first_token_so_partial_string_is_not_exact(self):
        # At teacher prefix "a", the student first token is a, but after b it
        # is ab: a partial canonicalized prefix is NOT a certified event.
        self.assertNotEqual(first_student_id("a"),first_student_id("ab"))
        p1={first_student_id("a"):1.}
        c=truncated_eos_oracle(tree_with_p(1.),1,p1)
        self.assertEqual(c.closed,{})
        self.assertAlmostEqual(c.unresolved,1.)

    def test_shared_student_end_is_not_necessary_for_exact_probability(self):
        # Teacher has a SINGLE text token "aa" then EOS, with token end byte 2.
        # Actual student 8K tokenizer has tokens "a","a" at byte ends 1,2.
        # No teacher end exists at student boundary 1, but after teacher
        # emits its sole token the correct first-student-token event is known.
        student_ends={1,2}
        teacher_ends={2}
        self.assertNotEqual(student_ends,teacher_ends)
        self.assertNotEqual(student_ends & teacher_ends,student_ends)
        self.assertEqual(TOK.encode("aa",add_special_tokens=False).ids,
                         [first_student_id("a"),first_student_id("a")])
        tree={(): (("aa",1.),), ("aa",): ((None,1.),)}
        p1={first_student_id("a"):1.}
        cert=truncated_eos_oracle(tree,2,p1)
        self.assertEqual(cert.closed,p1)
        self.assertAlmostEqual(cert.unresolved,0.)
        self.assertAlmostEqual(cert.p1_tv_upper,0.)

    def test_truncated_bound_retains_never_terminated_mass(self):
        # One branch never finishes within the requested oracle horizon.
        # It remains unknown, not excluded or spuriously mapped to the first
        # student token of the partial prefix.
        a,b=first_student_id("a"),first_student_id("b")
        tree={(): (("a",.6),("b",.4)), ("a",): ((None,1.),),
              ("b",): (("b",1.),),("b","b"): ((None,1.),)}
        cert=truncated_eos_oracle(tree,2,{a:.6,b:.4})
        self.assertAlmostEqual(cert.unresolved,.4)
        self.assertAlmostEqual(cert.closed[a],.6)
        self.assertAlmostEqual(cert.p1_tv_lower,0.)
        self.assertAlmostEqual(cert.p1_tv_upper,.4)
        exact=induced_first_student(tree)
        self.assertLessEqual(total_variation({a:.6,b:.4},exact),cert.p1_tv_upper+1e-12)


if __name__=="__main__":
    import json
    import sys
    s=unittest.defaultTestLoader.loadTestsFromTestCase(BoundedEOSOracle)
    r=unittest.TextTestRunner(verbosity=2).run(s)
    if r.wasSuccessful():
        a,b=first_student_id("a"),first_student_id("b")
        approx={a:.99,b:.01}
        summary={"student_tokenizer_sha256":SHA256,"synthetic_finite_first_logits":
                 {"a":.99,"b":.01},
                 "p_ab_0":[vars(truncated_eos_oracle(
                   tree_with_finite_first_logits(0,.01),h,approx)) for h in range(4)],
                 "p_ab_1":[vars(truncated_eos_oracle(
                   tree_with_finite_first_logits(1,.01),h,approx)) for h in range(4)],
                 "note":"Finite synthetic teacher trees only. This DOES NOT measure real model KD error."}
        print("ORACLE_CERTIFICATE_JSON="+json.dumps(summary,sort_keys=True))
    sys.exit(0 if r.wasSuccessful() else 1)
