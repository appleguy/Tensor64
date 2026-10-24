#!/usr/bin/env python3
"""Support-aware TV certificate for finite teacher trees; CPU reference only.

Only EOS paths count as complete student-text events. A frontier branch may be
restricted to the exact SET of possible first student IDs without computing
teacher conditional probabilities along that branch. All branches are toy
finite trees. Missing nodes / depth-limit return INCONCLUSIVE; never assume EOS.
"""
from __future__ import annotations

import itertools
import math
import sys
import unittest
from collections import defaultdict
from dataclasses import dataclass

from test_bounded_student_event_oracle import tv_interval, truncated_eos_oracle
from test_p1_identifiability_frozen8k import (
    SHA256, first_student_id, total_variation, tree_with_finite_first_logits,
    induced_first_student
)

class UnsupportedUnfinishedBranch(Exception):
    pass


def support_of_suffix(tree, prefix, *, max_depth=32, max_nodes=4096):
    """Find possible first STUDENT events over all positive-probability EOS
    completions. Failure to prove every path finite/known is NOT empty support.
    """
    counts=[0]
    def visit(state, depth):
        counts[0]+=1
        if counts[0]>max_nodes or depth>max_depth or state not in tree:
            raise UnsupportedUnfinishedBranch("unknown/unbounded continuation")
        paths=tree[state]
        if not math.isclose(sum(p for _,p in paths),1.,abs_tol=1e-12):
            raise ValueError("teacher transitions do not normalize")
        events=set()
        for sym,p in paths:
            if p<0:
                raise ValueError("negative mass")
            if p==0:
                continue
            if sym is None:
                if not state:
                    raise UnsupportedUnfinishedBranch("empty EOS no student first token")
                events.add(first_student_id("".join(state)))
            else:
                events.update(visit(state+(sym,),depth+1))
        return events
    possible=visit(prefix,0)
    if not possible:
        raise UnsupportedUnfinishedBranch("no reachable EOS")
    return frozenset(possible)


def eos_frontier(tree,horizon:int):
    """Return completed student events r_i and active (probability,prefix),
    without assigning the unfinished prefix any student ID."""
    closed=defaultdict(float)
    frontier=[(1.,())]
    for _ in range(horizon):
        following=[]
        for w,state in frontier:
            if state not in tree:
                raise UnsupportedUnfinishedBranch("missing tree state")
            paths=tree[state]
            if not math.isclose(sum(p for _,p in paths),1.,abs_tol=1e-12):
                raise ValueError("teacher distribution not normalized")
            for emitted,p in paths:
                if p<0:
                    raise ValueError("negative mass")
                if p==0:
                    continue
                if emitted is None:
                    if not state:
                        raise UnsupportedUnfinishedBranch("empty EOS event")
                    closed[first_student_id("".join(state))]+=w*p
                else:
                    following.append((w*p,state+(emitted,)))
        frontier=following
    if not math.isclose(sum(closed.values())+sum(w for w,_ in frontier),1,abs_tol=1e-12):
        raise AssertionError("mass leak")
    return dict(closed),frontier


def maxflow_to_deficits(branches, deficits):
    """Pure Python residual maxflow, fractional mass, branch->event supports.
    Flow equals maximal missing q mass that unfinished branches can match.
    """
    residual=defaultdict(dict)
    source=("source",)
    sink=("sink",)
    def edge(a,b,c):
        residual[a][b]=residual[a].get(b,0.)+c
        residual[b].setdefault(a,0.)
    total=sum(w for w,_ in branches)
    for j,(w,ev) in enumerate(branches):
        node=("branch",j)
        edge(source,node,w)
        for e in ev:
            if deficits.get(e,0)>1e-14:
                edge(node,("event",e),total)
    for e,cap in deficits.items():
        if cap>1e-14:
            edge(("event",e),sink,cap)
    out=0.
    while True:
        parents={source:None}
        todo=[source]
        for u in todo:
            for v,c in residual[u].items():
                if c>1e-12 and v not in parents:
                    parents[v]=u
                    todo.append(v)
            if sink in parents:
                break
        if sink not in parents:
            return out
        path=[]
        z=sink
        while z!=source:
            u=parents[z]
            path.append((u,z))
            z=u
        step=min(residual[u][v] for u,v in path)
        assert step>0
        for u,v in path:
            residual[u][v]-=step
            residual[v][u]=residual[v].get(u,0.)+step
        out+=step


@dataclass
class SupportCertificate:
    mass_completed:dict[int,float]
    branches:list[tuple[float,frozenset[int]]]
    unresolved:float
    tv_lower:float
    tv_upper:float
    all_supports_certified:bool
    status:str


def support_certificate(tree,horizon,approx,*,max_assignments=10000,max_depth=32):
    r,frontier=eos_frontier(tree,horizon)
    U=sum(w for w,_ in frontier)
    broad_lo,broad_hi=tv_interval(r,U,approx)
    if not frontier:
        return SupportCertificate(r,[],U,broad_lo,broad_hi,True,"EXACT")
    branches=[]
    for w,state in frontier:
        try:
            poss=support_of_suffix(tree,state,max_depth=max_depth)
        except UnsupportedUnfinishedBranch:
            # If even one unclosed subtree lacks a proof, don't pretend
            # to know its support: return ONLY the earlier valid broad interval.
            return SupportCertificate(r,[],U,broad_lo,broad_hi,False,"INCONCLUSIVE")
        branches.append((w,poss))
    if any(not s for _,s in branches):
        raise AssertionError("empty certified support")
    deficits={e:max(p-r.get(e,0.),0.) for e,p in approx.items()}
    matched=maxflow_to_deficits(branches,deficits)
    baseline=1.-sum(min(r.get(i,0.),q) for i,q in approx.items())
    lower=max(0.,baseline-matched)
    cardinality=math.prod(len(s) for _,s in branches)
    if cardinality>max_assignments:
        # Safe fallback: lower tight via flow, upper conservatively broad.
        return SupportCertificate(r,branches,U,lower,broad_hi,True,"UPPER_INCONCLUSIVE")
    upper=0.
    for assignment in itertools.product(*(sorted(s) for _,s in branches)):
        q=dict(r)
        for (w,_),evt in zip(branches,assignment):
            q[evt]=q.get(evt,0.)+w
        upper=max(upper,total_variation(q,approx))
    assert broad_lo-1e-10<=lower<=upper+1e-10<=broad_hi+1e-10
    return SupportCertificate(r,branches,U,lower,upper,True,"INTERVAL")


class SupportAwareTests(unittest.TestCase):
    def test_identifiability_still_fails_even_with_known_suffix_support(self):
        a,b=first_student_id("a"),first_student_id("b")
        approx={a:.99,b:.01}
        for p in (0.,.5,1.):
            tree=tree_with_finite_first_logits(p,.01)
            actual=total_variation(approx,induced_first_student(tree))
            for horizon in (0,1,2,3):
                c=support_certificate(tree,horizon,approx)
                self.assertTrue(c.all_supports_certified)
                self.assertLessEqual(c.tv_lower-1e-10,actual)
                self.assertLessEqual(actual,c.tv_upper+1e-10)
                # At H=0 the support proof knows possible EOS outcomes,
                # not their conditional probabilities; never assume exact.
            self.assertAlmostEqual(c.tv_lower,c.tv_upper)

    def test_singleton_future_support_resolves_without_traversing_probs(self):
        # All legal right extensions of "a" here terminate as "a" or "aa".
        # Real student tokenizer begins both with token "a".
        a=first_student_id("a")
        tree={(): (("a",1.),),("a",):((None,.4),("a",.6)),
              ("a","a"):((None,1.),)}
        broad=truncated_eos_oracle(tree,1,{a:1.})
        assert broad.unresolved==1. and broad.p1_tv_upper==1.
        support=support_certificate(tree,1,{a:1.})
        self.assertEqual(support.status,"INTERVAL")
        self.assertAlmostEqual(support.unresolved,1.)
        self.assertEqual(support.branches[0][1],frozenset((a,)))
        self.assertAlmostEqual(support.tv_lower,0.)
        self.assertAlmostEqual(support.tv_upper,0.)
        self.assertAlmostEqual(total_variation({a:1.},induced_first_student(tree)),0.)

    def test_support_reduces_upper_without_eos(self):
        # Real 8K student a and b events. At H=0 nothing is closed.
        # If the complete outcome is known to be ONLY a or b, TV to
        # uniform q=(.5,.5) can never exceed .5, not broad upper 1.
        a,b=first_student_id("a"),first_student_id("b")
        tree={(): (("a",.5),("b",.5)),("a",):((None,1.),),
              ("b",):((None,1.),)}
        q={a:.5,b:.5}
        raw=truncated_eos_oracle(tree,0,q)
        self.assertAlmostEqual(raw.p1_tv_upper,1.)
        cert=support_certificate(tree,0,q)
        self.assertAlmostEqual(cert.unresolved,1.)
        self.assertAlmostEqual(cert.tv_lower,0.)
        self.assertAlmostEqual(cert.tv_upper,.5)

    def test_support_lower_detects_unreachable_q_mass(self):
        a,b,ab=first_student_id("a"),first_student_id("b"),first_student_id("ab")
        tree={(): (("a",.7),("b",.3)),("a",):((None,1.),),
              ("b",):((None,1.),)}
        q={ab:1.}
        cert=support_certificate(tree,0,q)
        self.assertAlmostEqual(cert.tv_lower,1.)
        self.assertAlmostEqual(cert.tv_upper,1.)
        self.assertAlmostEqual(total_variation(induced_first_student(tree),q),1.)

    def test_unknown_continuation_does_not_masquerade_as_empty_support(self):
        a=first_student_id("a")
        malformed={(): (("a",1.),)}
        c=support_certificate(malformed,1,{a:1.})
        self.assertFalse(c.all_supports_certified)
        self.assertEqual(c.status,"INCONCLUSIVE")
        self.assertAlmostEqual(c.tv_lower,0.)
        self.assertAlmostEqual(c.tv_upper,1.)
        with self.assertRaises(UnsupportedUnfinishedBranch):
            support_of_suffix(malformed,("a",))

    def test_large_candidate_product_falls_back_without_false_exactness(self):
        a,b=first_student_id("a"),first_student_id("b")
        tree={(): (("a",.5),("b",.5)),
              ("a",):((None,.5),("b",.5)),
              ("b",):((None,.5),("a",.5)),
              ("a","b"):((None,1.),),("b","a"):((None,1.),)}
        q={a:.5,b:.5}
        c=support_certificate(tree,1,q,max_assignments=1)
        self.assertTrue(c.all_supports_certified)
        self.assertEqual(c.status,"UPPER_INCONCLUSIVE")
        self.assertLessEqual(c.tv_lower,1.)
        self.assertAlmostEqual(c.tv_upper,1.)

    def test_mass_and_bounds_grid(self):
        a,b=first_student_id("a"),first_student_id("b")
        for eps in (.01,.1,.3):
            for p in (0.,.25,.5,.75,1.):
                tree=tree_with_finite_first_logits(p,eps)
                q={a:1-eps,b:eps}
                truth=total_variation(q,induced_first_student(tree))
                for horizon in range(4):
                    cert=support_certificate(tree,horizon,q)
                    self.assertAlmostEqual(sum(cert.mass_completed.values())+cert.unresolved,1.)
                    self.assertLessEqual(cert.tv_lower-1e-10,truth)
                    self.assertLessEqual(truth,cert.tv_upper+1e-10)


if __name__=="__main__":
    s=unittest.defaultTestLoader.loadTestsFromTestCase(SupportAwareTests)
    r=unittest.TextTestRunner(verbosity=2).run(s)
    if r.wasSuccessful():
        a,b=first_student_id("a"),first_student_id("b")
        examples={"student_tokenizer_sha256":SHA256,
                  "finite_logits_0.99_0.01_h1_pab0":vars(support_certificate(
                     tree_with_finite_first_logits(0.,.01),1,{a:.99,b:.01})),
                  "finite_logits_0.99_0.01_h1_pab1":vars(support_certificate(
                     tree_with_finite_first_logits(1.,.01),1,{a:.99,b:.01}))}
        import json
        def conv(o):
            if isinstance(o,(set,frozenset,tuple)):return list(o)
            raise TypeError(str(type(o)))
        print("SUPPORT_CERTIFICATES="+json.dumps(examples,default=conv,sort_keys=True))
    sys.exit(0 if r.wasSuccessful() else 1)
