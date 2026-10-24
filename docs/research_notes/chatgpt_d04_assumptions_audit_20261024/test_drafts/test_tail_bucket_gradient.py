#!/usr/bin/env python3
"""Pure NumPy adversarial tests for Tensor64's existing torch tail-bucket loss.

No torch/GPU or code modification; derive scalar forward/derivatives from
experiments/t64_quality/kd_loss_v1.py lines 69-86. Functions below are
independent analytical CPU references, not an executed PyTorch integration test.
"""
from __future__ import annotations
import ast
import math
import unittest
from pathlib import Path
import numpy as np

ROOT=Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
SOURCE=ROOT/"experiments/t64_quality/kd_loss_v1.py"
CLAMP=1.0-1e-6

def logsumexp(v):
    x=np.asarray(v,dtype=np.float64)
    m=float(np.max(x))
    return m+float(np.log(np.exp(x-m).sum()))

def student_probs(z):
    z=np.asarray(z,dtype=np.float64)
    return np.exp(z-logsumexp(z))

def old_bucket_loss(z, ids, q, tail):
    """Faithful mathematical emulation of the forward operation (float64 here).
    Torch executes this expression in float32, with at least as much risk from
    saturation; no claim of exact fp32 PyTorch op-order parity.
    """
    z=np.asarray(z,dtype=np.float64)
    ids=np.asarray(ids,dtype=np.int64)
    logp=z-logsumexp(z)
    ptop=float(np.exp(logp[ids]).sum())
    clipped=min(ptop,CLAMP)
    return -float(np.dot(q,logp[ids]))-float(tail)*math.log1p(-clipped)

def stable_bucket_loss(z, ids, q, tail):
    """Proposed stable ref: conditional remainder via masked logsumexp of
    all NON-topK student logits; differentiable for finite logits with any
    strictly positive residual support.
    """
    z=np.asarray(z,dtype=np.float64)
    ids=np.asarray(ids,dtype=np.int64)
    if len(ids)!=len(set(ids)):
        raise ValueError("duplicate_topK_ids")
    if not (0<=tail<=1):
        raise ValueError("bad_tail")
    if np.any(ids<0) or np.any(ids>=len(z)):
        raise ValueError("out_of_range_topK")
    if abs(float(sum(q))+float(tail)-1)>1e-8:
        raise ValueError("cache_mass_not_normalized")
    others=np.ones(len(z),dtype=bool)
    others[ids]=False
    if tail>0 and not bool(others.any()):
        raise ValueError("positive_tail_but_no_residual_vocabulary")
    lse=logsumexp(z)
    value=-float(np.dot(q,z[ids]-lse))
    if tail:
        value-=tail*(logsumexp(z[others])-lse)
    return value

def full_teacher_loss(z,target):
    z=np.asarray(z,dtype=np.float64)
    q=np.asarray(target,dtype=np.float64)
    assert abs(float(q.sum())-1)<1e-10
    # zeros in teacher target omit 0*log_s terms
    return -float(np.dot(q,z-logsumexp(z)))

def numeric_gradient(f,z,h=1e-4):
    z=np.asarray(z,dtype=np.float64)
    g=[]
    for i in range(len(z)):
        a=z.copy();b=z.copy()
        a[i]+=h;b[i]-=h
        g.append((f(a)-f(b))/(2*h))
    return np.asarray(g)

def stable_bucket_gradient(z, ids, q, tail):
    """Analytic logit gradient of stable tail-bucket CE."""
    z=np.asarray(z,dtype=np.float64)
    p=student_probs(z)
    gradient=p.copy()
    for i,t in zip(ids,q):
        gradient[i]-=float(t)
    others=np.ones(len(z),bool)
    others[np.asarray(ids,dtype=int)]=False
    if tail:
        r=np.exp(z[others]-logsumexp(z[others]))
        gradient[others]-=tail*r
    return gradient

def clipped_gradient_if_saturated(z, ids, q, tail):
    """If ptop > 1-eps, tail term is locally constant under clamp."""
    p=student_probs(z)
    assert p[list(ids)].sum()>CLAMP
    return float(sum(q))*p-np.bincount(ids,weights=q,minlength=len(z))

def topk_tail_event_stats(true_q,z,top_ids):
    """True full-vocab gradient vs bucket gradient conditional on student tail."""
    ids=list(top_ids)
    target=np.asarray(true_q,dtype=np.float64)
    tail=1-float(target[ids].sum())
    p=student_probs(z)
    tailmask=np.ones(len(target),bool);tailmask[ids]=False
    true_gradient=p-target
    bucket_gradient=stable_bucket_gradient(z,ids,target[ids],tail)
    # Tail discrepancy equals tail*(teacher conditional tail - student cond tail)
    diff_l1=float(np.abs(bucket_gradient-true_gradient).sum())
    return tail,diff_l1,true_gradient,bucket_gradient

class TailBucketTests(unittest.TestCase):
    def test_repository_both_kd_paths_really_clamp_tail(self):
        source=SOURCE.read_text(encoding="utf8")
        module=ast.parse(source)
        fs={n.name:n for n in module.body if isinstance(n,ast.FunctionDef)}
        for name in ("kd_term","kd_mixed_loss"):
            self.assertIn(name,fs)
            text=ast.get_source_segment(source,fs[name])
            self.assertIn("p_top = torch.exp(got).sum(-1).clamp(max=1.0 - 1e-6)",text)
            self.assertIn("torch.log1p(-p_top)",text)

    def test_saturated_clamp_kills_tail_correction_and_reverses_gradient_sign(self):
        z=np.array([16.,0.])
        ids=[0];q=[.8];tail=.2
        p=student_probs(z)
        self.assertGreater(p[0],CLAMP)
        true_grad=np.array([p[0]-.8,p[1]-.2])
        expected_old=clipped_gradient_if_saturated(z,ids,q,tail)
        approx_old=numeric_gradient(lambda w:old_bucket_loss(w,ids,q,tail),z)
        stable=stable_bucket_gradient(z,ids,q,tail)
        finite_diff=numeric_gradient(lambda w:stable_bucket_loss(w,ids,q,tail),z)
        self.assertTrue(np.allclose(expected_old,approx_old,atol=1e-7))
        self.assertTrue(np.allclose(stable,finite_diff,atol=1e-7))
        self.assertTrue(np.allclose(stable,true_grad,atol=1e-11))
        self.assertLess(abs(approx_old[0]),1e-6)
        self.assertLess(approx_old[0],0.)
        self.assertGreater(stable[0],.1999)
        # Optimizer descent on old bucket would INCREASE top logit,
        # worsening under-allocation of true teacher tail.
        self.assertGreater(stable[0]-approx_old[0],.1999)
        print("SATURATED_GRAD old",approx_old,"stable",stable,"teacher_full",true_grad)

    def test_unsaturated_bucket_gradients_match(self):
        z=np.array([9.,0.])
        ids=[0];q=[.8];tail=.2
        self.assertLess(student_probs(z)[0],CLAMP)
        gold=numeric_gradient(lambda w:old_bucket_loss(w,ids,q,tail),z)
        new=numeric_gradient(lambda w:stable_bucket_loss(w,ids,q,tail),z)
        self.assertTrue(np.allclose(gold,new,atol=1e-8))

    def test_explicit_logsumexp_tail_stable_at_extreme_logits(self):
        ids=[0];q=[.8];tail=.2
        z=[100.,0.]
        old=old_bucket_loss(z,ids,q,tail)
        new=stable_bucket_loss(z,ids,q,tail)
        self.assertTrue(np.isfinite(old) and np.isfinite(new))
        self.assertGreater(new,old+15)
        self.assertAlmostEqual(stable_bucket_gradient(z,ids,q,tail)[0],.2,places=10)
        self.assertGreater(abs(numeric_gradient(lambda w:stable_bucket_loss(w,ids,q,tail),z)[0]),.199)

    def test_tail_bucket_is_not_full_teacher_ce_or_student_independent_constant(self):
        # Same residual p_tail=.2 but different residual allocation.
        teacher=[.8,.199,.001]
        ids=[0]; topq=[.8];tail=.2
        z_good=np.log([.8,.199,.001])
        z_wrong=np.log([.8,.001,.199])
        self.assertAlmostEqual(stable_bucket_loss(z_good,ids,topq,tail),
                               stable_bucket_loss(z_wrong,ids,topq,tail),places=11)
        delta=full_teacher_loss(z_wrong,teacher)-full_teacher_loss(z_good,teacher)
        self.assertGreater(delta,1.0)
        print("BUCKET_INDIFFERENT full_CE_gap",delta)

    def test_missing_teacher_tail_shape_bound_and_pairwise_gradient(self):
        target=[.8,.199,.001]
        z=np.log([.8,.001,.199])
        tail,diff_l1,trueg,bucketg=topk_tail_event_stats(target,z,[0])
        self.assertAlmostEqual(tail,.2)
        self.assertAlmostEqual(diff_l1,.396,places=9)
        self.assertLessEqual(diff_l1,2*tail+1e-12)
        # The top-K logit component is identical in full-CE and bucket-CE.
        self.assertAlmostEqual(trueg[0],bucketg[0],places=12)
        self.assertGreater(diff_l1,.39)

    def test_tail_bucket_renormalization_and_malformed_cache_are_distinct(self):
        # Independently serialized q,tail can fail closure: no automatic guarantee.
        ids=[0]
        z=[2.,1.,0.]
        with self.assertRaisesRegex(ValueError,"cache_mass_not_normalized"):
            stable_bucket_loss(z,ids,[.8001],.2)
        with self.assertRaisesRegex(ValueError,"positive_tail_but_no_residual"):
            stable_bucket_loss([2.,1.],[0,1],[.5,.4],.1)
        with self.assertRaisesRegex(ValueError,"duplicate_topK"):
            stable_bucket_loss(z,[0,0],[.4,.3],.3)

    def test_soft_target_tv_not_automatic_unclipped_kl_bound(self):
        # For KL(p||q) any tiny nonzero TV can coexist with arbitrarily
        # large KL if q has an exponentially small component.
        tv=.001
        q_teacher=np.array([1-tv,tv])
        divergences=[]
        for a in (10.,100.,1000.):
            q_approx=np.array([1-math.exp(-a), math.exp(-a)])
            # stable scalar KL: calculate log probs directly without underflow
            kl=(1-tv)*(math.log(1-tv)-math.log1p(-math.exp(-a))) + tv*(math.log(tv)+a)
            divergences.append(kl)
            dist=.5*sum(abs(q_teacher-q_approx))
            self.assertLess(dist,.00100001)
        self.assertGreater(divergences[2],divergences[1]*5)
        # Thus a TV-based PASS is a gradient/CE perturbation argument
        # under additional assumptions, NOT a KL guarantee.

if __name__=="__main__":
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TailBucketTests)
    res=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if res.wasSuccessful() else 1)
