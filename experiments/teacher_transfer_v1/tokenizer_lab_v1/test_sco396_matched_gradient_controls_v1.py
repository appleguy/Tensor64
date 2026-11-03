#!/usr/bin/env python3
"""GPU2 candidate CE/KD gradient family accounting, CPU-only synthetic tests."""
import unittest
import torch
from sco396_matched_real_byte_kd_v1 import check_grad_groups

class Dummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        for name in ("engram","experts","routers","embedding","core"):
            setattr(self,name,torch.nn.Parameter(torch.tensor([1.],dtype=torch.float32)))

class MatchedRealGradientTests(unittest.TestCase):
    def test_all_five_student_components_have_gradient(self):
        m=Dummy()
        for p in m.parameters():
            p.grad=torch.ones_like(p)
        found=check_grad_groups(m)
        self.assertEqual(set(found),{"engram","experts","router","head","other"})
        self.assertTrue(all(v==1 for v in found.values()))
    def test_router_zero_fails_closed(self):
        m=Dummy()
        for p in m.parameters():
            p.grad=torch.ones_like(p)
        m.routers.grad.zero_()
        with self.assertRaisesRegex(RuntimeError,"lacks an active gradient"):
            check_grad_groups(m)
    def test_nonfinite_gradient_rejected(self):
        m=Dummy()
        for p in m.parameters():
            p.grad=torch.ones_like(p)
        m.engram.grad.fill_(float("nan"))
        with self.assertRaisesRegex(RuntimeError,"Nonfinite"):
            check_grad_groups(m)
    def test_missing_all_grads_rejected(self):
        with self.assertRaisesRegex(RuntimeError,"lacks an active gradient"):
            check_grad_groups(Dummy())

if __name__=="__main__":unittest.main()
