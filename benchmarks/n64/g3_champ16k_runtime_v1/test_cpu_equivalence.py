#!/usr/bin/env python3
"""Numerical comparison contract: divergences, margins and invalid outputs."""
import unittest
import numpy as np
from scripts.g3_cpu_equivalence import compare, cpu_qat_context

class ContractTest(unittest.TestCase):
    def test_cpu_qat_context_opt_in_and_restore(self):
        from experiments.t64_quality.t64cs_hybrid import build_model
        model=build_model(dict(vocab_size=64, d_model=64, n_heads=4, n_kv_heads=2,
                               head_dim=16, max_seq_len=4, n_physical_layers=1,
                               loops=1, shared_ffn_hidden=64, use_moe=True, num_experts=4,
                               top_k=1, moe_top1_raw_gate=True,
                               use_engram=False, head_rank=64))
        with cpu_qat_context(model, False):
            self.assertNotIn('_shared_c_head_linear', model.__dict__)
        with cpu_qat_context(model, True):
            self.assertIn('_shared_c_head_linear', model.__dict__)
            self.assertIn('_opt_attention', model.blocks[0].attn.__dict__)
        self.assertNotIn('_shared_c_head_linear', model.__dict__)
        self.assertNotIn('_opt_attention', model.blocks[0].attn.__dict__)

    def test_teacher_divergences_and_margin(self):
        a=np.array([[[1.,3.,2.],[0.,4.,2.]]],dtype=np.float32)
        b=np.array([[[1.,2.,3.],[0.,4.,2.]]],dtype=np.float32)
        r=compare(a,b,[{'id':'dev-1'}])
        self.assertEqual(r['max_abs'],1.)
        self.assertAlmostEqual(r['mean_abs'],1/3)
        self.assertEqual(r['top1_agreement'],.5)
        self.assertEqual(r['divergences'],[{'prompt':'dev-1','position':0,'trainer':1,'oracle':2,'trainer_margin':1.}])
    def test_bad_or_nan_outputs_fail(self):
        with self.assertRaises(ValueError): compare(np.ones((1,1,2)),np.zeros((1,2,2)),[{'id':'x'}])
        with self.assertRaises(ValueError): compare(np.ones((1,1,2)),np.array([[[float('nan'),0.]]]),[{'id':'x'}])

if __name__=='__main__': unittest.main()
