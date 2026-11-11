#!/usr/bin/env python3
"""Numerical comparison contract: divergences, margins and invalid outputs."""
import unittest
import numpy as np
from scripts.g3_cpu_equivalence import compare

class ContractTest(unittest.TestCase):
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
