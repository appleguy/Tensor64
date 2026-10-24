#!/usr/bin/env python3
"""CPU-only counterexample exercising repository marginal_next and its END-mass approximation.
Run with Tensor64 .venv Python -B. Synthetic distributions, not teacher measurements.
"""
import sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/teacher_transfer_v1"))
from marginalization_fixture import build_prefix_index, marginal_next, _normalise, position_metrics

class MarginalCounterexample(unittest.TestCase):
    def test_end_mass_can_reverse_next_piece_preference(self):
        # Teacher token: a (0.40), ab (0.30), ac (0.30).
        # If a ended, next teacher token is c with probability 1.
        d = {0:(0,), 1:(0,1), 2:(0,2)}
        p = np.array([0.4,0.3,0.3], dtype=np.float64)
        mass, end, total = marginal_next(p,d,build_prefix_index(d),(0,))
        approx = _normalise(mass)
        true = {1:0.3, 2:0.3+0.4}  # one-step extension through ended teacher token
        tv = .5 * sum(abs(approx.get(i,0)-true.get(i,0)) for i in (1,2))
        self.assertAlmostEqual(end/total, 0.4)
        self.assertAlmostEqual(approx[1], 0.5)
        self.assertAlmostEqual(true[2], 0.7)
        self.assertGreater(tv,0.19)  # cheap falsifier of "END mass harmless"

    def test_top1_can_hide_correct_student_piece(self):
        d={0:(0,),1:(0,1),2:(0,2),3:(1,)}
        p=np.array([0.2,0.15,0.25,0.4], dtype=np.float64)
        keep=np.array([False,False,False,True])
        out=position_metrics(p,d,build_prefix_index(d),(0,),actual=2,keeps={1:keep})
        self.assertEqual(out["hit1"],0.0)
        self.assertGreater(out["E"],0.0)
        self.assertEqual(out["nll1"],float("inf"))

if __name__=="__main__":
    unittest.main(verbosity=2)
