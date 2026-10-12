"""Read-only gain intervention invariants."""
import unittest
import torch
from torch import nn
from experiments.t64_quality.probe_ultra_engram_gain_curve import GainScaledEngram,per_seq_loss,GAINS

class ToyEngram(nn.Module):
    def forward(self,x,input_ids,left_ctx,qat=False):
        return x+torch.ones_like(x)*4.0, torch.tensor(0.2)

class TestGainCurve(unittest.TestCase):
    def test_gain_interpolates_without_mutating_input_or_embeddings(self):
        x=torch.randn(2,3,4)
        original=x.clone()
        mem=ToyEngram()
        for a in GAINS:
            out,gate=GainScaledEngram(mem,a)(x,None,None,qat=True)
            self.assertTrue(torch.allclose(out,x+4*a))
            self.assertEqual(float(gate),float(torch.tensor(0.2)))
        self.assertTrue(torch.equal(x,original))
    def test_out_of_range_rejected(self):
        for val in [-.01,1.01]:
            with self.assertRaises(ValueError): GainScaledEngram(ToyEngram(),val)
    def test_per_seq_ce(self):
        logits=torch.tensor([[[1.,2.],[3.,4.]],[[2.,1.],[4.,3.]]])
        y=torch.tensor([[1,1],[0,0]])
        losses=per_seq_loss(logits,y)
        self.assertEqual(len(losses),2)
        self.assertAlmostEqual(losses[1],losses[0],places=6)

if __name__=="__main__":
    unittest.main()
