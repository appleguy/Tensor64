import unittest
import torch
from experiments.t64_quality.adaptive_depth import forward_adaptive
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid

class TestAdaptiveDepth(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.manual_seed(9)
  cls.model=T64CSHybrid(T64CSConfig(vocab_size=128,d_model=64,n_heads=2,n_kv_heads=1,head_dim=32,n_physical_layers=2,loops=3,shared_ffn_hidden=64,use_moe=False,use_engram=False)).eval()
  cls.ids=torch.randint(0,128,(1,6))
 def test_forced_deepen(self):
  m=self.model;before=m.active_loops
  logits,d=forward_adaptive(m,self.ids,threshold=1.0)
  self.assertTrue(d.deepened);self.assertEqual(d.loops,3);self.assertEqual(m.active_loops,before)
  with torch.inference_mode(): expected=m(self.ids)[0]
  torch.testing.assert_close(logits,expected)
 def test_shallow(self):
  m=self.model;logits,d=forward_adaptive(m,self.ids,threshold=0.0)
  self.assertFalse(d.deepened);self.assertEqual(d.loops,1)
  old=m.active_loops
  try:
   m.active_loops=1
   with torch.inference_mode():expected=m(self.ids)[0]
  finally:m.active_loops=old
  torch.testing.assert_close(logits,expected)
 def test_reject_training(self):
  m=self.model;m.train()
  try:
   with self.assertRaisesRegex(ValueError,'eval mode'):forward_adaptive(m,self.ids)
  finally:m.eval()
if __name__=='__main__':unittest.main()
