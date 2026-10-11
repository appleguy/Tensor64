"""Focused causal and gradient tests for architecture Pareto candidates."""
import unittest
import torch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid

BASE=dict(vocab_size=128,d_model=64,n_heads=2,n_kv_heads=1,head_dim=32,max_seq_len=32,n_physical_layers=2,loops=3,shared_ffn_hidden=64,num_experts=4,expert_ffn_hidden=64,use_engram=False)

class TestArchitectureBehavior(unittest.TestCase):
 def test_causal_prefix_invariance(self):
  for shared in (False,True):
   for route in ('per_step','per_layer'):
    with self.subTest(shared=shared,route=route):
     torch.manual_seed(42)
     m=T64CSHybrid(T64CSConfig(**BASE,kv_share_loops=shared,route_mode=route)).eval()
     a=torch.randint(0,128,(1,9));b=a.clone();b[:,5:]=torch.randint(0,128,(1,4))
     with torch.no_grad():
      la=m(a)[0][:,:5];lb=m(b)[0][:,:5]
     torch.testing.assert_close(la,lb,rtol=1e-5,atol=1e-5)
 def test_shared_kv_gradient(self):
  torch.manual_seed(17)
  m=T64CSHybrid(T64CSConfig(**BASE,kv_share_loops=True,use_moe=False))
  x=torch.randint(0,128,(2,7));logits,_=m(x)
  logits.square().mean().backward()
  for blk in m.blocks:
   self.assertIsNotNone(blk.attn.k_proj.weight.grad)
   self.assertGreater(blk.attn.k_proj.weight.grad.abs().sum().item(),0)
 def test_top1_routing_forward(self):
  torch.manual_seed(19)
  m=T64CSHybrid(T64CSConfig(**BASE,top_k=1,kv_share_loops=True)).eval()
  x=torch.randint(0,128,(1,7))
  with torch.no_grad():y,_=m(x)
  self.assertEqual(y.shape,(1,7,128))
  self.assertTrue(torch.isfinite(y).all())
if __name__=='__main__':unittest.main()
