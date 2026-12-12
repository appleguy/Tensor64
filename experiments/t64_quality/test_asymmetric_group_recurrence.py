"""Asymmetric group recurrence admission: 2 groups x 2 layers x [4,5]."""
import dataclasses
import unittest
import torch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid,footprint_report

class AsymmetricGroupRecurrenceTests(unittest.TestCase):
 def cfg(self,**kw):
  a=dict(vocab_size=256,max_seq_len=256,d_model=64,n_heads=2,
    n_kv_heads=1,head_dim=32,n_groups=2,n_physical_layers=2,
    loops=5,shared_ffn_hidden=128,use_engram=False,use_moe=False,
    core_resident=False,kv_share_loops=True)
  a.update(kw)
  return T64CSConfig(**a)

 def test_effective_depth_kv_and_streaming_identical(self):
  twelve=self.cfg(loops=3)
  eighteen=self.cfg(loops=5,loops_per_group=(4,5))
  self.assertEqual(twelve.n_steps,12)
  self.assertEqual(eighteen.n_steps,18)
  self.assertEqual(eighteen.group_loop_counts,(4,5))
  self.assertEqual(eighteen.n_routers,18)
  fa=footprint_report(twelve)
  fb=footprint_report(eighteen)
  self.assertEqual(fa["rdram"]["kv_bytes_ctx256"],fb["rdram"]["kv_bytes_ctx256"])
  self.assertEqual(fa["pi_stream"]["bytes_per_token"],fb["pi_stream"]["bytes_per_token"])
  self.assertGreater(fb["compute"]["macs_per_token"],fa["compute"]["macs_per_token"])
  self.assertEqual(fa["rdram"]["kv_bytes_ctx256"],4*256*1*32*2)
  self.assertEqual(fb["params"]["effective_layers"],18)
  self.assertEqual(dataclasses.asdict(eighteen)["loops_per_group"],(4,5))

 def test_resident_boundary_identity(self):
  torch.manual_seed(742)
  model=T64CSHybrid(self.cfg(loops_per_group=[4,5])).eval()
  src=torch.randint(0,256,(2,9))
  reference=model(src)[0]
  reference.sum().backward()
  gradients={k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
  model.zero_grad(set_to_none=True)
  seen=[]
  def hook(group,x):
   seen.append(group)
   return x
  model._resident_group_hook=hook
  result=model(src)[0]
  self.assertEqual(seen,[0,1])
  self.assertTrue(torch.equal(result,reference))
  result.sum().backward()
  self.assertEqual(gradients.keys(),{k for k,p in model.named_parameters() if p.grad is not None})
  for k,p in model.named_parameters():
   if k in gradients:self.assertTrue(torch.equal(gradients[k],p.grad),k)

 def test_forward_grad_and_QAT_with_zero_loop_injection(self):
  torch.manual_seed(1996)
  cfg=self.cfg(loops_per_group=[4,5],loop_inject=True)
  model=T64CSHybrid(cfg)
  self.assertEqual(tuple(model.loop_gate.shape),(9,))
  self.assertEqual(int(torch.count_nonzero(model.loop_gate)),0)
  src=torch.randint(0,256,(2,9))
  left=torch.randint(0,256,(2,2))
  model.enable_qat(True)
  out,aux=model(src,left_ctx=left)
  self.assertEqual(tuple(out.shape),(2,9,256))
  self.assertEqual(model.last_stats["effective_steps_executed"],18)
  loss=out.float().square().mean()
  loss.backward()
  self.assertTrue(torch.isfinite(model.loop_gate.grad).all())
  self.assertIsNotNone(model.step_embed.weight.grad)
  self.assertTrue(torch.isfinite(model.step_embed.weight.grad).all())

 def test_legacy_uniform_explicit_parity(self):
  old=self.cfg(loops=3)
  new=self.cfg(loops=3,loops_per_group=[3,3])
  torch.manual_seed(7)
  first=T64CSHybrid(old).eval()
  torch.manual_seed(8)
  second=T64CSHybrid(new).eval()
  second.load_state_dict(first.state_dict(),strict=True)
  x=torch.randint(0,256,(2,7))
  with torch.no_grad():
   a,_=first(x); b,_=second(x)
  self.assertTrue(torch.equal(a,b))

 def test_reject_invalid_group_recurrence_and_no_partial_checkpoint(self):
  for bad in ((4,),(4,6),(0,5),(4,-1),(4,5,5),(4,True),(4,2.0)):
   config=self.cfg(loops_per_group=bad)
   with self.assertRaisesRegex(ValueError,"loops_per_group"):
    _=config.n_steps
   with self.assertRaisesRegex(ValueError,"loops_per_group"):
    _=T64CSHybrid(config)

 def test_non_shared_kv_scales_with_effective_steps(self):
  a=footprint_report(self.cfg(loops=3,kv_share_loops=False))
  b=footprint_report(self.cfg(loops=5,loops_per_group=(4,5),kv_share_loops=False))
  self.assertAlmostEqual(b["rdram"]["kv_bytes_ctx256"]/a["rdram"]["kv_bytes_ctx256"],1.5)

if __name__=="__main__":
 unittest.main()
