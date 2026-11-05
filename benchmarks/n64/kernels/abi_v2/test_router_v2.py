import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import types
import unittest
import torch
from benchmarks.n64.kernels.abi_v2.router_v2 import route_top1

class RouterV2Tests(unittest.TestCase):
 def test_ties_raw_gate_and_margin(self):
  cfg=types.SimpleNamespace(top_k=1,moe_top1_raw_gate=True,moe_top1_st_gate=False,num_experts=3)
  model=types.SimpleNamespace(cfg=cfg,routers=[torch.nn.Linear(2,3,bias=False)])
  with torch.no_grad():
   model.routers[0].weight.copy_(torch.tensor([[1.,0.],[1.,0.],[0.,1.]]))
  h=torch.tensor([[1.,0.],[0.,1.],[1.,1.001]])
  ids,w,*_=route_top1(model,0,h)
  self.assertEqual(ids[:,0].tolist(),[0,2,2])
  expected=torch.softmax(model.routers[0](h),-1).gather(-1,ids)
  self.assertTrue(torch.equal(w,expected))
 def test_rejects_undefined_cases(self):
  cfg=types.SimpleNamespace(top_k=2)
  model=types.SimpleNamespace(cfg=cfg)
  with self.assertRaises(ValueError):route_top1(model,0,torch.zeros(1,2))
  cfg.top_k=1
  model.routers=[torch.nn.Linear(2,2,bias=False)]
  with self.assertRaises(ValueError):route_top1(model,0,torch.tensor([[float('nan'),0.]]))
if __name__=='__main__':unittest.main()
