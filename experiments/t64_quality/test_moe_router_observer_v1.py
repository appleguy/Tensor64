"""Real T64CSHybrid router forward instrumentation, never synthetic logits."""
import unittest
import torch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid
from experiments.t64_quality.moe_router_observer_v1 import RouterObserverV1

TINY=dict(vocab_size=256,d_model=64,n_heads=2,n_kv_heads=1,head_dim=32,
    max_seq_len=32,n_groups=2,n_physical_layers=2,loops=3,
    shared_ffn_hidden=64,expert_ffn_hidden=64,num_experts=8,top_k=2,
    capacity_factor=1.0,use_moe=True,use_engram=False,
    core_resident=False,kv_share_loops=True,route_mode="per_layer")
class TestMoERouterObserver(unittest.TestCase):
 def test_actual_training_routing_counts_and_exact_output_preserved(self):
  torch.manual_seed(1996)
  cfg=T64CSConfig(**TINY)
  model=T64CSHybrid(cfg).train()
  tokens=torch.randint(0,256,(2,9))
  with torch.no_grad():
   base,aux=model(tokens)
   with RouterObserverV1(model,9,2) as observer:
    observed,observed_aux=model(tokens)
   self.assertTrue(torch.equal(base,observed))
   self.assertTrue(torch.equal(aux,observed_aux))
  receipt=observer.receipt()
  self.assertEqual(receipt["route_calls"],4)
  self.assertEqual(receipt["num_experts"],8)
  self.assertEqual(receipt["top_k"],2)
  self.assertAlmostEqual(receipt["model_reported_drop_fraction"],
                         receipt["drop_derived_with_actual_recurrent_reuse"],places=5)
  self.assertFalse(receipt["physical_PI_cache_hit_rate_measured"])
  self.assertNotIn("_route",model.__dict__)
  for row in receipt["per_router"]:
   self.assertGreaterEqual(row["dropped_fraction"],0.0)
   self.assertLessEqual(row["dropped_fraction"],1.0)
   self.assertEqual(row["total_assignments"],2*9*2)
 def test_asymmetric_18_steps_weights_extra_group_loops_correctly(self):
  torch.manual_seed(77)
  cfg=T64CSConfig(**dict(TINY,loops=5,loops_per_group=(4,5)))
  model=T64CSHybrid(cfg).train()
  with torch.no_grad(),RouterObserverV1(model,5,2) as observer:
   model(torch.randint(0,256,(2,5)))
  r=observer.receipt()
  self.assertEqual(r["route_calls"],4)
  self.assertAlmostEqual(r["model_reported_drop_fraction"],
    r["drop_derived_with_actual_recurrent_reuse"],places=5)
 def test_repeated_installation_and_inference_denied(self):
  model=T64CSHybrid(T64CSConfig(**TINY)).train()
  with RouterObserverV1(model,5,1):
   with self.assertRaises(RuntimeError):
    with RouterObserverV1(model,5,1):
     pass
  model.eval()
  with self.assertRaises(RuntimeError):
   with RouterObserverV1(model,5,1):
    pass
 def test_bad_shapes_fail_closed_and_cleanup_happens(self):
  model=T64CSHybrid(T64CSConfig(**TINY)).train()
  try:
   with RouterObserverV1(model,8,2):
    model(torch.randint(0,256,(1,8)))
  except RuntimeError as e:
   self.assertIn("geometry",str(e))
  else: self.fail("bad shape must raise")
  self.assertNotIn("_route",model.__dict__)

if __name__=="__main__":unittest.main()
