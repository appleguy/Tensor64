"""CPU-only synthetic router and actual MoE dispatcher-capacity parity."""
import unittest
import numpy as np
import torch
from experiments.t64_quality.moe_routing_diagnostics_v1 import (
    allocation_stats,select_topk,temporal_reuse,simulate,
)
from experiments.t64_quality.t64cs_hybrid import StreamedExpertPool,T64CSConfig,footprint_report

class MoERoutingDiagnosticsTest(unittest.TestCase):
    def test_capacity_accounting_matches_actual_torch_expert_pool(self):
        torch.manual_seed(1996)
        ids=np.array([[0,1],[0,1],[0,1],[0,2],[0,1],[3,1],
                      [0,1],[1,3],[0,2],[2,3],[0,2],[0,1]],dtype=np.int64)
        x=torch.randn(len(ids),64)
        weights=torch.full((len(ids),2),0.5)
        pool=StreamedExpertPool(64,64,4)
        cap=4
        with torch.no_grad():
            _,d=pool(x,torch.from_numpy(ids),weights,cap,qat=False)
        stats=allocation_stats(ids,4,capacity_factor=(cap*4/(len(ids)*2)))
        self.assertEqual(stats["capacity_per_expert"],cap)
        self.assertAlmostEqual(float(d),stats["dropped_fraction"],places=6)
        self.assertGreater(stats["drop_count"],0)

    def test_no_loss_when_balanced_and_per_expert_capacity_fits(self):
        idx=np.array([[0,1],[2,3],[0,1],[2,3]],dtype=np.int64)
        r=allocation_stats(idx,4,1.)
        self.assertEqual(r["drop_count"],0)
        self.assertEqual(r["capacity_per_expert"],2)
        self.assertAlmostEqual(r["normalized_expert_selection_entropy"],1.0)

    def test_severe_skew_increases_overflow(self):
        a=simulate(n_tokens=4096,experts=32,topk=2,scenario="balanced")
        b=simulate(n_tokens=4096,experts=32,topk=2,scenario="severe_skew")
        self.assertLess(b["normalized_expert_selection_entropy"],a["normalized_expert_selection_entropy"])
        self.assertGreater(b["dropped_fraction"],a["dropped_fraction"]+.05)
        self.assertGreater(b["expert_load_cv"],a["expert_load_cv"])

    def test_cache_reuse_is_not_automatic_and_explicit_route_tying_changes_loads(self):
        cfg=dict(n_groups=2,n_physical_layers=2,loops=3,use_moe=True,
                 use_engram=False,core_resident=False,kv_share_loops=True,
                 num_experts=32,top_k=2,shared_ffn_hidden=384,expert_ffn_hidden=256)
        tied=footprint_report(T64CSConfig(**dict(cfg,route_mode="per_layer")))
        loose=footprint_report(T64CSConfig(**dict(cfg,route_mode="per_step")))
        self.assertEqual(tied["pi_stream"]["expert_loads_per_token"],8)
        self.assertEqual(loose["pi_stream"]["expert_loads_per_token"],24)
        self.assertGreater(loose["pi_stream"]["bytes_per_token"],tied["pi_stream"]["bytes_per_token"])
        a=np.array([[2,7],[0,1]])
        b=np.array([[7,3],[4,5]])
        self.assertEqual(temporal_reuse(a,b),.25)

    def test_invalid_ids_logits_and_shapes_rejected(self):
        for ids,experts in ((np.array([1,2]),2),
                            (np.array([[0,4]]),4),
                            (np.array([[-1,0]]),4)):
            with self.assertRaises(ValueError):allocation_stats(ids,experts,1.5)
        with self.assertRaises(ValueError):select_topk(np.array([[float("nan"),0.]]),1)
        with self.assertRaises(ValueError):temporal_reuse(np.array([[0]]),np.array([[0,1]]))

if __name__=="__main__":unittest.main()
