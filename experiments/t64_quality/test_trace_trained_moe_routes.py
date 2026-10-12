"""Genuine model router interception tests. No checkpoint or training job touched."""
import unittest
import torch

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.trace_trained_moe_routes import (
    measured_routes, routes_for_prefix,
)


class RouterTracerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(97)

    def model(self, *, mode="per_step", moe=True, top_k=2):
        cfg = T64CSConfig(
            vocab_size=64, d_model=32, n_heads=4, n_kv_heads=2,
            head_dim=8, max_seq_len=16, n_physical_layers=2,
            loops=2, shared_ffn_hidden=16, num_experts=4,
            expert_ffn_hidden=8, top_k=top_k,
            engram_slots=31, engram_dim=8,
            use_moe=moe, use_engram=False,
            route_mode=mode,
        )
        return T64CSHybrid(cfg).eval()

    def test_per_step_real_forward_routing(self):
        model = self.model()
        baseline_params = [p.detach().clone() for p in model.parameters()]
        output = routes_for_prefix(model, torch.tensor([[1, 2, 3]]))
        events = output["events"]
        self.assertEqual(len(events), 4)
        self.assertTrue(all(e["router_invoked"] for e in events))
        self.assertEqual([x["effective_step"] for x in events], [0, 1, 2, 3])
        self.assertEqual([x["physical_layer"] for x in events], [0, 1, 0, 1])
        self.assertEqual([x["router_id"] for x in events], [0, 1, 2, 3])
        for event in events:
            self.assertEqual(len(set(event["expert_ids"])), 2)
            self.assertAlmostEqual(sum(event["expert_weights"]), 1, places=5)
        for before, after in zip(baseline_params, model.parameters()):
            self.assertTrue(torch.equal(before, after.detach()))

    def test_per_layer_trace_is_not_a_fabricated_router_call(self):
        model = self.model(mode="per_layer")
        events = routes_for_prefix(model, torch.tensor([[1, 2, 3]]))["events"]
        self.assertEqual([e["router_invoked"] for e in events],
                         [True, True, False, False])
        self.assertEqual(events[0]["expert_ids"], events[2]["expert_ids"])
        self.assertEqual(events[1]["expert_ids"], events[3]["expert_ids"])

    def test_prefix_decode_reuses_no_fake_cached_state(self):
        model = self.model()
        traces = measured_routes(model, [1, 2, 3, 4, 5, 6],
                                 min_prefix=3, max_tokens=3)
        self.assertEqual([t["prefix_length"] for t in traces], [3, 4, 5])
        self.assertEqual([len(t["events"]) for t in traces], [4] * 3)

    def test_eval_and_hook_restored_after_forward(self):
        model = self.model()
        old = model._route
        model.train()
        was = model.training
        measured_routes(model, [1, 2, 3, 4], min_prefix=2, max_tokens=1)
        self.assertEqual(model.training, was)
        self.assertEqual(model._route, old)

    def test_dense_and_invalid_rejected(self):
        dense = self.model(moe=False)
        with self.assertRaisesRegex(ValueError, "no MoE"):
            routes_for_prefix(dense, torch.tensor([[1, 2, 3]]))
        trained = self.model()
        with self.assertRaisesRegex(ValueError, "model.eval"):
            trained.train()
            routes_for_prefix(trained, torch.tensor([[1, 2, 3]]))
        trained.eval()
        with self.assertRaisesRegex(ValueError, "position capacity"):
            routes_for_prefix(trained, torch.ones((1, 17), dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
