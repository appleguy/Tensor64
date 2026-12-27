import unittest

import networkx as nx

from .klm_tick import describe
from .projection_tick import lower


class KLMTickTest(unittest.TestCase):
    def test_layer_order_state_and_value_mix(self):
        g, _, _ = describe(384, 4)
        nodes = {d.get("name"): n for n, d in g.nodes(data=True)}
        attention = {3, 7, 11, 15, 19, 23}
        self.assertTrue(nx.is_directed_acyclic_graph(g))
        for i in range(24):
            visit = f"visit{i:02}"
            if i in attention:
                node = g.nodes[nodes[visit + ".attn"]]
                self.assertEqual(node["attrs"], dict(span=384, heads=8, kv_heads=4, head_dim=64))
                self.assertEqual(g.graph["output_metadata"][visit + ".kv.present"]["shape"], [2, 4, 384, 64])
                self.assertTrue(g.has_edge(nodes["visit03.v"], nodes[visit + ".v_mixed"]))
                self.assertTrue(g.has_edge(nodes[visit + ".v_mixed"], nodes[visit + ".kv.present"]))
                self.assertTrue(g.has_edge(nodes[visit + ".gate"], nodes[visit + ".gated"]))
            else:
                node = g.nodes[nodes[visit + ".recurrence"]]
                self.assertEqual(node["attrs"], dict(heads=4, head_dim=128, decay_floor=-20.0))
                self.assertEqual(g.graph["output_metadata"][visit + ".matrix.present"]["shape"], [4, 128, 128])
                self.assertTrue(g.has_edge(nodes["sequence"], nodes[visit + ".recurrence"]))
                for channel in "qkv":
                    conv = f"{visit}.{channel}_conv"
                    self.assertEqual(g.graph["output_metadata"][conv + ".present"]["shape"], [3, 512])
                    self.assertTrue(g.has_edge(nodes[conv], nodes[conv + ".present"]))

    def test_depth_mixture_has_completed_sources_and_ffn_partial(self):
        g, _, _ = describe(128, 8)
        nodes = {d.get("name"): n for n, d in g.nodes(data=True)}
        self.assertEqual(set(g.successors("value:vocab")), {nodes["embedding"], nodes["logits"]})
        self.assertEqual(g.graph["output_metadata"]["logits"]["shape"], [1, 4160])
        for bank, count, size in (("bigram", 125000, 4), ("trigram", 38000, 8)):
            lookup = nodes[bank + ".lookup"]
            self.assertEqual(g.nodes[lookup]["attrs"], dict(keys=count, key_bytes=size))
            self.assertTrue(g.has_edge("value:history.prior", lookup))
            self.assertTrue(g.has_edge(nodes[bank + ".project"], nodes["ngram.sum"]))
        self.assertTrue(g.has_edge(nodes["ngram.source"], nodes["visit00.mixer_mix"]))
        for i in range(24):
            visit = f"visit{i:02}"
            mixer = nodes[visit + ".mixer_mix"]
            ffn = nodes[visit + ".ffn_mix"]
            self.assertEqual(g.nodes[mixer]["attrs"], dict(completed=i + 2, partial=0))
            self.assertEqual(g.nodes[ffn]["attrs"], dict(completed=i + 2, partial=1))
            self.assertTrue(g.has_edge(nodes[visit + ".o"], ffn))
            self.assertTrue(g.has_edge(nodes[visit + ".o"], nodes[visit + ".result"]))
            self.assertTrue(g.has_edge(nodes[visit + ".ffn_down"], nodes[visit + ".result"]))
            if i:
                self.assertTrue(g.has_edge(nodes[f"visit{i-1:02}.source"], mixer))
        self.assertEqual(g.nodes[nodes["final_mix"]]["attrs"], dict(completed=26, partial=0))

    def test_budget_and_precision_sensitivity(self):
        for ctx in (128, 384, 512):
            with self.subTest(context=ctx):
                g, fp, base = describe(ctx, 8)
                _, hp, half = describe(ctx, 8, state_bits=16)
                self.assertEqual(base["matrix_count"], 18)
                self.assertEqual(base["matrix_bytes_each"], 262144)
                self.assertEqual(base["matrix_rw_bytes_per_token"], 9437184)
                self.assertEqual(base["conv_state_bytes"], 331776)
                self.assertEqual(base["kv_bytes"], 6 * ctx * 2 * 4 * 66)
                self.assertEqual(base["depth_workspace_bytes"], 26 * 512 * 8)
                self.assertEqual(base["cart_fixed_bytes"], 8224420)
                self.assertEqual(base["lookup_pi_bytes"], 4320)
                self.assertEqual(base["rdram_bytes"] - half["rdram_bytes"], 2359296)
                self.assertLess(base["rdram_spare_with_256k_ring"], 0)
                self.assertGreater(half["rdram_spare_with_256k_ring"], 0)
                recurrent = next(n for n, d in g.nodes(data=True) if d["op"] == "GDN2RecurrentStep")
                self.assertGreater(hp[recurrent][2].us, fp[recurrent][2].us)
                self.assertEqual(hp[recurrent][1].us * 2, fp[recurrent][1].us)

    def test_shared_w4_lowering_prices_all_live_calls(self):
        g, stages, memory = describe(128, 4, state_bits=16)
        _, info = lower(g, stages=stages, staging_bytes=256 << 10, declaration_order=True)
        self.assertFalse(info["unpriced_operator_cuts"])
        self.assertEqual(info["traffic"]["projection_calls"], 285)
        self.assertEqual(info["unique_projection_bytes"], 47075712)
        self.assertEqual(memory["lookup_pi_bytes"], 8472)
        for args, kwargs in (((0, 4), {}), ((513, 4), {}), ((128, 6), {}), ((128, 8), {"state_bits": 8})):
            with self.assertRaises(ValueError):
                describe(*args, **kwargs)
