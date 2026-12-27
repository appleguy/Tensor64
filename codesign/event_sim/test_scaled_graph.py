import unittest

import networkx as nx

from .projection_tick import evaluate
from .scaled_graph import DOMAIN, footprint, graph


class ScaledGraphTest(unittest.TestCase):
    def test_s1_windows_canon_and_value_reuse(self):
        g = graph("S1", 384)
        nodes = {d.get("name"): n for n, d in g.nodes(data=True)}
        self.assertTrue(nx.is_directed_acyclic_graph(g))
        for i in range(24):
            visit = f"visit{i:02}"
            attn = nodes[visit + ".attn"]
            span = 384 if i % 4 == 3 else 96
            self.assertEqual(g.nodes[attn]["attrs"],
                             {"span": span, "heads": 8, "kv_heads": 2, "head_dim": 64})
            self.assertEqual(g.graph["output_metadata"][visit + ".kv.present"]["shape"], [2, 2, span, 64])
            next_value = ".reuse_v" if i else ".kv.present"
            for channel, width, consumer in (("q", 512, ".rot_q"), ("k", 128, ".rot_k"), ("v", 128, next_value)):
                p = f"{visit}.{channel}_canon"
                self.assertEqual(g.graph["output_metadata"][p + ".present"]["shape"], [2, width])
                self.assertTrue(g.has_edge(nodes[p], nodes[visit + consumer]))
            if i:
                self.assertTrue(g.has_edge(nodes["visit00.v_canon"], nodes[visit + ".reuse_v"]))
                self.assertTrue(g.has_edge(nodes[visit + ".reuse_v"], nodes[visit + ".kv.present"]))
        self.assertEqual(g.nodes["value:lexical.rows"]["shape"], [294912, 64])

    def test_s2_delta_and_post_attention_top_two(self):
        g = graph("S2", 384)
        nodes = {d.get("name"): n for n, d in g.nodes(data=True)}
        self.assertTrue(nx.is_directed_acyclic_graph(g))
        delta = {2, 7, 12, 17}
        routed = {3, 4, 8, 9, 13, 14, 18, 19}
        def sites(suffix):
            return {i for i in range(20) if f"visit{i:02}.{suffix}" in nodes}
        self.assertEqual(sites("recurrence"), delta)
        self.assertEqual(sites("router"), routed)
        self.assertEqual(sites("attn"), set(range(20)) - delta)
        self.assertFalse(sites("reuse_v"))
        self.assertFalse(sites("v_canon"))
        for i in delta:
            p = f"visit{i:02}"
            self.assertEqual(g.graph["output_metadata"][p + ".matrix.present"]["shape"], [8, 64, 64])
            self.assertEqual(g.graph["output_metadata"][p + ".k_conv.present"]["shape"], [3, 512])
        for i in set(range(20)) - delta:
            p = f"visit{i:02}"
            self.assertEqual(g.nodes[nodes[p + ".attn"]]["attrs"]["span"], 384 if i % 5 == 4 else 96)
        for i in routed:
            p = f"visit{i:02}"
            router = nodes[p + ".router"]
            norm = nodes[p + ".norm2"]
            combine = nodes[p + ".combine"]
            self.assertEqual(g.nodes[router]["attrs"], {"experts": 8, "top_k": 2})
            self.assertTrue(g.has_edge(norm, router))
            self.assertTrue(g.has_edge(router, combine))
            for rank in range(2):
                expert = f"{p}.expert{rank:02}"
                ident = nodes[expert + ".input"]
                self.assertEqual(g.nodes[ident]["attrs"]["rank"], rank)
                self.assertTrue(g.has_edge(router, ident))
                self.assertTrue(g.has_edge(norm, ident))
                self.assertTrue(g.has_edge(ident, nodes[expert + ".gate"]))
                self.assertTrue(g.has_edge(ident, nodes[expert + ".up"]))
                self.assertTrue(g.has_edge(nodes[expert + ".down"], combine))
            self.assertTrue(g.has_edge(norm, nodes[p + ".shared.gate"]))
            self.assertTrue(g.has_edge(nodes[p + ".shared.down"], combine))
        self.assertEqual(g.nodes["value:lexical.rows"]["shape"], [294912, 32])
        self.assertEqual(sum(d.get("op") == "RoutedIdentity" for _, d in g.nodes(data=True)), 16)

    def test_lexical_after_two_and_single_tied_head(self):
        for architecture, calls in (("S1", 171), ("S2", 215)):
            with self.subTest(architecture=architecture):
                g = graph(architecture, 128)
                nodes = {d.get("name"): n for n, d in g.nodes(data=True)}
                self.assertTrue(g.has_edge(nodes["visit01.ffn_add"], nodes["lexical.residual"]))
                self.assertTrue(g.has_edge(nodes["lexical.residual"], nodes["visit02.norm1"]))
                self.assertEqual(set(g.successors("value:vocab")), {nodes["embedding"], nodes["logits"]})
                result = evaluate(g, w8_weights=["vocab"])
                self.assertEqual(result["traffic"]["projection_calls"], calls)
                self.assertEqual(result["traffic"]["w8_bytes"], 2048 * 516)
                self.assertEqual(result["unique_projection_bytes"], footprint(architecture, 128)["projection_bytes"])
                expected_routed = 16 if architecture == "S2" else 0
                self.assertEqual(result["operator_cuts"].get(DOMAIN + ":RoutedIdentity", 0), expected_routed)

    def test_memory_budget(self):
        s1 = footprint("S1", 384)
        s2 = footprint("S2", 384)
        self.assertEqual(s1["kv_int8_fp16_scales_bytes"], (18 * 96 + 6 * 384) * 4 * 66)
        self.assertEqual(s2["kv_int8_fp16_scales_bytes"], (12 * 96 + 4 * 384) * 4 * 66)
        self.assertEqual(s2["gdn_fp32_matrix_bytes"], 4 * 8 * 64 * 64 * 4)
        self.assertEqual(s2["gdn_fp16_short_conv_bytes"], 4 * 3 * 3 * 512 * 2)
        self.assertEqual(s1["canon_fp16_ring_bytes"], 24 * 2 * (512 + 2 * 128) * 2)
        self.assertEqual(s1["inactive_expert_bytes"], 0)
        self.assertEqual(s2["inactive_expert_bytes"], 8 * 6 * 297216)
        for budget, width in ((s1, 64), (s2, 32)):
            self.assertEqual(budget["lexical_fp16_ring_bytes"], 3 * 8 * width * 2)
            self.assertEqual(budget["lexical_w8_fp16_scale_table_bytes"], 294912 * (width + 2))
            self.assertEqual(budget["cart_image_budget_bytes"],
                             sum(budget[k] for k in ("projection_bytes", "inactive_expert_bytes",
                                                     "small_resident_parameters_fp32_bytes",
                                                     "lexical_w8_fp16_scale_table_bytes")) + (1 << 20))
        short = graph("S1", 32)
        self.assertEqual({d["attrs"]["span"] for _, d in short.nodes(data=True)
                          if d["op"] == "GroupedCausalAttention"}, {32})
        for invalid in (0, 513, 64.5):
            with self.assertRaises(ValueError):
                graph("S1", invalid)
