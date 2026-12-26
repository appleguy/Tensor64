from importlib.util import find_spec
import unittest

from .h1_k1_tick import DOMAIN, budget, graph


@unittest.skipUnless(find_spec("onnx"), "install ONNX")
class CachedTrainerTickTest(unittest.TestCase):
    def test_h1_state_and_projection_geometry(self):
        report = budget("H1", 384)
        self.assertEqual(report["projection"]["traffic"]["projection_calls"], 141)
        self.assertEqual(report["projection"]["unique_projection_bytes"], 20805120)
        self.assertEqual(report["projection"]["operator_cuts"][DOMAIN + ":GDN2RecurrentStep"], 9)
        self.assertEqual(report["gdn_fp32_matrix_bytes"], 1179648)
        self.assertEqual(report["gdn_fp16_short_conv_bytes"], 82944)
        self.assertEqual(report["kv_int8_fp16_scales_bytes"], 608256)
        self.assertEqual([state for state in report["state_owners"] if state.endswith(".kv.present")],
                         [f"visit{visit:02}.kv.present" for visit in (3, 7, 11)])
        self.assertEqual(len(report["state_owners"]), 9 + 27 + 3 + 1)

    def test_k1_tied_projections_independent_kv(self):
        g = graph("K1", 128)
        query = g.nodes["value:block01.q"]
        self.assertEqual(query["shape"], [512, 512])
        self.assertEqual({g.nodes[n]["name"] for n in g.successors("value:block01.q")},
                         {f"visit{visit:02}.q" for visit in (1, 5, 9)})
        for visit in (1, 5, 9):
            prior = f"visit{visit:02}.kv.prior"
            present = f"visit{visit:02}.kv.present"
            self.assertEqual(g.nodes["value:" + prior]["shape"], [2, 4, 128, 64])
            producer = next(iter(g.successors("value:" + prior)))
            self.assertEqual(g.graph["outputs"][present][0], producer)
        report = budget("K1", 128)
        self.assertEqual(len(report["state_owners"]), 14 + 1)
        self.assertEqual(report["projection"]["operator_cuts"][DOMAIN + ":PassResidualGate"], 3)
        self.assertEqual(report["projection"]["traffic"],
                         {"projection_calls": 101, "w4_bytes": 18163200, "w8_bytes": 1056768})
        self.assertEqual(report["projection"]["unique_projection_bytes"], 8916480)
        self.assertEqual(report["kv_int8_fp16_scales_bytes"], 946176)
        self.assertEqual(report["gdn_fp32_matrix_bytes"], 0)
        self.assertGreater(report["projection_and_attention_screen_ms"],
                           report["projection"]["projection_schedule_ms"])

    def test_vocab_is_tied_to_gather(self):
        g = graph("H1", 128)
        self.assertEqual({g.nodes[n]["op"] for n in g.successors("value:vocab")}, {"Gather", "Gemm"})
        with self.assertRaisesRegex(ValueError, "512-token window"):
            graph("H1", 513)
