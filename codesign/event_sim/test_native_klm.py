"""Independent byte and ownership checks for the c128 native comparisons."""
from importlib.util import find_spec
import unittest

from .native_klm import HELD, MIB, PROPOSALS, RECIPES, ROWS, SAVE_START, study
from .native_klm_curve import live_cost, replay, templates
from .resource_dag import Task
from .scaled_graph import graph
from .scaled_tick import compare


@unittest.skipUnless(find_spec("onnx"), "install ONNX")
class NativeKlmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = study()["cases"]

    def test_archived_klm_control(self):
        s1 = self.cases["S1"]
        # Experiment 9 b1e109272e0f4a0c968bf427d817b9e1, streamed 1 MiB.
        self.assertEqual(s1["memory"]["cart_image_budget_bytes"], 62528952)
        self.assertEqual(s1["streamed"]["rdram_bytes"], 5097720)
        self.assertEqual(s1["streamed"]["pi_bytes"], 41284680)
        self.assertAlmostEqual(s1["streamed"]["ms"], 888.399488)
        self.assertAlmostEqual(s1["stress_ms"]["head33"], 920.663104)

    def test_dense_visits_and_reads(self):
        for name, layers, ffn, channels in (("S1", 24, 1664, 64), ("S5", 24, 1664, 32),
                                             ("S6", 32, 1152, 32)):
            with self.subTest(name=name):
                case = self.cases[name]
                mem = case["memory"]
                span = layers // 4 * (3 * 96 + 128)
                self.assertEqual(case["spans"], {96: layers * 3 // 4, 128: layers // 4})
                self.assertEqual(mem["kv_int8_fp16_scales_bytes"], span * 4 * 66)
                self.assertEqual(case["kv16_bytes"], span * 4 * 128)
                self.assertEqual(mem["canon_fp16_ring_bytes"], layers * 2 * 768 * 2)
                self.assertEqual(mem["lexical_fp16_ring_bytes"], 3 * 8 * channels * 2)
                self.assertEqual(mem["lexical_w8_fp16_scale_table_bytes"], 294912 * (channels + 2))
                self.assertEqual(case["matrix_bytes"], dict(
                    ffn=layers * 3 * 512 * ffn // 2048 * 1032,
                    attention=layers * 512 * (512 * 2 + 128 * 2) // 2048 * 1032,
                    lexical=2 * 512 * 8 * channels // 2048 * 1032, tied=4224 * 516))
                self.assertEqual(case["streamed"]["pi_bytes"],
                                 sum(case["matrix_bytes"].values()) + 4104 + 8 * (channels + 8))

    def test_placement_and_usb_hole(self):
        for name, case in self.cases.items():
            pairs = list(case["cart"]["offsets"].values())
            self.assertTrue(all(hi <= nxt for (_, hi), (nxt, _) in zip(pairs, pairs[1:])))
            if name == "S1":
                self.assertEqual(case["cart"]["offsets"]["bank4"][0], 57 * MIB)
                self.assertLessEqual(pairs[-1][1], SAVE_START)
            else:
                self.assertLessEqual(pairs[-1][1], HELD)
            self.assertGreater(case["streamed"]["kv16_double_surface_strict_free"], 0)

    def test_physical_vocab_controls_pin_capacity(self):
        report = compare("S1", 128, dense=RECIPES["S6"])
        pins = [row for row in report["placements"] if row["pinned_vocab"]]
        self.assertEqual(max(row["staging_bytes"] for row in pins), MIB)
        self.assertTrue(all(row["rdram_bytes"] <= 8 * MIB for row in pins))
        s6 = self.cases["S6"]
        self.assertEqual(s6["placements"][2]["rdram_bytes"] - s6["streamed"]["rdram_bytes"],
                         ROWS * 516)
        self.assertLess(s6["placements"][2]["double_surface_strict_free"], 0)

    def test_shorter_window_only_changes_longer_histories(self):
        full, local = (self.cases[key]["live_ms"] for key in ("S6", "S6_local64"))
        for length in (16, 32, 64):
            self.assertEqual(local[length], full[length])
        self.assertLess(local[96], full[96])
        self.assertEqual(full[128], self.cases["S6"]["streamed"]["ms"])

    def test_live_replay_and_first_prediction(self):
        inputs = templates()
        for name, case in inputs["cases"].items():
            self.assertEqual(self.cases[name]["streamed"]["rdram_bytes"], case["rdram_bytes"])
            loaded = dict(case, tasks=[Task(**task) for task in case["tasks"]])
            for length in (32, 128):
                count, _ = live_cost(loaded, inputs["resources"], length)
                self.assertAlmostEqual(count / 46875, self.cases[name]["live_ms"][length])
            lookup, = (v for k, v in case["varying"].items() if k.endswith(".rows"))
            self.assertEqual(lookup[0], 0)
            self.assertLess(lookup[1], lookup[2])
            self.assertLess(lookup[2], lookup[3])
        tiny = replay(dict(inputs, context=2, cases={"S5": inputs["cases"]["S5"]}))["cases"]["S5"]
        self.assertEqual(tiny["serial_prefill_ms"][1], tiny["decode_ms"][1])
        self.assertAlmostEqual(tiny["serial_prefill_ms"][2],
                               tiny["intermediate_ms"][1] + tiny["decode_ms"][2])
        self.assertLess(tiny["intermediate_ms"][1], tiny["decode_ms"][1])

    def test_early_queries_leave_values_unchanged(self):
        g = graph("S1", 128, dense=PROPOSALS["S6_early4"])
        for i in range(32):
            visit = f"visit{i:02}"
            query = 256 if i < 16 else 512
            for asset, dims in (("q.weight", [query, 512]), ("k.weight", [128, 512]),
                                ("v.weight", [128, 512]), ("o.weight", [512, query]),
                                ("head_gate", [query // 64, 512]), ("q_taps", [3, query])):
                self.assertEqual(g.nodes[f"value:{visit}.{asset}"]["shape"], dims)
        before, after = self.cases["S6"], self.cases["S6_early4"]
        self.assertEqual(before["kv16_bytes"], after["kv16_bytes"])
        self.assertEqual(before["streamed"]["pi_bytes"] - after["streamed"]["pi_bytes"],
                         16 * 2 * 256 * 512 // 2048 * 1032)
        self.assertEqual(after["qk_av_macs"], self.cases["S5"]["qk_av_macs"])
