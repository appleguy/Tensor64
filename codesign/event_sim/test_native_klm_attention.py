"""Independent shape, lifetime and resource checks for the S5 alternatives."""
from dataclasses import replace
from importlib.util import find_spec
import unittest

from .native_klm import RECIPES
from .native_klm_attention import policy, prepare
from .native_klm_controller import gate_storage, pieces, spill_case, spill_layout, with_rsp
from .native_klm_curve import live_cost
from .native_klm_fp16 import dot_ticks
from .native_klm_margin import witness
from .native_klm_yields import group_steps, interleave
from .scaled_graph import graph


def lengths():
    return dict(records=[dict(id="synthetic", prompt_tokens=16, length=4, stop=2,
                              reason="eos", tokens=[91, 93, 101])])


class HistoryTest(unittest.TestCase):
    def test_order_and_caps(self):
        for span in (96, 128):
            base = 0x3900000 + 65536
            for n in range(1, 129):
                rows = list(pieces(base, span, n))
                self.assertEqual(rows[-1], ("write", base+((n-1) % span)*2048, 2048))
                actual = []
                for op, src, size in rows[:-1]:
                    self.assertEqual(op, "read")
                    self.assertEqual(src//131072, (src+size-1)//131072)
                    self.assertLessEqual(size, 65536)
                    actual.extend(range((src-base)//2048, (src-base+size)//2048))
                self.assertEqual(actual, [j % span for j in range(max(0,n-span), n-1)])

    def test_invalid_group(self):
        with self.assertRaises(ValueError):
            replace(RECIPES["S5"], kv_heads=8, early_query_heads=4)


@unittest.skipUnless(find_spec("onnx"), "install ONNX")
class AttentionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.control = prepare(lengths())
        cls.gate = prepare(lengths(), element_gate=True)
        cls.full = prepare(lengths(), full_context=True)

    def test_fixed_queries_and_environment(self):
        cases = self.control["cases"]
        for kv in (2, 4, 8):
            src = cases[f"kv{kv}_1024"]
            b = src["budget"]
            self.assertTrue(all(a["heads"] == 8 and a["kv_heads"] == kv
                                for a in src["attention"].values()))
            self.assertEqual((b["kv16"], b["kv8"]), (638976*kv, 329472*kv))
            self.assertEqual(b["first_value"], 128*kv)
            self.assertEqual(b["history"], 24*4*(512+128*kv))
            self.assertEqual(b["matrices"]["ffn"], 30910464)
            self.assertEqual(b["pi_bytes"], 41152328+792576*(kv-2))
            self.assertEqual(b["small"], 732088+(kv-2)*(24*3*128*4+23*4))
            self.assertEqual(b["cart_bytes"], 52955576+(kv-2)*829532)
            self.assertEqual(b["spare16"], 1579184-(kv-2)*688348)

    def test_layer_inventory(self):
        g = graph("S1", 128, dense=replace(RECIPES["S5"], kv_heads=4))
        for i in range(24):
            name = f"visit{i:02}"
            self.assertEqual(g.nodes["value:"+name+".k.weight"]["shape"], [256,512])
            self.assertEqual(g.nodes["value:"+name+".v_taps"]["shape"], [3,256])
            self.assertEqual(g.nodes["value:"+name+".q.weight"]["shape"], [512,512])
            self.assertEqual(g.nodes["value:"+name+".head_gate"]["shape"], [8,512])
            if i:
                self.assertEqual(g.nodes["value:"+name+".value_gain"]["shape"], [4])

    def test_global_and_spill(self):
        for name in ("kv2_1024", "kv4_512", "kv8_512"):
            primary, full = (p["cases"][name] for p in (self.control, self.full))
            b = primary["budget"]
            self.assertEqual(full["budget"]["kv16"]-b["kv16"], 18*32*64*4*b["kv"])
            self.assertEqual(full["budget"]["pi_bytes"], b["pi_bytes"])
            self.assertEqual(full["budget"]["history"], b["history"])
            self.assertEqual(live_cost(policy(self.full, full), self.full["resources"], 96),
                             live_cost(policy(self.control, primary), self.control["resources"], 96))
        for p in (self.control, self.full):
            for key in ("kv8_512", "kv8_1024"):
                src = p["cases"][key]
                layout = spill_layout(src)
                self.assertGreater(layout["strict_free"], 0)
                case, traffic = spill_case(p, src, layout, 25)
                self.assertEqual(traffic[1]["read"], 0)
                self.assertEqual(traffic[128]["write"]+traffic[128]["read"], layout["spill_bytes"])
                self.assertLessEqual(layout["end"], 0x3fe0000)
                self.assertGreater(witness(p, case, 128)["service_ms"]["pi"],
                                   witness(p, policy(p, src), 128)["service_ms"]["pi"])

    def test_channel_gate_and_host(self):
        for key in ("kv2_1024","kv4_1024"):
            src = self.gate["cases"][key]
            b = src["budget"]
            orig = self.control["cases"][key]["budget"]
            self.assertEqual(b["matrices"]["output_gate"], 3170304)
            self.assertEqual(b["small"]-orig["small"], 24*(512-8*513)*4)
            self.assertEqual(b["spare16"]-orig["spare16"], 344832)
            self.assertEqual(gate_storage(src)["fp32"]["image"]-orig["cart_bytes"], 24820992)
            c = policy(self.gate, src)
            after = with_rsp(c, gate_after=True)
            self.assertEqual(len([t for t in after["tasks"] if t.name.endswith(".dispatch")
                                  and t.depends_on[-1].endswith(".av")]), 24)
            self.assertGreater(witness(self.gate, after, 128)["makespan_ms"], 0)

    def test_grouped_and_headwise_are_identical_for_mha(self):
        p = self.control
        for kv in (2,4,8):
            src = p["cases"][f"kv{kv}_1024"]
            grouped = policy(p, src, grouped=True, saving=10)
            self.assertEqual(sum(".qk." in t.name for t in grouped["tasks"]), 24*(kv-1))
            if kv == 8:
                direct = policy(p, src)
                self.assertEqual(grouped["tasks"], direct["tasks"])
                self.assertEqual(grouped["varying"], direct["varying"])

    def test_ffn_split_preserves_attention(self):
        g = graph("S1", 128, dense=replace(RECIPES["S5"], early_ffn=1152))
        for i in range(24):
            name = f"value:visit{i:02}"
            expected = 1152 if i < 12 else 1664
            self.assertEqual(g.nodes[name+".ffn.down.weight"]["shape"], [512,expected])
            self.assertEqual(g.nodes[name+".q.weight"]["shape"], [512,512])

    def test_tiled_history_order_and_cost(self):
        p = self.control
        for kv in (2, 4, 8):
            src = p["cases"][f"kv{kv}_1024"]
            for span in (96, 128):
                a = next(a for a in src["attention"].values() if a["span"] == span)
                for live in (1, 3, 32, 77, 96, 97, 127, 128):
                    n = min(live, span)
                    steps = list(group_steps(p, a, live, 1713, 10, 16))
                    totals = tuple(sum(t for op, _, _, _, t, _ in steps if op == kind)
                                   for kind in ("qk", "av", "softmax"))
                    self.assertEqual(totals, (*dot_ticks(p, a, n, saved_decode=10), 1713))
                    self.assertEqual(sum(s[-1] for s in steps), 2*kv*((n-1)//16))
                    for head in range(8):
                        order = []
                        for op, group, lo, hi, t, more in steps:
                            if op == "softmax":
                                if group == head:
                                    order.append("softmax")
                            elif head//(8//kv) == group:
                                self.assertGreater(t, 0)
                                if more:
                                    self.assertEqual(hi % 2, 0)
                                order.extend((op, j) for j in range(lo, hi))
                        expected = [("qk", j) for j in range(n)] + ["softmax"]
                        self.assertEqual(order, expected + [("av", j) for j in range(n)])
                with self.assertRaises(ValueError):
                    list(group_steps(p, a, 77, 1713, 10, 15))

    def test_checkpoints_only_add_host_cost(self):
        p = self.control
        src = p["cases"]["kv2_1024"]
        base = with_rsp(policy(p, src, grouped=True, saving=10), priority=True)
        orig = witness(p, base, 77)["service_ms"]
        case, n = interleave(p, src, 77, 10, 16, 112)
        tiled = witness(p, case, 77)["service_ms"]
        self.assertEqual(n, 24*2*2*4)
        self.assertAlmostEqual(tiled["cpu"]-orig["cpu"], n*112*1000/p["tick_hz"])
        for key in ("pi", "rsp"):
            self.assertEqual(tiled[key], orig[key])
