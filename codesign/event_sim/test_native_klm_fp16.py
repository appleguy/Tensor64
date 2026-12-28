"""Check visit counts, terminal V rows and CPU ownership independently of timing."""
from importlib.util import find_spec
import json
from types import SimpleNamespace
import unittest

from .native_klm_fp16 import dot_ticks, inputs, ledger, scalar_case, visit
from .native_klm_curve import live_cost
from .v6_trace import direct


class ReaderTest(unittest.TestCase):
    def test_v6_direct_and_unpaired_value(self):
        p = dict(qk=24, av=22.5)
        v6 = dict(heads=12, kv_heads=4, head_dim=64, span=128)
        row = ledger([v6]*12, 128)
        self.assertEqual(row["per_query_read_bytes"], 4718592)
        self.assertEqual(row["grouped_read_bytes"], 1572864)
        calls = direct(SimpleNamespace(chunks=(1,), n_input=1, outer=1), 128)
        self.assertEqual(sum(dot_ticks(p, v6, 128))*12/46875, calls["qk_av_ms"])
        self.assertEqual(dot_ticks(p, v6, 1), (9216, 9216))
        self.assertEqual(dot_ticks(p, v6, 3)[1], 768*(45+24)//2)

    def test_wrap_and_scratch(self):
        local = dict(heads=8, kv_heads=2, head_dim=64, span=96)
        self.assertEqual(visit(local, 96), visit(local, 128))
        self.assertEqual(visit(local, 1)["append_bytes"], 512)
        self.assertEqual(visit(local, 1)["grouped_read_bytes"], 512)
        self.assertEqual(visit(local, 1)["per_query_read_bytes"], 2048)
        g = dict(local, span=128)
        self.assertEqual(visit(g, 128)["group_score_bytes"], 2048)
        self.assertEqual(visit(dict(g, heads=4), 128)["group_score_bytes"], 1024)
        self.assertEqual(ledger(([local]*3+[g])*8, 128)["avoided_decodes"], 2555904)


@unittest.skipUnless(find_spec("onnx"), "install ONNX")
class ScheduleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = json.loads(json.dumps(inputs()))

    def test_ktable_reads(self):
        expected = dict(S5=(5111808, 1277952), S6=(6815744, 1703936),
                        S6_early4=(5111808, 1703936))
        for name, (scalar, shared) in expected.items():
            case = self.packet["cases"][name]
            total = ledger(case["attention"].values(), 128)
            self.assertEqual(total["per_query_read_bytes"], scalar)
            self.assertEqual(total["grouped_read_bytes"], shared)
            self.assertEqual(total["avoided_decodes"]*2, scalar-shared)
            self.assertEqual(total["peak_scores_plus_acc_bytes"], 2064)

    def test_replacement_and_issue_charges(self):
        source = self.packet["cases"]["S6_early4"]
        plain = scalar_case(self.packet, source)
        locked = scalar_case(self.packet, source, block_host=True)
        for case in (plain, locked):
            dots = [t for t in case["tasks"] if t.name.endswith((".qk", ".av"))]
            self.assertEqual(len(dots), 64)
            self.assertTrue(all(t.resources == ("cpu",) for t in dots))
        def pi_ticks(case):
            return sum(t.ticks for t in case["tasks"] if "pi" in t.resources)
        self.assertEqual(pi_ticks(plain), pi_ticks(locked))
        self.assertGreater(live_cost(locked, self.packet["resources"], 128)[0],
                           live_cost(plain, self.packet["resources"], 128)[0])
