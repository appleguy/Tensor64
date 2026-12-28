"""Causal PI handoffs, per-head checkpoints and fixed-capacity replay."""
from importlib.util import find_spec
import unittest

from .native_klm_curve import live_cost
from .native_klm_fp16 import scalar_case
from .native_klm_margin import counts, host_case, inputs, panel_lengths, summary, witness
from .resource_dag import Task, schedule_tasks


def example():
    return dict(records=[
        dict(id="p", prompt_tokens=29, length=1, stop=2, reason="eos", tokens=[]),
        dict(id="q", prompt_tokens=48, length=3, stop=None, reason="cap", token_count=3),
        dict(id="r", prompt_tokens=125, length=3, stop=201, reason="lf", token_count=2)])


class CostTest(unittest.TestCase):
    def test_first_answer_on_last_prompt(self):
        lengths = panel_lengths(example())
        last, later, body = counts(lengths)
        self.assertEqual(later, {49: 1, 50: 1, 126: 1, 127: 1})
        self.assertEqual((sum(last.values()), sum(body.values())), (3, 199))
        out = summary(lengths, {n: n for n in range(1,129)}, {n: 1 for n in range(1,129)}, 1)
        self.assertEqual(out["mean_serial_prefill_ms"], (199+29+48+125)/3)
        self.assertEqual(out["mean_post_prefill_ms"], (49+50+126+127)/3)

    def test_reject_invalid_lengths(self):
        for bad in (dict(length=2), dict(prompt_tokens=128), dict(id="q")):
            doc = example()
            doc["records"][0].update(bad)
            with self.assertRaises(ValueError):
                panel_lengths(doc)

    def test_no_read_in_launch_or_unobserved_completion(self):
        # A short lookup becomes ready within a matrix launch and again
        # within a wire. Both must wait through the delayed CPU join.
        for delay in (50, 300):
            tasks = [Task("m.0.pi", 1076, ("pi",)),
                     Task("alu", 1500, ("cpu",), ready_tick=74),
                     Task("reader", 10, ("rsp",), ("m.0.pi",)),
                     Task("lookup.rows", 12, ("pi",), ready_tick=delay)]
            c = host_case(dict(tasks=tasks, varying={}, attention={}), 76)
            caps = dict(pi=1, cpu=1, rsp=1)
            s = schedule_tasks(c["tasks"], caps)
            self.assertEqual(s.span("m.0.pi.wire").start, 74)
            self.assertEqual(s.span("m.0.pi").start, 1574)
            self.assertEqual(s.span("lookup.rows").start, 1612)
            self.assertEqual(s.span("reader").start, 1612)
            self.assertEqual(s.resource_busy_ticks["pi"], 74+1000+38+12)

    def test_checkpoints_conserve_compute(self):
        task = Task("a.qk", 45, ("cpu",))
        c = dict(tasks=[task], attention={"a": dict(heads=4)}, varying={"a.qk": [17,45]})
        for fee in (0, 38):
            split = host_case(c, 76, checkpoint=fee)
            self.assertEqual(sum(t.ticks for t in split["tasks"]), 45+3*fee)
            self.assertEqual(sum(v[0] for v in split["varying"].values()), 17+3*fee)


@unittest.skipUnless(find_spec("onnx"), "install ONNX")
class PlacementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = inputs(example())

    def test_pin_drops_head_and_embedding(self):
        p = self.p
        stream, pin = (p["cases"][name] for name in ("ring512", "pin512"))
        self.assertEqual(pin["rdram_bytes"]-stream["rdram_bytes"], 2179584)
        self.assertFalse(any(t["name"].endswith(".embedding_read") for t in pin["tasks"]))
        self.assertEqual(p["cases"]["ring2048"]["rdram_bytes"]-stream["rdram_bytes"], 1536 << 10)

    def test_full_entry_chain_on_an_odd_row(self):
        p = self.p
        normal = scalar_case(p, p["cases"]["S5_early4"])
        case = host_case(normal, p["pi_setup"])
        w = witness(p, case, 77)
        self.assertEqual((w["matrix_reads"], w["explicit_joins"]), (781, 781))
        full, mid = live_cost(case, p["resources"], 77)
        self.assertAlmostEqual(w["makespan_ms"], full / 46875)
        self.assertLess(mid, full)
        self.assertAlmostEqual(w["service_ms"]["pi"]-witness(p, normal, 77)["service_ms"]["pi"],
                               781*(74+38-76)/46875)
