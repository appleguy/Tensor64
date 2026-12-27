"""Composition tests for graph, placement and full warm decode."""
from importlib.util import find_spec
import unittest

from .cart_schedule import CART, RAM, RESOURCES, refills
from .projection_tick import lower
from .public_replay import recover
from .public_tick import compare, describe, deserialize, issue_program, plans, serialize
from .resource_dag import schedule_tasks


@unittest.skipUnless(find_spec("onnx"), "install ONNX")
class PublicScheduleTest(unittest.TestCase):
    def test_graph_coverage_and_abi_extensions(self):
        for model, count, rows, cols in (("smol", 211, 49152, 576), ("klm", 285, 4224, 512),
                                         ("haidass", 126, 36864, 512), ("boris", 126, 32768, 512)):
            g, calls, mem = describe(model, 128, 8)
            if model in ("smol", "klm"):
                with self.assertRaisesRegex(ValueError, "unsupported W8"):
                    lower(g, stages=calls, w8_weights=["vocab"])
            layout, (_, _, _, info) = next(plans(g, calls, mem))
            self.assertEqual(layout["projections"], count)
            self.assertEqual(info["traffic"]["w8_bytes"], rows * (cols + 4))
            self.assertFalse(info["unpriced_operator_cuts"])
            if model in ("haidass", "boris"):
                self.assertEqual(mem["kv_bytes"], 31 * 128 * 2 * 8 * 66)
                self.assertEqual(sum(n["op"] == "HeadGate" for _, n in g.nodes(data=True)),
                                 31 if model == "haidass" else 0)

    def test_used_sd_bank_waits_for_last_pi_and_gather_waits_for_random_read(self):
        data = describe("smol", 128, 8)
        config = list(plans(*data, rings=(256,), banks=(256,)))
        self.assertEqual(len(config), 2)
        layout, (base, placement, dma, _) = config[1]
        self.assertTrue(layout["streamed_head"])
        self.assertEqual(layout["gather_bursts"], 2)
        self.assertLessEqual(layout["cart_bytes"], CART)
        self.assertEqual(layout["sd_bytes"], layout["sd_weight_bytes"] + layout["gather_sd_bytes"])
        self.assertEqual(layout["sd_bytes"] % 512, 0)
        self.assertGreater(layout["sd_refills"], 2)
        tasks = list(issue_program(data[0], base, layout, placement, "isolated_serial"))
        spans = {t.name: t for t in schedule_tasks(tasks, RESOURCES).spans}
        self.assertIn("embedding.sd", next(t.dependencies for t in spans.values() if t.name.endswith(".read")))
        last = {}
        for key, tr in dma.items():
            if "sd_bank" in tr:
                start, read = spans[tr["refill"]], spans[key]
                self.assertGreaterEqual(read.start, start.end)
                self.assertLessEqual(tr["sd_bank_offset"] + tr["size"], layout["sd_bank_bytes"])
                if tr["sd_bank_offset"] == 0:
                    self.assertGreaterEqual(start.start, last.get(tr["sd_bank"], 0))
                last[tr["sd_bank"]] = read.end
        self.assertTrue(all("cart" in t.resources for t in tasks if {"pi","sd"}.intersection(t.resources)))

    def test_swaps_and_sampling(self):
        for model in ("klm", "haidass"):
            g, stages, mem = describe(model, 512, 8)
            row, (base, placement, _, _) = next(plans(g, stages, mem))
            self.assertGreater(row["local_only_bytes"], RAM)
            self.assertLessEqual(row["rdram_bytes"], RAM)
            self.assertEqual(row["rdram_bytes"] + row["spill_cart_bytes"],
                             row["local_only_bytes"] + row["spill_scratch_bytes"])
            self.assertEqual(row["spill_pi_write_bytes"] * (1 if model == "klm" else 512),
                             row["spill_cart_bytes"])
            plan = schedule_tasks(list(issue_program(g, base, row, placement, "concurrent")), RESOURCES)
            reads = [s for s in plan.spans if s.name.endswith(".spill_read")]
            writes = [s for s in plan.spans if s.name.endswith(".spill_write")]
            self.assertEqual(len(reads), row["spill_layers"])
            self.assertEqual(len(writes), len(reads))
            self.assertTrue(all(a.end <= b.start for a, b in zip(writes, reads[1:])))
            self.assertEqual(plan.span("sample").end, plan.makespan_ticks)
            self.assertGreaterEqual(plan.span("sample").start, plan.span(g.graph["outputs"]["logits"][0] + ".projected").end)

    def test_fp16_alternative_and_portable_inputs(self):
        args = ("klm", *describe("klm", 512, 8, 16))
        remote, = deserialize(serialize([args]))
        row, = compare(*remote, modes=["concurrent"])
        self.assertEqual(row["rdram_bytes"], RAM - 89448)
        self.assertEqual(row["spill_layers"], 0)
        self.assertEqual(row["sd_bytes"], 0)
        self.assertLessEqual(row["lower_bound_ms"], row["ms"])
        self.assertEqual(row, next(compare(*args, modes=["concurrent"])))
        tasks, _ = recover(row)
        self.assertEqual(len(tasks), row["tasks"])
        with self.assertRaisesRegex(ValueError, "replayed duration"):
            recover(dict(row, ms=0))

    def test_unpriced_and_unknown_addresses_rejected(self):
        g, stages, mem = describe("boris", 128, 4)
        stages.pop(next(iter(stages)))
        with self.assertRaisesRegex(ValueError, "missing service costs"):
            next(plans(g, stages, mem))
        with self.assertRaisesRegex(ValueError, "route-dependent"):
            refills({"a": {"weight": "w", "address_ready": "router"}}, CART + 1, 131072)
